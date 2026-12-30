"""The shape stage: optimize a smooth level set after the density stage.

``generate`` decides the topology with one density per voxel; its surface
follows the voxels.  ``refine`` turns that result into a cubic B-spline
level set (``spline.py``, ``geometry.BSplineField``) and optimizes the
spline's coefficients with the finite-cell model (model A) against the
part's own objective and constraints: the analysis the shape check uses.
The part it returns is the surface that was optimized, smooth by
construction.  Theory manual §11.2; design note
``docs/design/shape-stage.md``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np

from . import ad, spline
from . import geometry as G
from .errors import ModelError
from .events import Emitter, constraint_data, fields_of, listeners_from, response_catalog
from .expr import EvalContext, from_dict
from .limits import normalized, normalized_gradient, over_target, reference, retarget
from .ops import NUMPY_OPS
from .optimize import verify, warned
from .optimizers import ConstraintInfo, MMAOptimizer, Phase, Problem
from .physics.discretize import Discretization
from .printing import check_print
from .responses import Maximize
from .thickness import MIN_VOXELS, THIN_TOL, MinThickness
from .threads import serial_blas
from .topology import GenerationResult, _value, compose, generated_field, judge_check, split_stress


@dataclass(eq=False)
class _Given(G.Shape):
    """Known SDF values at the points the shape is evaluated at, carrying a
    unit derivative: evaluating ``compose`` with one in place of the spline
    gives the composed SDF and kappa = d phi / d phi_gen together."""

    values: object

    def sdf(self, ctx, p):
        v = np.asarray(self.values, float)
        return ad.Dual(v, np.ones((1,) + v.shape))


@dataclass(eq=False)
class _Seeded(G.Shape):
    """As ``_Given``, with the values' derivatives given too."""

    values: object
    seeds: object

    def sdf(self, ctx, p):
        return ad.Dual(np.asarray(self.values, float), np.asarray(self.seeds, float))


class SplineShape:
    """The map from spline coefficients to the analysis' model of a part.

    ``phi(c)`` is the composed SDF at the discretization's sub-cell samples
    and its derivative ``kappa`` with respect to the generated field's there,
    which is the spline's distance to its own surface (``spline.distance``).
    ``chain(g, kappa)`` takes per-sample gradients ``dR/dphi`` (R, N) to
    gradients on the design coefficients, (R, n): (3) of the design note,
    then folded onto the modelled half under symmetry.

    The design vector is the coefficient grid, or with ``symmetry`` its upper
    half along that axis (``spline.mirror``)."""

    def __init__(self, part, analysis, origin, h: float, shape: tuple, blend, symmetry: int | None):
        self.part, self.analysis = part, analysis
        self.origin, self.h, self.shape = tuple(origin), float(h), tuple(shape)
        self.blend, self.symmetry = blend, symmetry
        d = analysis.discretization
        self.points = d.sub_points
        self.basis = spline.LatticeBasis(self.origin, self.h, self.shape, self.points)
        self.dbasis = [spline.LatticeBasis(self.origin, self.h, self.shape, self.points, deriv=a)
                       for a in range(3)]
        self.values = analysis.study.initial_values()
        self.hold_weights = True
        n = int(np.prod(self.shape))
        self.n_design = n if symmetry is None else n // 2

    def slope(self, c, kappa) -> np.ndarray:
        """|grad phi_gen| at the samples within a quarter spacing of the
        generated surface where it is the part's surface (kappa > 0.5)."""
        slope = spline.slope_size([B(c) for B in self.dbasis])
        return slope[(np.abs(self.basis(c)) < 0.25 * self.h * slope) & (kappa > 0.5)]

    # -- design vector <-> coefficients ------------------------------------------
    def coefficients(self, z: np.ndarray) -> np.ndarray:
        if self.symmetry is None:
            return np.asarray(z, float).reshape(self.shape)
        half = list(self.shape)
        half[self.symmetry] //= 2
        return spline.mirror(np.asarray(z, float).reshape(half), self.symmetry)

    def design(self, c: np.ndarray) -> np.ndarray:
        c = np.asarray(c, float).reshape(self.shape)
        if self.symmetry is None:
            return c.ravel().copy()
        n = self.shape[self.symmetry] // 2
        return np.take(c, np.arange(n, 2 * n), axis=self.symmetry).ravel().copy()

    # -- geometry ---------------------------------------------------------------------
    def field(self, c) -> G.BSplineField:
        return G.BSplineField(self.origin, self.h, np.asarray(c, float).reshape(self.shape))

    def geometry(self, c) -> G.Shape:
        return compose(self.part, self.field(c), self.blend)

    def phi(self, c) -> tuple[np.ndarray, np.ndarray]:
        gen = self.basis(c)
        slope = [B(c) for B in self.dbasis]
        size = spline.slope_size(slope)
        gen = gen / size
        self.generated = gen, slope, size
        # What ``chain`` needs to differentiate gen / size.
        self._distance = size, [gen * s / size ** 2 for s in slope]
        shape = compose(self.part, _Given(gen), self.blend)
        p = tuple(ad.Dual(self.points[:, i]) for i in range(3))
        out = shape.sdf(EvalContext(self.values, [], NUMPY_OPS), p)
        kappa = ad.stack_grad(out, 1)[0] if out.g is not None else np.zeros_like(out.v)
        self.kappa = np.asarray(kappa, float)
        return np.asarray(out.v, float), self.kappa

    def look(self, c, points, direction):
        """The part's SDF at any ``points`` (N, 3), its derivative with
        respect to the generated field there, and along ``direction``."""
        B, *dB = spline.scattered(self.shape, self.origin, self.h, points)
        c = np.asarray(c, float).ravel()
        gen, slope = B @ c, [D @ c for D in dB]
        size = spline.slope_size(slope)
        gen = gen / size
        along = sum(s * direction[:, a] for a, s in enumerate(slope)) / size
        seeds = np.stack([np.ones_like(gen), along])
        shape = compose(self.part, _Seeded(gen, seeds), self.blend)
        p = tuple(ad.Dual(points[:, a], np.stack([np.zeros_like(gen), direction[:, a]]))
                  for a in range(3))
        out = shape.sdf(EvalContext(self.values, [], NUMPY_OPS), p)
        g = ad.stack_grad(out, 2)
        return np.asarray(out.v, float), g[0], g[1]

    def chain_at(self, c, points, g) -> np.ndarray:
        """``chain`` for gradients ``g`` with respect to the generated field
        at any ``points``."""
        B, *dB = spline.scattered(self.shape, self.origin, self.h, points)
        c = np.asarray(c, float).ravel()
        slope = [D @ c for D in dB]
        size = spline.slope_size(slope)
        gen = (B @ c) / size
        out = B.T @ (g / size)
        for D, s in zip(dB, slope):
            out = out - D.T @ (g * gen * s / size ** 2)
        out = out.reshape(self.shape)
        if self.symmetry is not None:
            out = spline.fold(out, self.symmetry)
        return out.ravel()

    def chain(self, g: np.ndarray, kappa: np.ndarray) -> np.ndarray:
        """Gradients at the design last given to ``phi``."""
        size, turn = self._distance
        g = np.atleast_2d(np.asarray(g, float)) * kappa
        dc = self.basis.T(g / size)                            # (R, *shape)
        for B, t in zip(self.dbasis, turn):
            dc = dc - B.T(g * t)
        if self.symmetry is not None:
            dc = spline.fold(dc, self.symmetry)
        return dc.reshape(len(g), -1)

    def evaluate(self, z, gradients: bool = True):
        """Analyse the design ``z``: the evaluation, and the gradient of each
        response on ``z`` (label -> (n,)) if ``gradients``."""
        c = self.coefficients(z)
        phi, kappa = self.phi(c)
        ev = self.analysis.run_sdf(phi, self.geometry(c), gradients, self.hold_weights)
        grads = {}
        if gradients:
            labels = list(ev.gradients)
            dz = self.chain(np.stack([ev.gradients[k] for k in labels]), kappa)
            grads = dict(zip(labels, dz))
        return ev, grads


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

INIT_BLUR = 0.5          # blur of the starting distance, in spacings


def stage_voxel(part, check_voxel: float | None) -> float:
    """Default grid of the shape stage: 1.5 mm, or the part's own voxel if
    finer, but never finer than the check (design note §10)."""
    return max(min(1.5, part.domain.voxel), check_voxel or 0.0)


@serial_blas()
def refine(result: GenerationResult, backend="auto", iters: int = 60, voxel: float | None = None,
           spacing: float | None = None, check_voxel: float | None = None, check_rounds: int = 3,
           round_iters: int = 20, check_tol: float = 0.02, stress_regions: int = 8,
           min_thickness: float | None = None, reinit_every: int | None = None, move: float = 0.05, tol: float = 0.01, verbose: bool = True,
           on_event=None, run_id: str | None = None) -> GenerationResult:
    """The shape stage: optimize a smooth surface for a ``generate`` result.

    The result's shape becomes a cubic B-spline level set
    (``geometry.BSplineField``) whose coefficients, ``spacing`` mm apart
    (default: the density grid's voxel), are the design variables.  The
    finite-cell model analyses it on a ``voxel`` mm grid (default
    ``stage_voxel``: 1.5 mm, never finer than ``check_voxel``), and MMA
    optimizes it against the part's objective and constraints, stress
    constraints split into ``stress_regions`` regions as in ``generate``.

    * The starting spline is the signed distance of the result's shape,
      blurred by half a spacing, with its level shifted so it holds the
      same material.
    * Each step moves a coefficient by at most ``move`` spacings.  The stage
      stops after ``iters`` steps, or when no coefficient moves more than
      ``tol`` spacings.  It returns the best step that met its targets on
      its own model (within ``check_tol``), or the last step.
    * Stress gradients leave out the samples' weights (``hold_weights``,
      theory §11.2): exact, they say that cutting the most stressed surface
      lowers the stress.
    * Generated members are held to ``min_thickness`` mm (``thickness.py``):
      by default the part's ``Process.min_thickness``, and at least two
      voxels of the stage's grid, which under-reads the stress of thinner
      ones.  0 turns it off.
    * With ``reinit_every``, every that many steps the spline is reset to
      the signed distance of its own surface (``spline.redistance``).  Off
      by default: on thin members it snaps low-slope regions and the stress
      jumps (theory §11.2).
    * With ``check_voxel``, the spline shape is checked on that grid as in
      ``generate``: violated targets are re-aimed and the stage continues
      for ``round_iters`` steps, up to ``check_rounds`` times.

    Returns a copy of ``result`` with the spline shape as ``shape``, the
    stage's last analysis as ``final``, its checks, the density stage's shape
    as ``density_shape``, and its history appended.  Events as for
    ``generate`` (``docs/icd.md``), kind ``"refine"``."""
    emit = Emitter(listeners_from(on_event, verbose), run_id)
    settings = dict(iters=iters, voxel=voxel, spacing=spacing, check_voxel=check_voxel,
                    check_rounds=check_rounds, round_iters=round_iters, check_tol=check_tol,
                    stress_regions=stress_regions, min_thickness=min_thickness, reinit_every=reinit_every, move=move, tol=tol)
    try:
        part = result.part
        emit.start("refine", {
            "name": part.name, "backend": result.backend, "settings": settings,
            "definition": part.to_dict(),
            "objective": {"label": part.objective.response.label,
                          "sense": "max" if isinstance(part.objective, Maximize) else "min",
                          "unit": type(part.objective.response).unit},
            "constraints": constraint_data(part.constraints),
            "responses": response_catalog(part.to_study(), result.internal),
            "design": {"spacing": spacing, "internal": list(result.internal)}})
        out = _refine(result, backend, emit, **settings)
        if emit.active:
            summary = {k: v for k, v in out.to_dict().items() if k not in ("part", "history")}
            emit.finish("converged" if out.converged else "stopped", out.message,
                        {"grid": "shape", "result": summary}, fields_of(out.final))
        return out
    except BaseException as e:
        emit.fail(e)
        raise


def _refine(result: GenerationResult, backend, emit: Emitter, *, iters, voxel, spacing, check_voxel,
            check_rounds, round_iters, check_tol, stress_regions, min_thickness,
            reinit_every, move, tol) -> GenerationResult:
    t0 = time.time()
    part = result.part
    dm = result.design_map
    hs = float(spacing or dm.grid.h)
    voxel = float(voxel or stage_voxel(part, check_voxel))
    if not (hs > 0 and voxel > 0 and iters >= 1 and move > 0 and (reinit_every is None or reinit_every >= 1)
            and (min_thickness is None or 0 <= min_thickness < np.inf)):
        raise ModelError(f"refine needs positive spacing, voxel, iters, move and reinit_every, and a "
                         f"min_thickness of 0 or more; got {hs}, {voxel}, {iters}, {move}, "
                         f"{reinit_every}, {min_thickness}")

    study = from_dict(part.to_study().to_dict())
    study.domain.voxel = voxel
    # The regions are the density stage's; which of them have anything to read
    # is asked of this stage's grid: an element that no sample puts in
    # material even with the whole domain solid has no room for any.
    probe = Discretization(study)
    full = compose(part, G.box_between(part.domain.lo, part.domain.hi), 0.0)
    room = probe.inside(full.evaluate(probe.sub_points), shift=1.0)[0] > 0
    internal, hidden = split_stress(part, study, dm.centers[~dm.void], dm.grid.h, stress_regions,
                                    probe, room.reshape(len(probe.centers), -1).any(axis=1))
    an = study.analysis(backend)
    disc = an.discretization
    sym = part.domain.symmetry
    axis = "xyz".index(sym) if sym else None
    origin, cshape = spline.coefficient_grid(part.domain.lo, part.domain.hi, hs, axis)
    field, blend = generated_field(result.shape)
    ss = SplineShape(part, an, origin, hs, cshape, blend, axis)

    if min_thickness is None:
        min_thickness = max(part.process.min_thickness, MIN_VOXELS * voxel)
    thin = MinThickness(ss, min_thickness) if min_thickness > 0 else None

    # Start: the blurred distance of the result's surface, its level shifted
    # to hold the material the result's shape holds on this grid.
    c = spline.fit_region(field.evaluate, origin, hs, cshape, sigma=INIT_BLUR * hs)
    want = disc.inside(result.shape.evaluate(disc.sub_points))[0].sum()
    lo, hi = -2.0 * hs, 2.0 * hs                        # material falls as the level rises
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        have = disc.inside(ss.phi(c + mid)[0])[0].sum()
        lo, hi = (mid, hi) if have > want else (lo, mid)
    c = c + 0.5 * (lo + hi)
    bound = 4.0 * hs                                     # coefficients farther out do not matter
    z = np.clip(ss.design(c), -bound, bound)

    obj = study.objective.response.label
    sign = -1.0 if isinstance(study.objective, Maximize) else 1.0
    steering = [obj, *(r.label for _, r, _ in internal)]    # what the optimizer reads
    opt = MMAOptimizer(move=move * hs / (2 * bound))
    opt.setup(Problem(n=z.size, lo=-bound, hi=bound, objective=obj,
                      objective_kind=type(study.objective.response).__name__, maximize=sign < 0,
                      constraints=tuple(ConstraintInfo(r.label, type(r).__name__, sense, i)
                                        for i, r, sense in internal)
                      + ((ConstraintInfo("thickness", "MinThickness", ">=", len(part.constraints)),)
                         if thin else ())))
    targets = [c_.limit for c_ in part.constraints]
    history = list(result.history)
    first = len(history)
    state = {"f_ref": None, "scales": None, "round": 0, "since_reinit": 0, "reinits": []}
    grid = emit.grid("shape", disc.grid, "shape", sym)

    def targets_by_label():
        return {c_.response.label: targets[i] for i, c_ in enumerate(part.constraints)}
    emit.emit("round.started", {"round": 0, "stage": "shape", "targets": targets_by_label(),
                                "retargeted": []})

    def evaluate(z, gradients=True, damping=0.5):
        ev, grads = ss.evaluate(z, gradients)
        for lab in an.stress_scales:       # as generate
            an.recalibrate(ev, lab, 1.0 if state["f_ref"] is None else damping,
                           grads if gradients else None)
        ev.require_finite(steering, grads)
        return ev, grads

    def meets_targets(ev, thickness):
        """Every constraint met on the stage's own model, within check_tol of
        its target this round."""
        return thickness <= 0.0 and all(over_target(c_, _value(ev, c_.response.label), targets[i]) <= check_tol
                   for i, c_ in enumerate(part.constraints))

    def iterate(z, n_iters):
        """Up to ``n_iters`` steps from ``z``.  Returns the best design that
        met the targets on the stage's model, or the last one if none did."""
        change, best = np.inf, None
        for _ in range(n_iters):
            if reinit_every and state["since_reinit"] >= reinit_every:
                z = np.clip(ss.design(spline.redistance(ss.coefficients(z), origin, hs)),
                            -bound, bound)
                opt.reset()
                state["since_reinit"] = 0
                state["reinits"].append(len(history))
            ev, grads = evaluate(z)
            t, dt = thin.evaluate(ss.coefficients(z)) if thin else (-1.0, None)
            if state["f_ref"] is None:
                state["f_ref"] = abs(ev.responses[obj]) or 1.0
                state["scales"] = [reference(c_.limit, ev.responses[c_.response.label])
                                   for c_ in part.constraints]
            if meets_targets(ev, t) and (best is None or sign * ev.responses[obj] < best[0]):
                best = (sign * ev.responses[obj], z.copy(), len(history))
            f0 = sign * ev.responses[obj] / state["f_ref"]
            df0 = sign * grads[obj] / state["f_ref"]
            g, dg = [], []
            for i, r, sense in internal:
                aim = targets[i], state["scales"][i]
                g.append(normalized(sense, ev.responses[r.label], *aim))
                dg.append(normalized_gradient(sense, grads[r.label], *aim))
            if thin:
                g.append(t)
                dg.append(dt)
            dg = np.vstack(dg) if dg else np.zeros((0, z.size))
            z_new = opt.step(z, f0, df0, np.array(g, float), dg)
            change = float(np.abs(z_new - z).max())
            z = z_new
            state["since_reinit"] += 1
            s = ss.slope(ss.coefficients(z), ss.kappa)
            slope = [float(v) for v in np.percentile(s, [5, 95])] if s.size else [np.nan, np.nan]
            history.append({"iter": len(history), "stage": "shape", "change": change,
                            "slope": slope, **({"thin": t} if thin else {}), **ev.responses})
            emit.emit("evaluation", {"index": len(history) - 1, "round": state["round"],
                                     "stage": "shape", "grid": grid, "change": change,
                                     "responses": ev.responses,
                                     "optimizer": {**opt.info(), "probes": 0}},
                      fields_of(ev) if emit.active else None)
            if change < tol * hs:
                return z, True, f"shape stage converged (max change {change:.4f} mm)"
        message = f"shape stage stopped after {n_iters} iterations (max change {change:.3f} mm)"
        if best is not None:
            return best[1], False, message + f"; returning iteration {best[2]}, the best within its targets"
        return z, False, message

    def finish(z):
        final, _ = evaluate(z, gradients=False, damping=1.0)
        return final, ss.geometry(ss.coefficients(z))

    z, converged, message = iterate(z, iters)
    final, shape = finish(z)
    checks, best = [], None
    if check_voxel:
        for rnd in range(check_rounds + 1):
            ev = verify(part.to_study(shape), {}, check_voxel, backend)
            model = {c_.response.label: _value(final, c_.response.label) for c_ in part.constraints}
            verdict = judge_check(part.constraints, ev, check_tol)
            shape_vals, feasible = verdict["check"], verdict["feasible"]
            checks.append({"round": rnd, "iterations": len(history), "targets": list(targets),
                           "model": model, **verdict})
            if emit.active:
                cgrid = emit.grid(f"check@{check_voxel:g}", ev.discretization.grid, "check", sym)
                emit.emit("check", {"round": rnd, "stage": "shape", "iterations": len(history),
                                    "voxel": check_voxel, "grid": cgrid,
                                    "targets": targets_by_label(), "model": model,
                                    "shape": shape_vals, "feasible": feasible,
                                    "unsupported_loads": verdict["unsupported_loads"], **warned(ev)},
                          fields_of(ev))
            score = sign * shape_vals[obj]
            if feasible and (best is None or score < best[0]):
                best = (score, rnd, final, shape, converged, message)
            moved = retarget(part.constraints, model, shape_vals, targets, check_tol,
                             state["scales"])
            if not moved or rnd == check_rounds:
                break
            state["round"] = rnd + 1
            emit.emit("round.started", {"round": rnd + 1, "stage": "shape",
                                        "targets": targets_by_label(),
                                        "retargeted": [part.constraints[i].response.label
                                                       for i in moved]})
            opt.phase(Phase("round", 1.0, state["round"]))
            z, converged, message = iterate(z, round_iters)
            final, shape = finish(z)
    if best is not None and best[1] != len(checks) - 1:   # an earlier round was better
        _, rnd, final, shape, converged, message = best
        message += f"; returning the design from check round {rnd}"

    seconds = time.time() - t0
    stage = {"voxel": voxel, "spacing": hs, "n_design": int(z.size), "origin": list(origin),
             "coefficients": list(cshape), "iterations": len(history) - first, "first": first,
             "reinits": state["reinits"], "seconds": seconds, "min_thickness": min_thickness}
    if thin:
        c = ss.coefficients(ss.design(generated_field(shape)[0].coefficients))
        ss.phi(c)
        t = thin.thinnest(c)
        stage |= {"thinnest": t, "thick_enough": t is None or t >= (1.0 - THIN_TOL) * min_thickness}
    return replace(result, shape=shape, final=final, history=history, converged=converged,
                   message=f"{result.message}; {message}", seconds=result.seconds + seconds,
                   backend=final.backend, checks=checks,
                   chosen_round=best[1] if best is not None else (len(checks) - 1 if checks else None),
                   check_tol=check_tol, internal=hidden,
                   density_shape=result.density_shape or result.shape, stage=stage,
                   print_check=check_print(part, shape, dm))
