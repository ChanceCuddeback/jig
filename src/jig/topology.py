"""Generative design: find the material layout that satisfies a ``Part``.

Density-based topology optimization on the analysis grid:

    z (free voxels)  --frozen interfaces-->  x  --filter H-->  x~
        --projection(beta)-->  rho  --any analysis backend-->  responses

* Interfaces fix voxels: bosses and pads solid, bores, head access and
  keep-outs void.  Only the remaining voxels are design variables.
* The density filter (radius ~ ``Process.min_feature``) sets the smallest
  member size and removes checkerboarding.
* The projection pushes filtered densities toward 0/1.  Its sharpness
  ``beta`` doubles in steps (continuation) so the optimizer first finds a
  layout, then crisps it up.
* MMA (``mma.py``) handles one variable per voxel and a few constraints.

Backends only need ``Analysis.run_density``; the filter and projection
chain rule is applied here, in NumPy, so it works on every backend.

The result is turned back into a shape: a level set of the filtered density
(level chosen to keep the optimized amount of material), unioned with the
exact interface solids and cut by the exact interface voids, so bolt holes
come out round, not voxelized.

With ``Process(build=..., max_overhang=...)`` one more map follows the
projection, Langelaar's additive manufacturing filter (``printing.py``):
the density that is analysed is the one a printer can make.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sp

from .errors import ModelError
from . import geometry as G
from . import spline
from .backends import AnalysisBackend, Evaluation
from .bodies import Body
from .correct import Design, Loop
from .errorbars import (buckling_data, buckling_rows, check_twice, keeps_buckling, least_buckling, of_constraints,
                        shown, verdict, worst_case)
from .events import Emitter, constraint_data, fields_of, listeners_from, response_catalog
from .interfaces import Part
from .limits import (normalized, normalized_gradient, not_modelled, not_modelled_note, over_limit,
                     reference, unread_buckling_note)
from .optimize import verify, warned
from .optimizers import ConstraintInfo, Optimizer, Phase, Problem, get_optimizer
from .physics.discretize import Discretization
from .physics.fem import VoxelGrid
from .physics.sparse import default_sparse_solver
from .printing import OverhangFilter, PrintCheck, check_print
from .responses import Constraint, Mass, Maximize, Minimize, StressResponse, Volume
from .threads import serial_blas

if TYPE_CHECKING:
    from .body_fitted import Validation

# ---------------------------------------------------------------------------
# Filter and projection
# ---------------------------------------------------------------------------

def density_filter(grid: VoxelGrid, radius: float) -> sp.csr_matrix:
    """Linear 'hat' filter: row-normalized weights max(0, r - dist) between
    element centres.  Rows sum to 1."""
    nx, ny, nz = grid.shape
    ids = np.arange(grid.n_elements)
    i, j, k = ids % nx, (ids // nx) % ny, ids // (nx * ny)
    reach = int(np.ceil(radius / grid.h - 1e-9))
    rows, cols, vals = [], [], []
    for di in range(-reach, reach + 1):
        for dj in range(-reach, reach + 1):
            for dk in range(-reach, reach + 1):
                w = radius - grid.h * np.sqrt(di * di + dj * dj + dk * dk)
                if w <= 0:
                    continue
                ii, jj, kk = i + di, j + dj, k + dk
                ok = (ii >= 0) & (ii < nx) & (jj >= 0) & (jj < ny) & (kk >= 0) & (kk < nz)
                rows.append(ids[ok])
                cols.append((ii + nx * (jj + ny * kk))[ok])
                vals.append(np.full(ok.sum(), w))
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(grid.n_elements,) * 2)
    return sp.diags(1.0 / np.asarray(H.sum(1)).ravel()) @ H


def project(x, beta, eta=0.5):
    """Smoothed Heaviside (Wang et al. 2011) and its derivative."""
    tb, te = np.tanh(beta * eta), np.tanh(beta * (1 - eta))
    t = np.tanh(beta * (x - eta))
    return (tb + t) / (tb + te), beta * (1 - t * t) / (tb + te)


class DesignMap:
    """Design variables z (free voxels) -> element density rho, with the
    chain rule back from d/d(rho) to d/d(z)."""

    def __init__(self, part: Part, grid: VoxelGrid, centers: np.ndarray, radius: float):
        solid = np.zeros(len(centers), bool)
        void = np.zeros(len(centers), bool)
        for s in part.solids():
            solid |= s.evaluate(centers) <= 0
        for v in part.voids():
            void |= v.evaluate(centers) <= 0
        if part.envelope is not None:
            void |= part.envelope.evaluate(centers) > 0
        self.solid, self.void = solid & ~void, void
        self.free = ~(self.solid | self.void)
        if not self.free.any():
            raise ModelError("interfaces leave no free voxels to design")
        self.grid, self.centers = grid, centers
        self.base = self.solid.astype(float)
        self.H = density_filter(grid, radius)
        self.HT = self.H.T.tocsr()
        self.radius = radius
        self.support = None                  # the overhang limit, if there is one
        p = part.process
        if p.max_overhang is not None:
            if p.max_overhang < 45.0:
                raise ModelError(f"generate can hold overhangs to 45 degrees, not to "
                                 f"{p.max_overhang:g}: its cubic voxels hold each other up at 45 degrees. "
                                 "Use max_overhang=45 or more")
            self.support = OverhangFilter(grid.shape, p.build, self.solid, self.void,
                                          part.domain.symmetry)

    @property
    def n(self) -> int:
        return int(self.free.sum())

    def filtered(self, z) -> np.ndarray:
        """Filtered density x~ before projection.  The design is x~ >= 0.5."""
        x = self.base.copy()
        x[self.free] = z
        return self.H @ x

    def __call__(self, z, beta):
        xt = self.filtered(z)
        xp, dxp = project(xt, beta)
        rho = np.where(self.free, xp, self.base)
        fd = self.free * dxp
        tape = None
        if self.support is not None:
            rho, tape = self.support.print(rho)

        def chain(g):
            if tape is not None:
                g = self.support.pull_back(g, tape)
            return (self.HT @ (g * fd))[self.free]
        return rho, chain


    def surface(self, z) -> np.ndarray:
        """The field whose level set is the shape: the filtered density, and
        with an overhang limit what of it can be printed."""
        xt = self.filtered(z)
        return xt if self.support is None else self.support.printable(xt)


# ---------------------------------------------------------------------------
# Density -> shape
# ---------------------------------------------------------------------------

def compose(part: Part, field: G.Shape, blend) -> G.Shape:
    """A generated ``field`` with the part's exact interfaces: unioned with
    its solids (blended by ``blend``), cut by its voids, inside its envelope
    (theory (11.2))."""
    body = G.Union([field, *part.solids()], blend=blend, method="polynomial")
    voids = part.voids()
    if voids:
        body = G.Difference(body, G.Union(voids))
    # The zero padding round the field puts its surface up to half a voxel
    # past the domain's faces, depending on the level: cut it back, so faces
    # on the domain's walls (mating faces) come out flat and in their plane.
    body = G.Intersection(body, G.box_between(part.domain.lo, part.domain.hi))
    if part.envelope is not None:
        body = G.Intersection(body, part.envelope)
    return body


def generated_field(shape: G.Shape) -> tuple[G.Shape, object]:
    """The generated field inside a ``compose``d shape, and its blend."""
    node = shape
    while not isinstance(node, G.Union):
        node = node.base if isinstance(node, G.Difference) else node.a
    return node.children[0], node.blend


def _field_at_level(field_values, origin, h, radius, level) -> G.SampledField:
    return G.SampledField(origin, h, spline.redistance_samples((level - field_values) * 2.0 * radius, h))


def _shape_at_level(part, field_values, origin, h, radius, level, blend):
    return compose(part, _field_at_level(field_values, origin, h, radius, level), blend)


def _material_counter(part: Part, pts: np.ndarray, blend: float):
    """``count(field)``: how many of ``pts`` lie inside ``compose(part, field,
    blend)``.  Only ``field`` changes between calls, so the interfaces are
    evaluated once, and the field only where it decides.

    ``compose`` cuts with sharp booleans, so a point outside the domain or
    the envelope, or inside a void, is never material.  A solid at least
    ``blend`` away does not change the sign of the smooth minimum (4.1):
    with a > 0 and s >= k it lowers a by less than a^2 / 4k, and only while
    a < k.  So away from every solid the field alone decides."""
    room = G.box_between(part.domain.lo, part.domain.hi).evaluate(pts) <= 0
    for v in part.voids():
        room &= v.evaluate(pts) >= 0
    if part.envelope is not None:
        room &= part.envelope.evaluate(pts) <= 0
    pts = pts[room]
    solids = part.solids()
    near = np.zeros(len(pts), bool)
    for s in solids:
        near |= s.evaluate(pts) < blend
    joined, alone = pts[near], pts[~near]

    def count(field: G.Shape) -> int:
        n = np.count_nonzero(field.evaluate(alone) <= 0)
        if len(joined):
            body = G.Union([field, *solids], blend=blend, method="polynomial")
            n += np.count_nonzero(body.evaluate(joined) <= 0)
        return int(n)
    return count


def density_to_shape(part: Part, grid: VoxelGrid, filtered: np.ndarray, rho: np.ndarray,
                     radius: float, blend: float | None = None, subsample: int = 3,
                     level_bounds: tuple = (0.02, 0.98), support: OverhangFilter | None = None,
                     shift: float = 0.0):
    """Shape for a design, with exact interfaces.  Returns ``(shape, level)``.

    The shape is a level set of the filtered density x~, trilinearly
    interpolated between element centres, unioned with the exact interface
    solids and cut by the exact voids.  ``(level - x~) * 2r`` has the right
    sign but is no distance where x~ is flat: a grey gap reads as barely
    outside, and the voxel check's fill (theory (5.2)) would credit it with
    material.  So it is reinitialized to a signed distance
    (``spline.redistance_samples``) before it becomes a shape.

    The level is chosen so the shape holds as much material as the density
    model (``sum(rho)``), measured on a ``subsample``-times finer grid.  At
    exactly 0.5, members one or two voxels thick lose their partial-voxel
    edges and the part comes out lighter and softer than what was optimized.
    ``shift`` is added to that level: above 0 the shape is thinner.

    The empty border rounds the part's edges off where it meets the domain's
    walls.  With an overhang limit (``support``) the plate's side has none,
    or the foot would lift off the plate.
    """
    h = grid.h
    vol = filtered.reshape(grid.shape, order="F")
    origin = np.asarray(grid.origin, float) + 0.5 * h        # first element centre
    if part.domain.symmetry:                                 # rebuild the mirrored half
        a = "xyz".index(part.domain.symmetry)
        origin[a] = grid.origin[a] - (vol.shape[a] - 0.5) * h
        vol = np.concatenate([np.flip(vol, a), vol], axis=a)
    vol = np.pad(vol, 1)                                     # empty border closes the part
    if support is not None:
        vol = support.on_plate(vol)
    origin = tuple(origin - h)
    k = 0.5 * h if blend is None else blend

    # Sample points filling every analysed element.
    off = (np.arange(subsample) + 0.5) / subsample - 0.5
    sub = np.stack(np.meshgrid(off, off, off, indexing="ij"), -1).reshape(-1, 3) * h
    pts = (grid.element_centers()[:, None, :] + sub[None]).reshape(-1, 3)
    target = float(np.sum(rho)) * subsample ** 3
    count = _material_counter(part, pts, k)
    lo, hi = level_bounds                                    # material falls as level rises
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        n = count(_field_at_level(vol, origin, h, radius, mid))
        lo, hi = (mid, hi) if n > target else (lo, mid)
    level = float(np.clip(0.5 * (lo + hi) + shift, *level_bounds))
    return _shape_at_level(part, vol, origin, h, radius, level, k), level


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

@dataclass
class GenerationResult:
    part: Part
    shape: G.Shape            # the generated design, as a regular Shape
    rho: np.ndarray           # final element densities on the analysis grid
    initial: Evaluation
    final: Evaluation
    design_map: DesignMap
    history: list = field(default_factory=list)
    converged: bool = False
    message: str = ""
    seconds: float = 0.0
    backend: str = ""
    level: float = 0.5        # filtered-density level the shape was cut at
    checks: list = field(default_factory=list)   # re-analyses of the shape, per round
    chosen_round: int | None = None              # which check round's design this is
    dropped: list = field(default_factory=list)  # optional mounts that ``generate`` left out of ``part``
    check_tol: float = 0.02
    internal: list = field(default_factory=list)  # labels of generate's own responses (not reported)
    # The shape stage (``refine``), if it ran: ``shape`` is then its spline
    # and ``final`` its last analysis; ``density_shape`` is the density
    # stage's shape, and ``stage`` holds the stage's settings and numbers.
    density_shape: G.Shape | None = None
    stage: dict = field(default_factory=dict)
    # The body-fitted check of the returned shape (``generate(validate=...)``,
    # ``jig.validate``): when present, what the constraints are judged on.
    validation: "Validation | None" = None
    # Why the body-fitted check could not judge the shape, if it refused it:
    # a load that reaches no support (``LoadPathError``).  The shape fails.
    validation_failure: str | None = None
    # What overhangs on ``shape``, printed along ``Process.build``; None
    # without a build direction.  Reported, never part of ``feasible``.
    print_check: PrintCheck | None = None

    @property
    def checked(self) -> dict | None:
        """Responses of the returned shape from its check, if any."""
        return self.checks[self.chosen_round]["check"] if self.checks else None

    @property
    def validated(self) -> dict | None:
        """Responses of the returned shape from its body-fitted check, if
        any: stress responses are the peak averaged nodal value.  A
        response that check cannot compute is missing here
        (``Validation.not_checked``); ``judged`` fills it in."""
        return dict(self.validation.responses) if self.validation is not None else None

    def judged(self) -> tuple[dict, str]:
        """The responses the design is judged on, and where they come from:
        the body-fitted check, else the returned round's voxel check, else
        the density model.  A response the body-fitted check has no reading
        of comes from the next of these that ran."""
        if self.validation is not None:
            rest = dict(self.checked) if self.checks else \
                {k: _value(self.final, k) for k in self.final.responses}
            fill = {k: rest[k] for k in self.validation.not_checked}
            return self.validated | fill, (
                f"the body-fitted check at {self.validation.mesh_info['size']:g} mm "
                "(10-node tetrahedra)")
        if self.checks:
            return dict(self.checked), f"the generated shape (check round {self.chosen_round})"
        return ({k: _value(self.final, k) for k in self.final.responses if k not in self.internal},
                "the density model (no shape check was run)")

    @property
    def grey(self) -> float:
        """Mean 4 rho (1 - rho) over free voxels: 0 = crisp, 1 = all grey."""
        r = self.rho[self.design_map.free]
        return float(np.mean(4 * r * (1 - r)))

    def check(self, voxel: float | None = None, backend="auto") -> Evaluation:
        """Re-analyse the generated *shape* (not the density field) as an
        ordinary study.  This is the number to trust: it sees the smoothed
        surface and the exact holes."""
        study = self.part.to_study(self.shape)
        return verify(study, {}, voxel or self.part.domain.voxel, backend)

    def validate(self, size: float | None = None) -> "Validation | None":
        """Analyse the generated shape on 10-node tetrahedra of edge
        ``size`` mm (default: half the analysis voxel; ``jig.validate``) and
        keep it as ``validation``: from then on the report and ``judged``
        use it.  Returns it.

        A shape with a load that reaches no support cannot be analysed:
        that is kept as ``validation_failure`` and the shape fails
        (``None`` is returned).  Other model errors raise."""
        self.validation, self.validation_failure = body_fitted_check(
            self.part, self.shape, True if size is None else size, self.rho, self.design_map.grid.h)
        return self.validation

    def emit_validation(self, emit: Emitter, size) -> None:
        """The body-fitted check as an event, run first if no round ran it."""
        if self.validation is None and self.validation_failure is None:
            self.validate(None if size is True else size)
        if self.validation is None:            # a load reaches no support: the shape fails
            emit.emit("note", {"level": "warning",
                               "text": f"body-fitted check refused the shape: {self.validation_failure}"})
        elif emit.active:
            vertices, triangles, surface_fields = self.validation.surface_fields()
            emit.emit("validation", {"iterations": len(self.history), **self.validation_data()},
                      {"vertices": vertices, "triangles": triangles.astype(np.uint32),
                       **surface_fields})

    def report(self) -> str:
        p = self.part
        rows = [f"Part '{p.name}' [{self.backend}]: {self.message} ({self.seconds:.0f} s, "
                f"{len(self.history)} iterations, {self.design_map.n} design voxels, "
                f"filter radius {self.design_map.radius:.2f} mm, grey {self.grey:.3f}, "
                f"surface at level {self.level:.2f})",
                "", "Responses (initial uniform density -> generated):"]
        if self.stage:
            s = self.stage
            rows[0] += (f"\nShape stage: {s['iterations']} iterations on a {s['voxel']:g} mm grid, "
                        f"spline spacing {s['spacing']:g} mm, {s['n_design']} coefficients "
                        f"({s['seconds']:.0f} s)")
            if s.get("min_thickness"):
                t = s["thinnest"]
                rows[0] += (f"\nMembers: at least {s['min_thickness']:g} mm thick asked, " + (
                    "met" if t is None else
                    f"{t:.2g} mm at the thinnest" + ("" if s["thick_enough"] else " (NOT MET)")))
            rows[-1] = "Responses (initial uniform density -> shape stage, finite-cell model):"
        for k in self.final.responses:
            if k in self.internal:   # regional stress constraints added by generate
                continue
            a = self.initial.peaks.get(k, self.initial.responses[k])
            b = self.final.peaks.get(k, self.final.responses[k])
            rows.append(f"  {k:<22s} {a:10.4g} -> {b:10.4g}")
        values, src = self.judged()
        if p.constraints:
            rows += ["", f"Constraints, on {src}:"]
            errors = (self.checks[self.chosen_round].get("error") or {}) if self.checks else {}
            for c in p.constraints:
                lab = c.response.label
                v = values[lab]
                error = errors.get(lab) if self.validation is None else None
                tag, note = verdict(c, v, error, self.check_tol)
                if self.validation is not None and lab in self.validation.not_checked:
                    note += ("  (voxel check; " if self.checks else "  (density model; ") + \
                        f"not checked body-fitted: {self.validation.not_checked[lab]})"
                    if not self.checks:       # the density model is no verdict on a shape
                        tag = "NOT CHECKED"
                elif self.validation is not None and self.checks:
                    note += f"  (voxel check {self.checked[lab]:.4g})"
                rows.append(f"  [{tag}] {lab} = {shown(v, error)} {c.sense} {c.limit:g}{note}")
            dropped = self.checks[self.chosen_round].get("unsupported_loads", 0) \
                if self.checks and self.validation is None else 0
            if self.validation_failure:
                rows.append("  [VIOLATED] load path: the body-fitted check found a piece that "
                            "carries a load and touches no support")
            elif dropped:
                rows.append(f"  [VIOLATED] load path: {dropped} loaded node(s) reach no support "
                            "through material")
            row = self.checks[self.chosen_round] if self.checks and self.validation is None else {}
            if row.get("pieces", 1) > 1 or "apart" in row:
                rows.append(f"  [VIOLATED] one piece: the shape is in {row['pieces'] + bool(row.get('loose_volume'))} "
                            "pieces" + (f" ({', '.join(row['apart'])} apart from the rest)" if "apart" in row else "")
                            + ".  Join them (a jig.KeepIn plate, say), or leave out the interfaces that carry nothing")
            if row.get("necks"):
                rows.append("  [UNSURE] necks: " + ", ".join(f"{k} hangs by {v:.2g} mm or less" for k, v in row["necks"].items())
                            + ", under a voxel of this check, which cannot tell the stress there.  A finer "
                            "check_voxel or the body-fitted check would; Process(min_thickness=...) asks for more")
            if row.get("loose_volume"):
                rows.append(f"  LOOSE: {row['loose_volume']:.4g} mm^3 in pieces that touch no support")
            if self.checks:
                rows += [f"  OUTSIDE ITS RANGE: {w}"
                         for w in self.checks[self.chosen_round].get("warnings", [])]
        if self.validation is not None:
            if not self.validation.one_piece:
                rows.append(f"  [VIOLATED] one piece: the shape is in {self.validation.mesh_info['pieces']} pieces "
                            "that touch each other nowhere, each held by its own support.  Join them (a "
                            "jig.KeepIn plate, say), or leave out the interfaces that carry nothing")
            rows += self.validation.buckling_rows(self.check_tol)
        elif self.checks and self.checks[self.chosen_round].get("buckling"):
            rows += buckling_rows(self.checks[self.chosen_round], self.check_tol)
        else:
            rows += unread_buckling_note(p, "it takes the body-fitted check (result.validate())")
        rows += not_modelled_note(self.validation or self.final, self._buckling_checked())
        for row in self.checks:
            rows.append(f"  round {row['round']} after {row['iterations']} iterations"
                        f"{' (returned)' if row['round'] == self.chosen_round else ''}: "
                        + ", ".join(f"{k} model {row['model'][k]:.4g} / shape {row['check'][k]:.4g}"
                                    + (f" / body-fitted {row['body_fitted'][k]:.4g}"
                                       if k in (row.get("body_fitted") or {}) else "")
                                    for k in row["model"])
                        + ("; refused by the body-fitted check"
                           if "body_fitted" in row and row["body_fitted"] is None else "")
                        + (f"; NO LOAD PATH ({row['unsupported_loads']} loaded nodes)"
                           if row.get("unsupported_loads") else ""))
        if self.validation is not None:
            v = self.validation
            i = v.mesh_info
            rows += ["", f"Body-fitted check: {i['elements']} tetrahedra, {i['unknowns']} unknowns, "
                         f"size {i['size']:g} mm, surface within {i['surface_error_max']:.2g} mm "
                         f"({sum(v.timings.values()):.0f} s)"]
            if i.get("loose_pieces"):
                rows.append(f"  LOOSE: {i['loose_pieces']} piece(s) of {i['loose_volume']:.4g} mm^3 "
                            "touch no support; held still in the check, but loose in the part")
            rows += [f"  {k:<22s} {values[k]:10.4g}" + (f"  (unaveraged {v.unaveraged[k]:.4g})"
                                                        if k in v.unaveraged else "")
                     for k in v.responses]
            rows += [f"  {k:<22s} NOT CHECKED: {why}" for k, why in v.not_checked.items()]
        if self.print_check is not None:
            rows += ["", self.print_check.report()]
        return "\n".join(rows)

    def to_dict(self) -> dict:
        return {"part": self.part.to_dict(), "final_responses": self.final.responses,
                "initial_responses": self.initial.responses, "grey": self.grey, "level": self.level, "checks": self.checks,
                "chosen_round": self.chosen_round, "internal": self.internal,
                **({"dropped": self.dropped} if self.dropped else {}),
                "message": self.message, "history": self.history, "seconds": self.seconds,
                "backend": self.backend, "not_modelled": not_modelled(self.validation or self.final, self._buckling_checked()),
                **({"stage": self.stage} if self.stage else {}),
                **({"validation": self.validation_data()} if self.validation is not None else {}),
                **({"validation_failure": self.validation_failure}
                   if self.validation_failure else {}),
                **({"print_check": self.print_check.to_dict()} if self.print_check is not None else {})}

    def _buckling_checked(self) -> bool:
        """Whether the voxel check, where it is the verdict, read the factors."""
        b = (self.checks[self.chosen_round].get("buckling") or {}) if self.checks and self.validation is None else {}
        return bool(b.get("factors")) and not b.get("not_checked")

    def validation_data(self) -> dict:
        """The body-fitted check as plain data, with ``feasible``: every
        constraint met on it within ``check_tol``, and no load case buckling
        below ``Part.min_buckling_factor`` (``Validation.buckling_met``), in one
        piece (``Validation.one_piece``).  A constraint it has no
        reading of must be met on the voxel check instead; with neither, the
        design is not feasible."""
        out = self.validation.to_dict()
        values, skipped = self.judged()[0], self.validation.not_checked
        out["feasible"] = self.validation.one_piece and self.validation.buckling_met(self.check_tol) and all(
            over_limit(c, values[c.response.label]) <= self.check_tol
            and (bool(self.checks) or c.response.label not in skipped) for c in self.part.constraints)
        return out


#: The default body-fitted check's budget: about this many tetrahedra at
#: most.  Meshing and solving cost about 1.4 ms per tetrahedron (a 51,000
#: tetrahedron bracket: 33 s to mesh, 38 s to solve) and memory grows with
#: it, so the default stays a few minutes on a desktop.
DEFAULT_TETRAHEDRA = 100_000
#: The same without PARDISO.  SuperLU keeps its whole factor in memory in
#: double precision: 2 GB for 33,000 tetrahedra, 5.4 GB for 64,000.
SUPERLU_TETRAHEDRA = 40_000
#: fTetWild's tetrahedra per mm^3 at edge length a, times a^3: a regular
#: tetrahedron holds a^3 / (6 sqrt 2), i.e. 8.5 per a^3; fTetWild's meshes
#: of generated shapes come out about 1.2 times denser.
TETRAHEDRA_PER_EDGE_CUBE = 10.0


def validation_size(validate, part: Part, volume: float | None = None) -> float | None:
    """The element size (mm) a ``validate`` argument asks for: a number is
    the size, ``False``/``None`` is no validation, and ``True`` the default.

    The default is half the part's analysis voxel: the generated shape is
    sampled on the analysis grid, so its smallest features are a few voxels
    across (``Process.min_feature`` is 2.5 voxels in the examples), and half
    a voxel puts about five quadratic tetrahedra through them.  Given the
    shape's ``volume`` (mm^3), it is coarsened so the mesh stays near
    ``DEFAULT_TETRAHEDRA`` elements, or ``SUPERLU_TETRAHEDRA`` where PARDISO
    is not there to solve it."""
    if validate is None or validate is False:
        return None
    if validate is True:
        size = 0.5 * part.domain.voxel
        if volume:
            most = DEFAULT_TETRAHEDRA if default_sparse_solver() == "pardiso" else SUPERLU_TETRAHEDRA
            size = max(size, (TETRAHEDRA_PER_EDGE_CUBE * volume / most) ** (1 / 3))
        return size
    if isinstance(validate, (int, float)) and validate > 0:
        return float(validate)
    raise ModelError(f"validate must be True or a positive element size in mm, not {validate!r}")


def _initial_fraction(part, an, dm) -> float:
    """Start from the density that meets a mass/volume budget, if there is one."""
    for c in part.constraints:
        if isinstance(c.response, (Mass, Volume)) and c.sense == "<=":
            empty = an.amount(dm(np.zeros(dm.n), 1.0)[0], c.response)
            full = an.amount(dm(np.ones(dm.n), 1.0)[0], c.response)
            return float(np.clip((c.limit - empty) / max(full - empty, 1e-30), 0.05, 0.95))
    if isinstance(part.objective, Minimize) and isinstance(part.objective.response, (Mass, Volume)):
        return 1.0   # least material under stiffness/stress limits: start feasible, carve away
    return 0.5


def _value(ev: Evaluation, label: str) -> float:
    """Reported value of a response: the true peak for stress, else the value."""
    return ev.peaks.get(label, ev.responses[label])


#: The narrowest neck that a voxel check is believed on, in its voxels: an
#: aluminium lever on necks of 0.7 passed it, and read from under its stress
#: limit to sixteen times over on tetrahedra, mesh by mesh (theory §12.2).
LEAST_NECK = 1.0


def judge_check(constraints, ev: Evaluation, check_tol: float, errors: dict | None = None,
                least_factor: float = 1.0, interfaces=()) -> dict:
    """A shape check's verdict: the shape's values, how many loaded nodes
    reach no support through material (``Discretization.unsupported_loads``),
    what it falls into (``Discretization.pieces``), its buckling factors,
    and ``feasible``: every constraint met within ``check_tol``, and every
    factor at least ``least_factor``, also if their values are off by their
    errors (``errorbars``), in one piece, and every load
    carried to a support (and every heat source to a sink).  A shape that
    drops a load fails whatever its numbers say.  ``interfaces``: a Part's,
    to name those on a piece of their own, or on a neck too thin for this
    grid to tell its stress (``LEAST_NECK``)."""
    shape_vals = {k: _value(ev, k) for k in ev.responses}
    unsupported, pieces, extra = ev.discretization.unsupported_loads(ev.fields["rho"]), ev.discretization.pieces(), {}
    if pieces is not None:
        unsupported = max(unsupported, pieces.lost)
        extra = {"pieces": pieces.held, "loose_volume": float(sum(pieces.loose))}
        if apart := _interfaces_apart(interfaces, pieces):
            extra["apart"] = apart
        ends = {i.name: s for i in interfaces if (s := i.solid()) is not None}
        if necks := ev.discretization.necks(ends, LEAST_NECK * ev.discretization.grid.h):
            extra["necks"] = necks
    worst = worst_case(constraints, shape_vals, errors)
    feasible = unsupported == 0 and extra.get("pieces", 1) <= 1 and not extra.keys() & {"apart", "necks"} \
        and keeps_buckling(least_buckling(ev), least_factor, check_tol) \
        and all(over_limit(c, worst[c.response.label]) <= check_tol for c in constraints)
    return {"check": shape_vals, "unsupported_loads": unsupported, "feasible": feasible,
            **extra, **buckling_data(ev, least_factor),
            "error": of_constraints(constraints, errors),
            **warned(ev)}


def member_size(part: Part) -> float:
    """The least thickness of the part's members, mm: what its process asks
    for, else what the density filter leaves."""
    return max(part.process.min_feature, part.process.min_thickness, 1.5 * part.domain.voxel)


def better(density: dict, shape: dict, objective) -> bool:
    """Whether the density stage's design comes out of its check better than
    the shape stage's: it meets the limits, and the other does not or has the
    worse objective."""
    return density["feasible"] and (not shape["feasible"] or objective(density) < objective(shape))


def _density_design(part, result, design, checks, chosen, hidden, dm, validate,
                    why="the shape stage did not improve on it") -> "GenerationResult":
    """``result`` with the density stage's design in place of the shape stage's."""
    v = failure = None
    if validate:
        v, failure = body_fitted_check(part, design.shape, validate, design.rho, part.domain.voxel)
    return replace(result, shape=design.shape, final=design.final, level=design.level, checks=checks,
                   chosen_round=chosen, validation=v, validation_failure=failure, internal=hidden, stage=None,
                   density_shape=None, print_check=check_print(part, design.shape, dm),
                   message=f"{design.message}; this is the density stage's design: {why}")


def body_fitted_check(part, shape, size, rho, h) -> tuple:
    """``(Validation, None)`` of ``shape`` at ``size`` mm (``True``: the
    default for the material that the densities ``rho`` hold on an ``h`` mm
    grid), or ``(None, why)`` if a load of it reaches no support."""
    from .body_fitted import validate
    from .errors import LoadPathError
    study = part.to_study(shape)
    volume = float(np.sum(rho)) * h ** 3 * (2 if part.domain.symmetry else 1)
    volume += sum(b.volume(study.domain) for b in study.bodies)       # they are meshed too
    gc.collect()        # the voxel check's factor, before this check needs the memory
    try:
        return validate(study, {}, validation_size(size, part, volume)), None
    except LoadPathError as e:
        return None, str(e)
    finally:
        gc.collect()    # and this one's: they sit in reference cycles


def correct(part, design: Design, backend, emit: Emitter, *, again, targets, scales, history, rows,
            check_voxel, check_rounds, check_tol, validate, validate_rounds, stage=None,
            rho=None, at_level=None) -> Design:
    """Run ``correct.Loop`` for the density stage, or for the shape stage
    (``stage="shape"``): the design to return, with ``rows`` filled in.
    ``rho``: the densities the body-fitted mesh is sized by, if not the design's."""
    tag = {"stage": stage} if stage else {}
    sign = -1.0 if isinstance(part.objective, Maximize) else 1.0

    def by_label(values):
        return {c.response.label: values[i] for i, c in enumerate(part.constraints)}

    def check(design):
        ev, errors, note = check_twice(part.to_study(design.shape), {}, check_voxel, backend, member_size(part))
        if note and not rows:
            emit.emit("note", {"level": "warning", "text": note})
        model = {c.response.label: _value(design.final, c.response.label) for c in part.constraints}
        row = {"round": len(rows), "iterations": len(history), "targets": list(targets),
               "model": model, **judge_check(part.constraints, ev, check_tol, errors, part.min_buckling_factor,
                                             part.interfaces)}
        rows.append(row)
        if emit.active:
            grid = emit.grid(f"check@{check_voxel:g}", ev.discretization.grid, "check", part.domain.symmetry)
            emit.emit("check", {"round": row["round"], **tag, "iterations": len(history), "voxel": check_voxel,
                                "grid": grid, **({} if stage else {"level": design.level}),
                                "targets": by_label(targets), "model": model, "shape": row["check"],
                                "feasible": row["feasible"], "error": row["error"],
                                **{k: row[k] for k in ("pieces", "loose_volume", "apart", "necks", "buckling") if k in row},
                                "unsupported_loads": row["unsupported_loads"], **warned(ev)},
                      fields_of(ev))

    def announce(rnd, moved, body_fitted):
        emit.emit("round.started", {"round": rnd, **tag, "targets": by_label(targets),
                                    "retargeted": [part.constraints[i].response.label for i in moved],
                                    **({"body_fitted": body_fitted} if body_fitted else {})})

    loop = Loop(part.constraints, lambda values: sign * values[part.objective.response.label], targets,
                scales, check_tol, again, check, None if not validate else
                lambda d: body_fitted_check(part, d.shape, validate, d.rho if rho is None else rho,
                                            part.domain.voxel), announce, rows,
                at_level if isinstance(part.objective, Minimize)
                and isinstance(part.objective.response, (Mass, Volume)) else None,
                trim=not stage, margin=0.03 if stage else 0.0)        # the shape stage's optimizer has done it, and keeps more than the check asks
    best = loop.run(design, check_rounds, validate_rounds)
    if best.round != len(rows) - 1:
        best.message += f"; returning the design from check round {best.round}"
    return best


def regional_boxes(centers: np.ndarray, h: float, k: int) -> list:
    """Split element centres into ``k`` groups of about equal size by
    recursive bisection across the widest extent; returns one box per group.
    Cut planes sit between element layers, so every element is in exactly
    one box; outer faces are open (very large)."""
    big = 1e6
    out = []

    def split(pts, lo, hi, n):
        if n <= 1 or len(pts) < 2:
            out.append(G.box_between(tuple(lo), tuple(hi)))
            return
        a = int(np.argmax(np.ptp(pts, axis=0)))
        vals = np.sort(pts[:, a])
        n_left = n // 2
        cut = vals[int(len(vals) * n_left / n)] - 0.5 * h     # between layers
        left = pts[:, a] < cut
        if left.all() or not left.any():                     # one layer only
            out.append(G.box_between(tuple(lo), tuple(hi)))
            return
        hi_l, lo_r = hi.copy(), lo.copy()
        hi_l[a] = lo_r[a] = cut
        split(pts[left], lo, hi_l, n_left)
        split(pts[~left], lo_r, hi, n - n_left)

    split(np.asarray(centers, float), np.full(3, -big), np.full(3, big), k)
    return out


def split_stress(part: Part, study, centers: np.ndarray, h: float, stress_regions: int,
                 disc: Discretization, room: np.ndarray):
    """Give ``study`` the internal constraints: each stress constraint over
    the whole part split into ``stress_regions`` regional ones (balanced
    boxes over ``centers``), the rest as written.  Returns ``(internal,
    hidden)``: (index of your constraint, response, sense) per internal
    constraint, and the labels of the regional responses.

    A region where the response reads nothing is left out: the aggregate of
    no samples is 0/0.  That is asked of ``disc``, the grid the study is
    analysed on, and ``room`` (Ne,), its elements that can hold material.
    The other regions keep their boxes and labels."""
    internal, hidden, boxes = [], [], None
    for i, c in enumerate(part.constraints):
        r = c.response
        if isinstance(r, StressResponse) and r.within is None and stress_regions > 1:
            if boxes is None:
                boxes = regional_boxes(centers, h, stress_regions)
            read = disc.centers[(disc.stress_mask(r.ignore_near_bcs) > 0) & room]
            if not len(read):
                raise ModelError(f"stress response {r.label!r} reads no element that can hold "
                                 f"material: all of them are within ignore_near_bcs = "
                                 f"{r.ignore_near_bcs:g} mm of a support or load.  Lower ignore_near_bcs")
            for j, box in enumerate(boxes):
                if not (box.evaluate(read) <= 0).any():
                    continue
                regional = replace(r, name=f"{r.label}[{j}]", within=box)   # same measure
                internal.append((i, regional, c.sense))
                hidden.append(regional.label)
            study.monitor.append(r)   # still evaluated, for reports and checks
        else:
            internal.append((i, r, c.sense))
    study.constraints = [Constraint(r, sense, part.constraints[i].limit) for i, r, sense in internal]
    return internal, hidden


@serial_blas()
def generate(part: Part, backend: "str | AnalysisBackend" = "auto", maxiter: int = 200,
             beta_max: float = 16.0, beta_every: int = 40, move: float | None = None,
             tol: float = 0.01, init: float | None = None, check_voxel: float | None = None,
             check_rounds: int = 3, refine_iters: int = 60, check_tol: float = 0.02,
             stress_regions: int = 8, verbose: bool = True, on_event=None,
             run_id: str | None = None,
             optimizer: "str | Optimizer" = "mma", shape_stage: "bool | None" = None,
             shape_iters: int = 30, shape_voxel: float | None = None,
             shape_spacing: float | None = None,
             validate: "bool | float" = True, validate_rounds: int = 2) -> GenerationResult:
    """Topology-optimize ``part``: one density variable per free voxel.

    ``beta`` (projection sharpness) starts at 1 and doubles every
    ``beta_every`` iterations, or sooner once the design stops changing,
    up to ``beta_max``.  The MMA move limit shrinks as ``move * 4 / beta``
    once beta passes 4, which keeps the sharp-projection phase stable.
    The schedule is jig's choice, in the manner of Wang, Lazarov & Sigmund
    2011; papers each use their own (theory §9.5).
    Stops when the largest change in a design variable falls below ``tol``
    at full sharpness, or after ``maxiter``.

    **Stress constraints** are the hard case: stress is local, and a single
    aggregate over the whole part gives MMA a poor model of how removing
    material in one place raises stress in another.  So each stress
    constraint is split internally into ``stress_regions`` regional
    constraints (balanced boxes over the part; a box that
    ``ignore_near_bcs`` covers is left out), the aggregates are
    recalibrated every iteration (damped) to track the true peaks, the move
    limit defaults to 0.05 instead of 0.2, and least-mass problems start
    from the full design (feasible) rather than half density.  Your
    constraints are reported and checked as written.

    **Checking on the real shape.**  The density model is coarse and reads
    stress low (thin members, smeared surfaces).  With ``check_voxel`` the
    generated *shape* is re-analysed on that (finer) grid after the run.
    Any constraint it violates by more than ``check_tol`` (a fraction of its
    limit; for a limit of 0, an amount in the response's unit) is tightened
    in the density model by the measured gap, and the optimization continues
    from where it was for ``refine_iters`` iterations; up to
    ``check_rounds`` times.  The constraints you wrote are never changed:
    only the internal targets the density model aims at.

    **Watching the run.**  ``on_event`` is a listener or a list of listeners
    (``jig.events``, ``docs/icd.md``), called with every event: one
    ``evaluation`` per iteration with the density field, one ``check`` per
    shape check with the shape's stress field, and so on.  ``verbose`` adds a
    ``ConsoleListener``; ``run_id`` names the run.  A listener that raises
    ``jig.CancelRun`` stops the run.

    **The optimizer** updates the design variables each iteration:
    ``"mma"`` (default), any name in ``jig.available_optimizers()``, or an
    instance such as ``jig.MMAOptimizer(move=0.1)``, which is copied, never
    changed.  ``jig.optimizers`` defines the protocol.  ``move`` is
    shorthand for the MMA option of that name.

    **The shape stage** (``shape_stage``; by default wherever there is a
    ``check_voxel``, unless the part touches another elastic body) follows
    the density stage with ``jig.refine``: the
    shape becomes a smooth B-spline level set (coefficients
    ``shape_spacing`` mm apart, default the voxel), optimized for
    ``shape_iters`` iterations with the finite-cell model on a
    ``shape_voxel`` grid (default ``check_voxel``, the check's own model, but
    no finer than half the density grid's voxel).
    The shape check then judges the spline shape, and
    the density stage runs no checks of its own.

    **The body-fitted check** (``validate``, on by default: ``True`` for
    half the analysis voxel, coarsened if needed to keep the mesh near
    ``DEFAULT_TETRAHEDRA``; an element size in mm; or ``False`` to skip it)
    analyses the shape that the check rounds leave once more, on 10-node
    tetrahedra that follow its surface (``jig.validate``).  If it fails and
    there is a ``check_voxel``, the targets are re-aimed at what it read, the
    optimization goes on for another round, and the new shape is checked both
    ways, up to ``validate_rounds`` times (0: only judge).  It stops at the
    first shape that passes; if none does, the one closest to passing is
    returned.  Each such round costs ``refine_iters`` iterations and both checks.
    It is the final verdict: ``result.validation``, and the report
    judges the constraints on it, with the voxel check beside them, and the
    buckling factor of every load case against ``Part.min_buckling_factor``.
    A shape with a load that reaches no support fails it
    (``result.validation_failure``) instead of raising.  Its mesher does not
    repeat itself, so a run that this check corrects is not bitwise
    repeatable; with ``validate_rounds=0`` every design is.

    Every voxel check also tests the load path: a shape whose loads reach
    no support through material fails that round whatever its numbers.
    """
    if maxiter < 1 or beta_every < 1:
        raise ModelError(f"generate needs maxiter >= 1 and beta_every >= 1, got {maxiter} and {beta_every}")
    if check_voxel is not None and not check_voxel > 0:
        raise ModelError(f"check_voxel must be a positive size in mm, not {check_voxel}")
    if check_rounds < 0 or validate_rounds < 0:
        raise ModelError(f"check_rounds and validate_rounds must be 0 or more, got {check_rounds} and "
                         f"{validate_rounds}")
    validate_size = validation_size(validate, part)        # refuses a bad value up front
    if validate is True:
        validate_size = True                                # sized at the end, to the design
    if isinstance(optimizer, Optimizer):
        if move is not None:
            raise TypeError("give move to the optimizer instance, e.g. MMAOptimizer(move=0.1)")
        opt = get_optimizer(optimizer)
    else:
        opt = get_optimizer(optimizer, **({} if move is None else {"move": move}))
    emit = Emitter(listeners_from(on_event, verbose), run_id)
    settings = dict(maxiter=maxiter, beta_max=beta_max, beta_every=beta_every, tol=tol,
                    init=init, check_voxel=check_voxel, check_rounds=check_rounds,
                    refine_iters=refine_iters, check_tol=check_tol, stress_regions=stress_regions,
                    validate=validate_size, validate_rounds=validate_rounds)
    if shape_stage is None:
        shape_stage = check_voxel is not None and not any(isinstance(c.against, Body) for c in part.all_contacts())
    if shape_stage:
        settings["stage"] = dict(iters=shape_iters, voxel=shape_voxel, spacing=shape_spacing)
    try:
        part, settings["dropped"] = _leave_out(part, backend, optimizer, move, settings)
        return _generate(part, backend, emit, opt, **settings)
    except BaseException as e:
        emit.fail(e)
        raise


def _leave_out(part: Part, backend, optimizer, move, settings: dict) -> tuple[Part, list]:
    """``part`` without the optional mounts that a generated design does not
    reach, and their names.  A mount that nothing reaches carries nothing, but
    its boss would stay, as the density model holds it solid.  So the density
    stage runs ahead, unheard, until it reaches every mount that is left."""
    names = []
    while any(not getattr(i, "required", True) for i in part.interfaces):
        opt = get_optimizer(optimizer, **({} if isinstance(optimizer, Optimizer) or move is None else {"move": move}))
        ahead = _generate(part, backend, Emitter([]), opt, **{
            **settings, "check_voxel": None, "validate": None, "stage": None})
        ev = ahead.check(settings["check_voxel"] or 0.5 * part.domain.voxel)
        pieces = ev.discretization.pieces()
        apart = set() if pieces is None else set(_interfaces_apart(part.interfaces, pieces))
        out = [i for i in part.interfaces if i.name in apart and not getattr(i, "required", True)]
        if not out:
            break
        names += [i.name for i in out]
        part = replace(part, interfaces=[i for i in part.interfaces if i not in out])
    return part, names


def _interfaces_apart(interfaces, pieces) -> list:
    """The names of the interfaces whose material is on another piece than
    the largest."""
    return list(dict.fromkeys(
        i.name for _, _, _, pts in pieces.others for i in interfaces
        if (s := i.solid()) is not None and (s.evaluate(pts) < 0).any()))


def _generate(part, backend, emit: Emitter, opt: Optimizer, *, maxiter, beta_max, beta_every,
              tol, init,
              check_voxel, check_rounds, refine_iters, check_tol, stress_regions,
              validate=None, validate_rounds=2, stage=None, dropped=()) -> GenerationResult:
    t0 = time.time()
    held = part.mount_constraints()
    labels = {c.response.label for c in part.constraints}
    if any(c.response.label not in labels for c in held):       # what every required mount must carry
        part = replace(part, constraints=[*part.constraints, *held])
    study = part.to_study()
    probe = Discretization(study)
    radius = max(part.process.min_feature, part.process.min_thickness, 1.5 * probe.grid.h)
    dm = DesignMap(part, probe.grid, probe.centers, radius)
    internal, hidden = split_stress(part, study, probe.centers[~dm.void], probe.grid.h,
                                    stress_regions, probe, ~dm.void)
    an = study.analysis(backend)
    disc = an.discretization

    obj = study.objective.response.label
    sign = -1.0 if isinstance(study.objective, Maximize) else 1.0
    steering = [obj, *(r.label for _, r, _ in internal)]    # what the optimizer reads
    problem = Problem(
        n=dm.n, lo=0.0, hi=1.0, objective=obj,
        objective_kind=study.objective.response.kind, maximize=sign < 0,
        constraints=tuple(ConstraintInfo(r.label, r.kind, sense, i)
                          for i, r, sense in internal))
    reason = opt.supports(problem)
    if reason:
        raise ModelError(f"optimizer {opt.name!r} cannot solve this problem: {reason}")
    opt.setup(problem)
    targets = [c.limit for c in part.constraints]   # what the density model aims at
    z = np.full(dm.n, _initial_fraction(part, an, dm) if init is None else init)
    history: list[dict] = []
    state = {"initial": None, "f_ref": None, "scales": None, "beta": 1.0, "round": 0, "probes": 0}

    emit.start("generate", {
        "name": part.name, "backend": an.backend.name,
        "settings": {"maxiter": maxiter, "beta_max": beta_max, "beta_every": beta_every,
                     "move": opt.options().get("move"), "tol": tol, "init": init,
                     "check_voxel": check_voxel, "check_rounds": check_rounds,
                     "refine_iters": refine_iters, "check_tol": check_tol,
                     "stress_regions": stress_regions,
                     # (1.6) the default size is chosen at the end, from the design
                     "validate": None if validate is True else validate,
                     **({"validate_auto": True} if validate is True else {}),
                     "validate_rounds": validate_rounds,
                     "optimizer": {"name": opt.name, **opt.options()},
                     **({"shape_stage": stage} if stage else {})},
        "definition": part.to_dict(),
        "objective": {"label": obj, "sense": "max" if sign < 0 else "min",
                      "unit": study.objective.response.unit},
        "constraints": constraint_data(part.constraints),
        "responses": response_catalog(study, hidden),
        "design": {"n_design": dm.n, "filter_radius": dm.radius, "internal": hidden}})
    if dropped:
        emit.emit("note", {"level": "warning", "text": "left out, as nothing would have reached "
                           f"{'it' if len(dropped) == 1 else 'them'}: {', '.join(dropped)} (required=False)"})
    grid = emit.grid("analysis", disc.grid, "analysis", part.domain.symmetry,
                     {"state": np.where(dm.free, 0, np.where(dm.solid, 1, 2)).astype(np.uint8)}
                     if emit.active else None)

    def targets_by_label():
        return {c.response.label: targets[i] for i, c in enumerate(part.constraints)}
    emit.emit("round.started", {"round": 0, "targets": targets_by_label(), "retargeted": []})

    def evaluate(rho, gradients=True, damping=0.5):
        ev = an.run_density(rho, gradients)
        for lab in an.stress_scales:
            an.recalibrate(ev, lab, 1.0 if state["initial"] is None else damping,
                           ev.gradients if gradients else None)
        ev.require_finite(steering)
        return ev

    def problem_values(ev, rho, chain=None):
        """The optimizer's f0 and g (and, with ``chain``, their gradients in z)."""
        f0 = sign * ev.responses[obj] / state["f_ref"]
        df = None if chain is None else sign * ev.gradients[obj] / state["f_ref"]
        if dm.support is not None:           # material under the required solids (9.10)
            state["unsupported"], d = dm.support.unsupported(rho)
            f0 += state["unsupported"]
            df = None if chain is None else df + d
        df0 = None if chain is None else chain(df)
        g, dg = [], []
        for i, r, sense in internal:
            aim = targets[i], state["scales"][i]
            g.append(normalized(sense, ev.responses[r.label], *aim))
            if chain is not None:
                dg.append(chain(normalized_gradient(sense, ev.gradients[r.label], *aim)))
        g = np.array(g, dtype=float)
        dg = np.vstack(dg) if dg else np.zeros((0, dm.n))
        return f0, df0, g, dg

    def trial(z_trial):
        """``probe`` for the optimizer: one analysis without gradients, with
        beta, targets and stress scales frozen (no recalibration)."""
        state["probes"] += 1
        rho_t, _ = dm(np.asarray(z_trial, float), state["beta"])
        ev = an.run_density(rho_t, gradients=False)
        ev.require_finite(steering)
        f0, _, g, _ = problem_values(ev, rho_t)
        return f0, g

    def iterate(z, n_iters, beta_every_):
        since_beta, change = 0, 1.0
        for _ in range(n_iters):
            beta = state["beta"]
            rho, chain = dm(z, beta)
            ev = evaluate(rho)
            if state["initial"] is None:
                state["initial"], state["f_ref"] = ev, abs(ev.responses[obj]) or 1.0
                state["scales"] = [reference(c.limit, ev.responses[c.response.label])
                                   for c in part.constraints]
            f0, df0, g, dg = problem_values(ev, rho, chain)

            probes_before = state["probes"]
            unsupported = {"unsupported": state["unsupported"]} if dm.support is not None else {}
            z_new = opt.step(z, f0, df0, g, dg, trial)
            change = float(np.abs(z_new - z).max())
            z = z_new
            r = rho[dm.free]
            grey = float(np.mean(4 * r * (1 - r)))
            history.append({"iter": len(history), "beta": beta, "change": change,
                            "grey": grey, **unsupported, **ev.responses})
            emit.emit("evaluation", {"index": len(history) - 1, "round": state["round"],
                                     "grid": grid, "beta": beta, "change": change, "grey": grey,
                                     "responses": ev.responses,
                                     "optimizer": {**opt.info(),
                                                   "probes": state["probes"] - probes_before}},
                      fields_of(ev) if emit.active else None)

            since_beta += 1
            if beta < beta_max and (since_beta >= beta_every_ or change < tol):
                state["beta"], since_beta = min(2 * beta, beta_max), 0
                opt.phase(Phase("beta", state["beta"], state["round"]))
            elif beta >= beta_max and change < tol:
                return z, True, f"converged (max change {change:.4f} < {tol})"
        return z, False, f"stopped after {n_iters} iterations (max change {change:.3f})"

    def finish(z, shift=0.0):
        rho, _ = dm(z, state["beta"])
        final = evaluate(rho, gradients=False, damping=1.0)
        shape, level = density_to_shape(part, disc.grid, dm.surface(z), rho, dm.radius,
                                        support=dm.support, shift=shift)
        return rho, final, shape, level

    def made(z, beta_every_, n_iters, rnd=0, shift=0.0):
        z, converged, message = iterate(z, n_iters, beta_every_)
        rho, final, shape, level = finish(z, shift)
        return Design(z, state["beta"], final, shape, converged, message, rho, level, shift, rnd)

    def again(design, rnd):
        state["round"], state["beta"] = rnd, design.beta
        opt.phase(Phase("round", state["beta"], rnd))
        return made(design.z, beta_every, refine_iters, rnd, design.shift)

    def at_level(design, level):
        shift = design.shift + level - design.level
        shape, level = density_to_shape(part, disc.grid, dm.surface(design.z), design.rho, dm.radius,
                                        support=dm.support, shift=shift)
        return replace(design, shape=shape, level=level, shift=shift)

    design = made(z, beta_every, maxiter)
    checks, chosen = [], None
    if check_voxel:         # a shape stage too has to start from a design that holds
        design = correct(part, design, backend, emit, again=again, targets=targets,
                         scales=state["scales"], history=history, rows=checks,
                         check_voxel=check_voxel, check_rounds=check_rounds, check_tol=check_tol,
                         validate=None if stage else validate, validate_rounds=validate_rounds, at_level=at_level)
        chosen = design.round

    result = GenerationResult(part, design.shape, design.rho, state["initial"], design.final, dm, history,
                              design.converged, design.message, time.time() - t0, design.final.backend,
                              design.level)
    result.checks, result.chosen_round, result.dropped = checks, chosen, list(dropped)
    result.check_tol = check_tol
    result.internal = hidden
    result.validation, result.validation_failure = design.validation, design.failure
    if not stage:                      # the stage measures its own shape
        result.print_check = check_print(part, design.shape, dm)
    if stage and checks and checks[chosen]["unsupported_loads"]:
        result = _density_design(part, result, design, checks, chosen, hidden, dm, validate,
                                 "a load reaches no support, so there was nothing for the shape stage to improve")
    elif stage:
        from .refine import _refine
        result = _refine(result, backend, emit, iters=stage["iters"], voxel=stage["voxel"],
                         spacing=stage["spacing"], check_voxel=check_voxel,
                         check_rounds=check_rounds, round_iters=20, check_tol=check_tol,
                         stress_regions=stress_regions, min_thickness=None,   # the part's own
                         reinit_every=None, move=0.05, tol=0.01, validate=validate,
                         validate_rounds=validate_rounds)
        grid = "shape"
        if check_voxel and better(checks[chosen], result.checks[result.chosen_round],
                                  lambda row: sign * row["check"][obj]):
            result = _density_design(part, result, design, checks, chosen, hidden, dm, validate)
            grid = "analysis"
    if validate:
        result.emit_validation(emit, validate)
    if emit.active:
        summary = {k: v for k, v in result.to_dict().items() if k not in ("part", "history")}
        emit.finish("converged" if result.converged else "stopped", result.message,
                    {"grid": grid, "result": summary}, fields_of(result.final))
    return result
