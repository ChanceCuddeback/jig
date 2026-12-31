"""Gradient-based optimization driver.

Design variables are scaled to [0, 1] using each Param's bounds.  SciPy's
SLSQP handles the constrained problem; it suits the small (<~50) parameter
counts of parametric CAD.  For topology-scale problems (thousands of
variables) swap in MMA.

Stress constraints are run in ``rounds``: between rounds the P-norm scale of
each stress response (``MaxVonMises``, ``MaxFailureIndex``) is recalibrated so the smooth aggregate matches the
true peak at the current design.

With ``check_voxel`` the optimum is then re-analysed on that finer grid, and
any constraint it violates there is tightened on the optimization grid by what
the check read (``limits.retarget``), before another set of rounds from where
it stopped (``check_rounds`` times at most), as ``generate`` does with its
shape.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .errors import ModelError
from .backends import Analysis, AnalysisBackend, Evaluation
from .errorbars import (buckling_data, buckling_rows, check_twice, keeps_buckling, least_buckling, of_constraints,
                        shown, stands, verdict, worst_case)
from .events import Emitter, constraint_data, fields_of, listeners_from, response_catalog
from .limits import (normalized, normalized_gradient, not_modelled, not_modelled_note, over_limit,
                     reference, retarget, unread_buckling_note)
from .physics.base import study_physics
from .responses import BucklingIndex, Maximize
from .study import Study
from .threads import serial_blas


@dataclass
class OptResult:
    study: Study
    values: dict
    initial: Evaluation
    final: Evaluation
    history: list = field(default_factory=list)
    converged: bool = False
    message: str = ""
    seconds: float = 0.0
    backend: str = ""
    # With check_voxel: one entry per check on the finer grid, and which
    # check's design was returned.
    checks: list = field(default_factory=list)
    chosen_round: int | None = None
    check_tol: float = 0.02

    @property
    def design(self) -> dict:
        return {p.name: self.values[p.name] for p in self.study.design_params()}

    @property
    def checked(self) -> dict:
        """Responses of the returned design on the check grid; {} without a check."""
        return self.checks[self.chosen_round]["check"] if self.checks else {}

    @property
    def errors(self) -> dict:
        """How far each of ``checked``'s constrained values may be off
        (``errorbars``); {} without a check or its second grid."""
        return self.checks[self.chosen_round].get("error", {}) if self.checks else {}

    def feasible(self, tol: float | None = None) -> bool:
        """Every constraint met within ``tol`` (default ``check_tol``; a
        fraction of the limit, or in the response's unit if the limit is 0):
        on the check grid, error included, if there was a check, else on the optimization grid.
        The check also asks for one piece that keeps its ``min_buckling_factor``;
        without a check, a study with one above 1 is False: nobody looked."""
        tol = self.check_tol if tol is None else tol
        resp = worst_case(self.study.constraints, self.checked, self.errors) or self.final.responses
        row = self.checks[self.chosen_round] if self.checks else {}
        looked = self.study.min_buckling_factor <= 1 or bool((row.get("buckling") or {}).get("factors"))
        return looked and stands(row, tol) and all(
            over_limit(c, resp[c.response.label]) <= tol for c in self.study.constraints)

    def report(self) -> str:
        s = self.study
        rows = [f"Study '{s.name}' [{self.backend}]: {self.message} ({self.seconds:.0f} s, "
                f"{len(self.history)} evaluations)", "", "Design parameters:"]
        for p in s.design_params():
            rows.append(f"  {p.name:<22s} {self.initial.values[p.name]:8.2f} -> "
                        f"{self.values[p.name]:8.2f} {p.unit}   bounds {p.bounds}")
        rows += ["", "Responses (initial -> optimized):"]
        for k in self.final.responses:
            rows.append(f"  {k:<22s} {self.initial.responses[k]:10.4g} -> "
                        f"{self.final.responses[k]:10.4g}")
        resp = self.checked or self.final.responses
        where = (f"on the {self.checks[0]['voxel']:g} mm check grid (check {self.chosen_round})"
                 if self.checks else "on the optimization grid")
        rows += ["", f"Constraints, {where}:"]
        for c in s.constraints:
            v = resp[c.response.label]
            error = self.errors.get(c.response.label)
            tag, note = verdict(c, v, error, self.check_tol)
            rows.append(f"  [{tag}] {c.response.label} = {shown(v, error)} {c.sense} {c.limit:g}{note}")
        rows += [f"  OUTSIDE ITS RANGE: {w}" for w in (
            self.checks[self.chosen_round].get("warnings", []) if self.checks else self.final.warnings)]
        row = self.checks[self.chosen_round] if self.checks else {}
        if row.get("pieces", 1) > 1:
            rows.append(f"  [VIOLATED] one piece: the shape is in {row['pieces']} pieces, each held by its own support")
        rows += buckling_rows(row, self.check_tol) or unread_buckling_note(
            s, "it takes a check: check_voxel, or jig.validate(study, result.values)")
        rows += not_modelled_note(self.final, bool((row.get("buckling") or {}).get("factors")))
        for row in self.checks:
            rows.append(f"  check {row['round']} after {row['iterations']} evaluations"
                        f"{' (returned)' if row['round'] == self.chosen_round else ''}: "
                        + ", ".join(f"{c.response.label} target {row['targets'][i]:.4g} / "
                                    f"grid {row['model'][c.response.label]:.4g} / "
                                    f"check {row['check'][c.response.label]:.4g}"
                                    for i, c in enumerate(s.constraints)))
        return "\n".join(rows)

    def to_dict(self) -> dict:
        return {"study": self.study.to_dict(), "values": self.values, "design": self.design,
                "initial_responses": self.initial.responses,
                "final_responses": self.final.responses,
                "feasible": self.feasible(), "message": self.message,
                "history": self.history, "seconds": self.seconds, "backend": self.backend,
                "checks": self.checks, "chosen_round": self.chosen_round,
                "not_modelled": not_modelled(self.final), **warned(self.final)}


def warned(ev: Evaluation) -> dict:
    """``{"warnings": [...]}`` if the run left a model's range, else {}: the
    optional field of events and checks."""
    return {"warnings": list(ev.warnings)} if ev.warnings else {}


@serial_blas()
def verify(study: Study, values: dict, voxel: float,
           backend: "str | AnalysisBackend" = "auto", buckling: bool = False) -> Evaluation:
    """Re-analyse a design on a different (normally finer) grid, reporting the
    true peak stress.  The study itself is not modified.  Verifying on a
    different backend from the one that optimized is a cheap cross-check.
    ``buckling``: look for every load case's buckling factor too
    (``Evaluation.buckling``; theory §11.4).

    A check solves one right-hand side per load case, where PARDISO's
    single-precision factor (with conjugate gradients back to double
    accuracy) is faster than the double one, so its ladder starts there
    (``physics/sparse.py``; ``JIG_PARDISO_MODE`` overrides)."""
    from .expr import from_dict
    from .physics.sparse import pardiso_start
    check = from_dict(study.to_dict())
    check.domain.voxel = float(voxel)
    look = {}
    if buckling and "displacement" in {p for s in study_physics(check) for p in s.provides}:
        look = {c: BucklingIndex(case=c) for c in dict.fromkeys(ld.case for ld in check.loads)}
        check.monitor = [*check.monitor, *look.values()]
    with pardiso_start("single"):
        an = check.analysis(backend)
        ev = an.run(values, gradients=False)
    calibrate_stress(an, ev)
    for case, r in look.items():
        mu = ev.responses.pop(r.label)
        ev.gradients.pop(r.label, None)
        if np.isnan(mu):
            ev.buckling_unchecked[case] = an.buckling_unchecked.get(case, "the voxel grid has no model of it "
                                                                   "beside another elastic body")
        else:
            ev.buckling[case] = 1.0 / mu if mu > 0 else np.inf
    return ev


def calibrate_stress(an: "Analysis", ev: Evaluation) -> None:
    """Set each scale of ``an`` (stress, peak temperature) so the aggregate
    equals the true peak of ``ev``, and report that peak as the response
    value.  A stress peak of 0 (no material yet where the response reads)
    calibrates nothing: the scale stays, since a scale of 0 would switch the
    response off for the whole round."""
    for label in an.stress_scales:
        if ev.peaks[label] != an.aggregate_bases[label]:
            an.recalibrate(ev, label)
        ev.responses[label] = ev.peaks[label]


@serial_blas()
def optimize(study: Study, rounds: int = 3, maxiter: int = 40, ftol: float = 1e-4,
             verbose: bool = True, backend: "str | AnalysisBackend" = "auto",
             on_event=None, run_id: str | None = None, check_voxel: float | None = None,
             check_rounds: int = 2, check_tol: float = 0.02) -> OptResult:
    """Minimize the study's objective subject to its constraints.

    ``backend`` picks the analysis backend by name or instance.  The default,
    ``"auto"``, is ``numpy``, jig's own (``$JIG_BACKEND`` overrides it).

    ``on_event`` is a listener or a list of listeners (``jig.events``,
    ``docs/icd.md``): each is called with every event of the run, such as one
    ``evaluation`` per analysis with its responses and fields.  ``verbose``
    adds a ``ConsoleListener``.  ``run_id`` names the run in its events
    (default: a random id).  A listener that raises ``jig.CancelRun`` stops
    the run.

    ``check_voxel`` (mm) checks the optimum on that finer grid.  An optimizer
    drives the design onto its limits, so a peak stress read a few percent
    low on the optimization grid leaves the part a few percent over.  A
    constraint the check finds violated by more than ``check_tol`` (a fraction
    of its limit; for a limit of 0, an amount in the response's unit) is
    tightened on the optimization grid by what the check read, and ``rounds``
    more rounds start from the design; up to ``check_rounds`` times.  The
    constraints you wrote never change: the result reports the check's
    numbers (``OptResult.checks``, ``.checked``) and returns the best design
    that passed a check, else the last."""
    if rounds < 1 or maxiter < 1:
        raise ModelError(f"optimize needs rounds >= 1 and maxiter >= 1, got {rounds} and {maxiter}")
    if check_voxel is not None and not check_voxel > 0:
        raise ModelError(f"check_voxel must be a positive size in mm, not {check_voxel}")
    if check_rounds < 0:
        raise ModelError(f"check_rounds must be >= 0, got {check_rounds}")
    emit = Emitter(listeners_from(on_event, verbose), run_id)
    try:
        return _optimize(study, rounds, maxiter, ftol, backend, emit,
                         check_voxel, check_rounds, check_tol)
    except BaseException as e:
        emit.fail(e)
        raise


def _optimize(study, rounds, maxiter, ftol, backend, emit: Emitter,
              check_voxel=None, check_rounds=2, check_tol=0.02) -> OptResult:
    an = study.analysis(backend)   # first: it refuses bounded Params that only place regions
    params = study.design_params()
    if not params:
        raise ModelError("no design parameters: give some Params bounds=(lo, hi)")
    names = [p.name for p in params]
    lo = np.array([p.bounds[0] for p in params], float)
    hi = np.array([p.bounds[1] for p in params], float)
    span = hi - lo
    fixed_vals = study.initial_values()
    sign = -1.0 if isinstance(study.objective, Maximize) else 1.0
    obj_label = study.objective.response.label
    steering = [obj_label, *(c.response.label for c in study.constraints)]   # what SLSQP reads
    history: list[dict] = []
    cache: dict[bytes, Evaluation] = {}
    t0 = time.time()
    current_round = [0]

    emit.start("optimize", {
        "name": study.name, "backend": an.backend.name,
        "settings": {"rounds": rounds, "maxiter": maxiter, "ftol": ftol,
                     "check_voxel": check_voxel, "check_rounds": check_rounds,
                     "check_tol": check_tol},
        "definition": study.to_dict(),
        "objective": {"label": obj_label, "sense": "max" if sign < 0 else "min",
                      "unit": type(study.objective.response).unit},
        "constraints": constraint_data(study.constraints),
        "responses": response_catalog(study),
        "design": {"params": [{"name": p.name, "lo": p.bounds[0], "hi": p.bounds[1],
                               "unit": p.unit, "initial": fixed_vals[p.name]} for p in params]}})
    grid = emit.grid("analysis", an.discretization.grid, "analysis", study.domain.symmetry)

    def vals_of(x):
        v = dict(fixed_vals)
        v.update({n: float(lo[i] + x[i] * span[i]) for i, n in enumerate(names)})
        return v

    def ev(x) -> Evaluation:
        key = np.round(x, 12).tobytes()
        if key not in cache:
            e = an.run(vals_of(x))
            e.require_finite(steering)
            cache.clear()
            cache[key] = e
            history.append({"eval": len(history), "x": vals_of(x), **e.responses})
            emit.emit("evaluation", {"index": len(history) - 1, "round": current_round[0],
                                     "grid": grid, "values": vals_of(x),
                                     "responses": e.responses, **warned(e)},
                      fields_of(e) if emit.active else None)
        return cache[key]

    x = np.clip((np.array([fixed_vals[n] for n in names]) - lo) / span, 0, 1)
    initial = an.run(vals_of(x))
    initial.require_finite(steering)
    calibrate_stress(an, initial)
    f0 = abs(initial.responses[obj_label]) or 1.0

    def f(x):
        return sign * ev(x).responses[obj_label] / f0

    def df(x):
        return sign * ev(x).gradients[obj_label] * span / f0

    # What SLSQP holds each constraint to: its limit, until a check re-aims it.
    targets = [c.limit for c in study.constraints]
    scales = [reference(c.limit, initial.responses[c.response.label]) for c in study.constraints]
    cons = []
    for i, c in enumerate(study.constraints):   # SLSQP wants >= 0 where met
        def fun(x, i=i, c=c):
            return 0.0 - normalized(c.sense, ev(x).responses[c.response.label], targets[i], scales[i])

        def jac(x, i=i, c=c):
            return -normalized_gradient(c.sense, ev(x).gradients[c.response.label] * span,
                                        targets[i], scales[i])
        cons.append({"type": "ineq", "fun": fun, "jac": jac})

    def by_label():
        return {c.response.label: targets[i] for i, c in enumerate(study.constraints)}

    def run_rounds(x, first: int, moved=()):
        """``rounds`` SLSQP rounds from ``x``; the stress scales are
        recalibrated at the start of every round but the run's first."""
        res = None
        for k in range(first, first + rounds):
            current_round[0] = k
            data = {"round": k, "rounds": rounds}
            if check_voxel:
                data["targets"] = by_label()
                data["retargeted"] = [study.constraints[i].response.label for i in moved] \
                    if k == first else []
            emit.emit("round.started", data)
            if k > 0:
                cache.clear()
                calibrate_stress(an, an.run(vals_of(x)))
            res = minimize(f, x, jac=df, bounds=[(0.0, 1.0)] * len(x), constraints=cons,
                           method="SLSQP", options={"maxiter": maxiter, "ftol": ftol})
            x = np.clip(res.x, 0, 1)
        final = an.run(vals_of(x))
        final.require_finite(steering)
        calibrate_stress(an, final)  # report the true peak, not the aggregate
        return x, res, final

    x, res, final = run_rounds(x, 0)
    checks, best = [], None
    if check_voxel:
        for rnd in range(check_rounds + 1):
            on_check, errors, coarse = check_twice(study, vals_of(x), check_voxel, backend)
            if coarse and not checks:
                emit.emit("note", {"level": "warning", "text": coarse})
            model = {c.response.label: final.responses[c.response.label] for c in study.constraints}
            checked = dict(on_check.responses)
            error = of_constraints(study.constraints, errors)
            worst = worst_case(study.constraints, checked, error)
            pieces = on_check.discretization.pieces()
            feasible = all(over_limit(c, worst[c.response.label]) <= check_tol for c in study.constraints) \
                and keeps_buckling(least_buckling(on_check), study.min_buckling_factor, check_tol) \
                and (pieces is None or (pieces.held <= 1 and not pieces.lost))
            extra = buckling_data(on_check, study.min_buckling_factor) | (
                {} if pieces is None else {"pieces": pieces.held, "loose_volume": float(sum(pieces.loose))})
            checks.append({"round": rnd, "iterations": len(history), "voxel": check_voxel,
                           "targets": list(targets), "values": vals_of(x), "model": model,
                           "check": checked, "error": error, "feasible": feasible, **extra, **warned(on_check)})
            if emit.active:
                cgrid = emit.grid(f"check@{check_voxel:g}", on_check.discretization.grid, "check",
                                  study.domain.symmetry)
                emit.emit("check", {"round": rnd, "iterations": len(history), "voxel": check_voxel,
                                    "grid": cgrid, "values": vals_of(x), "targets": by_label(),
                                    "model": model, "shape": checked, "error": error, "feasible": feasible,
                                    **extra, **warned(on_check)},
                          fields_of(on_check))
            score = sign * checked[obj_label]
            if feasible and (best is None or score < best[0]):
                best = (score, rnd, x, res, final)
            moved = retarget(study.constraints, model, worst, targets, check_tol, scales)
            if not moved or rnd == check_rounds:
                break
            x, res, final = run_rounds(x, current_round[0] + 1, moved)
    chosen = len(checks) - 1 if checks else None
    message = str(res.message)
    if best is not None and best[1] != chosen:   # an earlier check's design was better
        _, chosen, x, res, final = best
        message = f"{res.message}; returning the design from check {chosen}"
    result = OptResult(study, vals_of(x), initial, final, history,
                       converged=bool(res.success), message=message,
                       seconds=time.time() - t0, backend=final.backend,
                       checks=checks, chosen_round=chosen, check_tol=check_tol)
    if emit.active:
        summary = {k: v for k, v in result.to_dict().items() if k not in ("study", "history")}
        emit.finish("converged" if result.converged else "stopped", result.message,
                    {"grid": grid, "result": summary}, fields_of(final))
    return result
