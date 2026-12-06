"""Gradient-based optimization driver.

Design variables are scaled to [0, 1] using each Param's bounds.  SciPy's
SLSQP handles the constrained problem; it suits the small (<~50) parameter
counts of parametric CAD.  For topology-scale problems (thousands of
variables) swap in MMA.

Stress constraints are run in ``rounds``: between rounds the P-norm scale of
each stress response (``MaxVonMises``, ``MaxFailureIndex``) is recalibrated so the smooth aggregate matches the
true peak at the current design.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .errors import ModelError
from .backends import Analysis, AnalysisBackend, Evaluation
from .events import Emitter, constraint_data, fields_of, listeners_from, response_catalog
from .responses import Maximize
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

    @property
    def design(self) -> dict:
        return {p.name: self.values[p.name] for p in self.study.design_params()}

    def feasible(self, tol: float = 0.02) -> bool:
        return all(_violation(c, self.final.responses) <= tol for c in self.study.constraints)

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
        rows += ["", "Constraints:"]
        for c in s.constraints:
            v = self.final.responses[c.response.label]
            ok = "OK " if _violation(c, self.final.responses) <= 0.02 else "VIOLATED"
            rows.append(f"  [{ok}] {c.response.label} = {v:.4g} {c.sense} {c.limit:g}")
        return "\n".join(rows)

    def to_dict(self) -> dict:
        return {"study": self.study.to_dict(), "values": self.values, "design": self.design,
                "initial_responses": self.initial.responses,
                "final_responses": self.final.responses,
                "feasible": self.feasible(), "message": self.message,
                "history": self.history, "seconds": self.seconds, "backend": self.backend}


def _violation(c, responses) -> float:
    v = responses[c.response.label]
    return (v - c.limit) / abs(c.limit) if c.sense == "<=" else (c.limit - v) / abs(c.limit)


@serial_blas()
def verify(study: Study, values: dict, voxel: float,
           backend: "str | AnalysisBackend" = "auto") -> Evaluation:
    """Re-analyse a design on a different (normally finer) grid, reporting the
    true peak stress.  The study itself is not modified.  Verifying on a
    different backend from the one that optimized is a cheap cross-check."""
    from .expr import from_dict
    check = from_dict(study.to_dict())
    check.domain.voxel = float(voxel)
    an = check.analysis(backend)
    ev = an.run(values, gradients=False)
    calibrate_stress(an, ev)
    return ev


def calibrate_stress(an: "Analysis", ev: Evaluation) -> None:
    """Set each stress scale of ``an`` so the aggregate equals the true peak
    of ``ev``, and report that peak as the response value."""
    for label, scale in an.stress_scales.items():
        raw = ev.responses[label] / scale
        an.stress_scales[label] = ev.peaks[label] / raw
        ev.responses[label] = ev.peaks[label]


@serial_blas()
def optimize(study: Study, rounds: int = 3, maxiter: int = 40, ftol: float = 1e-4,
             verbose: bool = True, backend: "str | AnalysisBackend" = "auto",
             on_event=None, run_id: str | None = None) -> OptResult:
    """Minimize the study's objective subject to its constraints.

    ``backend`` picks the analysis backend by name (``"numpy"``, ``"jax"``,
    ``"jax-cg"``) or instance (``JaxBackend(solver="cg")``).  The default,
    ``"auto"``, is ``jax-cg`` when JAX is installed and ``numpy`` otherwise
    (``$JIG_BACKEND`` overrides it).  Results do not depend on it beyond
    solver tolerance.

    ``on_event`` is a listener or a list of listeners (``jig.events``,
    ``docs/icd.md``): each is called with every event of the run, such as one
    ``evaluation`` per analysis with its responses and fields.  ``verbose``
    adds a ``ConsoleListener``.  ``run_id`` names the run in its events
    (default: a random id).  A listener that raises ``jig.CancelRun`` stops
    the run."""
    if rounds < 1 or maxiter < 1:
        raise ModelError(f"optimize needs rounds >= 1 and maxiter >= 1, got {rounds} and {maxiter}")
    emit = Emitter(listeners_from(on_event, verbose), run_id)
    try:
        return _optimize(study, rounds, maxiter, ftol, backend, emit)
    except BaseException as e:
        emit.fail(e)
        raise


def _optimize(study, rounds, maxiter, ftol, backend, emit: Emitter) -> OptResult:
    params = study.design_params()
    if not params:
        raise ModelError("no design parameters: give some Params bounds=(lo, hi)")
    names = [p.name for p in params]
    lo = np.array([p.bounds[0] for p in params], float)
    hi = np.array([p.bounds[1] for p in params], float)
    span = hi - lo
    fixed_vals = study.initial_values()
    an = study.analysis(backend)
    sign = -1.0 if isinstance(study.objective, Maximize) else 1.0
    obj_label = study.objective.response.label
    history: list[dict] = []
    cache: dict[bytes, Evaluation] = {}
    t0 = time.time()
    current_round = [0]

    emit.start("optimize", {
        "name": study.name, "backend": an.backend.name,
        "settings": {"rounds": rounds, "maxiter": maxiter, "ftol": ftol},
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
            cache.clear()
            cache[key] = e
            history.append({"eval": len(history), "x": vals_of(x), **e.responses})
            emit.emit("evaluation", {"index": len(history) - 1, "round": current_round[0],
                                     "grid": grid, "values": vals_of(x),
                                     "responses": e.responses},
                      fields_of(e) if emit.active else None)
        return cache[key]

    x = np.clip((np.array([fixed_vals[n] for n in names]) - lo) / span, 0, 1)
    initial = an.run(vals_of(x))
    calibrate_stress(an, initial)
    f0 = abs(initial.responses[obj_label]) or 1.0

    def f(x):
        return sign * ev(x).responses[obj_label] / f0

    def df(x):
        return sign * ev(x).gradients[obj_label] * span / f0

    cons = []
    for c in study.constraints:
        lab, lim = c.response.label, c.limit
        if c.sense == "<=":
            cons.append({"type": "ineq", "fun": lambda x, l=lab, m=lim: 1.0 - ev(x).responses[l] / m,
                         "jac": lambda x, l=lab, m=lim: -ev(x).gradients[l] * span / m})
        else:
            cons.append({"type": "ineq", "fun": lambda x, l=lab, m=lim: ev(x).responses[l] / m - 1.0,
                         "jac": lambda x, l=lab, m=lim: ev(x).gradients[l] * span / m})

    res = None
    for k in range(rounds):
        current_round[0] = k
        emit.emit("round.started", {"round": k, "rounds": rounds})
        if k > 0:
            cache.clear()
            calibrate_stress(an, an.run(vals_of(x)))
        res = minimize(f, x, jac=df, bounds=[(0.0, 1.0)] * len(x), constraints=cons,
                       method="SLSQP", options={"maxiter": maxiter, "ftol": ftol})
        x = np.clip(res.x, 0, 1)

    final = an.run(vals_of(x))
    calibrate_stress(an, final)  # report the true peak, not the aggregate
    result = OptResult(study, vals_of(x), initial, final, history,
                       converged=bool(res.success), message=str(res.message),
                       seconds=time.time() - t0, backend=final.backend)
    if emit.active:
        summary = {k: v for k, v in result.to_dict().items() if k not in ("study", "history")}
        emit.finish("converged" if result.converged else "stopped", result.message,
                    {"grid": grid, "result": summary}, fields_of(final))
    return result
