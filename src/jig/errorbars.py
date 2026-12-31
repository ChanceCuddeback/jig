"""How far a voxel check may be off, and what a limit makes of that (theory
manual §12.2).

A check on one grid gives a number and no hint of its error.  ``check_twice``
runs a second one with voxels twice as large, which costs about a tenth more,
and takes the difference for the error of the finer: all of it for a peak
stress, whose error falls about as h, a third for the rest, whose error falls
as h^2.

For a stress that is not enough.  Two grids can agree by luck, since where the
grid's planes cut a notch moves the peak as much as the voxel size does: on
generated brackets the difference was once a tenth of the error.  So a stress's
error is never taken for less than ``STRESS_FLOOR (h / t)^2`` of its value,
``t`` being the thickness of the part's members, which bounds what was measured
on four brackets against finer grids and tetrahedra (§13.1).  It is an estimate from
those, not a guarantee."""

from __future__ import annotations

from .errors import JigError
from .limits import over_limit, over_note

STRESS_FLOOR, STRESS_FLOOR_MOST = 6.0, 0.25


def check_twice(study, values: dict, voxel: float, backend="auto", member: float | None = None):
    """``(evaluation, errors, note)``: ``verify`` at ``voxel``, the error of each
    response (label -> its unit; one that cannot be told is left out), and why
    there is no second grid, or None.
    ``member``: the least thickness of the part's members, mm, if known."""
    from .optimize import verify
    note, coarse = None, None
    try:
        coarse = dict(verify(study, values, 2.0 * voxel, backend).responses)
    except JigError as e:                 # too coarse to hold a region or the part
        note = f"no second grid at {2 * voxel:g} mm to judge the check's error by: {e}"
    ev = verify(study, values, voxel, backend)
    peak = {r.label for r in study.responses() if getattr(r, "aggregate", False)}
    errors = {}
    for lab, v in ev.responses.items():
        apart = abs(v - coarse[lab]) if coarse else None
        if lab in peak and (coarse or member):
            errors[lab] = float(max(apart or 0.0, stress_floor(voxel, member) * abs(v)))
        elif coarse:
            errors[lab] = float(apart / 3.0)
    return ev, errors, note


def stress_floor(voxel: float, member: float | None) -> float:
    """The least relative error a peak stress is taken to have."""
    return min(STRESS_FLOOR * (voxel / member) ** 2, STRESS_FLOOR_MOST) if member else 0.0


def worst_case(constraints, values: dict, errors: dict | None) -> dict:
    """``values`` with each constrained one moved by its error towards its
    limit.  A response with a limit on both sides is moved to the worse."""
    out = dict(values)
    if errors:
        worst = {}
        for c in constraints:
            lab = c.response.label
            v = values[lab] + (1.0 if c.sense == "<=" else -1.0) * errors.get(lab, 0.0)
            if lab not in worst or over_limit(c, v) > worst[lab]:
                worst[lab], out[lab] = over_limit(c, v), v
    return out


def of_constraints(constraints, errors: dict | None) -> dict:
    """The errors of the constrained responses, by label."""
    return {c.response.label: errors[c.response.label] for c in constraints
            if errors and c.response.label in errors}


def verdict(c, value: float, error: float | None, tol: float) -> tuple[str, str]:
    """``(tag, note)`` of a constraint in a report: ``OK``, ``OK*`` (over its
    limit, within ``tol``), ``UNSURE`` (met, but not if the value is off by
    its error) or ``VIOLATED``."""
    over = over_limit(c, value)
    if over > tol:
        return "VIOLATED", ""
    lab = c.response.label
    if error and over_limit(c, worst_case([c], {lab: value}, {lab: error})[lab]) > tol:
        return "UNSURE", "  (its error reaches past the limit: a finer check_voxel would tell)"
    return ("OK ", "") if over <= 0 else ("OK*", f"  ({over_note(c, over, tol)})")


def shown(value: float, error: float | None) -> str:
    return f"{value:.4g}" + (f" +- {error:.2g}" if error is not None else "")
