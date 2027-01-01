"""How far a voxel check may be off, and what a limit makes of that (theory
manual §12.2).

A check on one grid gives a number and no hint of its error.  ``check_twice``
runs a second one with voxels twice as large, which costs about a tenth more,
and takes a third of the difference for the error of the finer, as for an error
that falls as h^2.

For the peak stress of a generated shape that is not enough.  Two grids can
agree by luck, since where the grid's planes cut a notch moves the peak as much
as the voxel size does: on generated brackets the whole difference was once a
fourteenth of the error.  So there the error is never taken for less than
``STRESS_FLOOR (h / t)^2`` of the value, ``t`` being the thickness of the part's
members, which covers 11 of the 12 readings of four brackets against finer
grids and tetrahedra, and the last within 0.4% of its value.  It is an estimate
from those, not a guarantee.  A parametric part has no known ``t``, and no floor.

A buckling factor f always read high on the voxel grid, by an error that falls
about as h: there it is taken to fall by the same ratio once more, to
``f f / f(2h)``.  12 generated parts' factors less that error were all below the
tetrahedra's (§11.4)."""

from __future__ import annotations

import numpy as np

from .errors import JigError
from .limits import over_limit, over_note, violation
from .physics.buckling import FACTOR_MAX

STRESS_FLOOR, STRESS_FLOOR_MOST = 6.0, 0.25


def check_twice(study, values: dict, voxel: float, backend="auto", member: float | None = None,
                buckling: bool = True):
    """``(evaluation, errors, note)``: ``verify`` at ``voxel``, the error of each
    response (label -> its unit; one that cannot be told is left out), and why
    there is no second grid, or None.
    ``member``: the least thickness of the part's members, mm, if known."""
    from .optimize import verify
    note, coarse = None, None
    try:
        rough = verify(study, values, 2.0 * voxel, backend, buckling=buckling)
        coarse, factors = dict(rough.responses), rough.buckling
        del rough
    except JigError as e:                 # too coarse to hold a region or the part
        note = f"no second grid at {2 * voxel:g} mm to judge the check's error by: {e}"
    ev = verify(study, values, voxel, backend, buckling=buckling)
    if coarse:
        ev.buckling_error = {c: f - f * min(f, factors[c]) / max(f, factors[c]) for c, f in ev.buckling.items()
                             if np.isfinite(f) and np.isfinite(factors.get(c, np.inf))}
    peak = {r.label for r in study.responses() if getattr(r, "aggregate", False)}
    errors = {}
    for lab, v in ev.responses.items():
        third = abs(v - coarse[lab]) / 3.0 if coarse else 0.0
        if lab in peak and member:
            errors[lab] = float(max(third, stress_floor(voxel, member) * abs(v)))
        elif coarse:
            errors[lab] = float(third)
    return ev, errors, note


def stress_floor(voxel: float, member: float) -> float:
    """The least relative error a peak stress is taken to have."""
    return min(STRESS_FLOOR * (voxel / member) ** 2, STRESS_FLOOR_MOST)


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


def first_targets(constraints, row: dict | None) -> list:
    """What a stage should aim at from its first step: each limit, tightened
    by the relative error that the check before it (``row``) read.  Its own
    check will add about as much; aimed at the bare limit, its longest round
    would end in a design that cannot pass.  No tighter than by a third, and
    the limit itself where value and limit differ in sign."""
    out = []
    for c in constraints:
        v = (row or {}).get("check", {}).get(c.response.label, 0.0)
        e = ((row or {}).get("error") or {}).get(c.response.label, 0.0)
        aim = c.limit
        if v * aim > 0 and np.isfinite(e):
            out_by = (1.0 if c.sense == "<=" else -1.0) * e / v
            aim /= float(np.clip(1.0 + out_by, 2 / 3, 1.5))
        out.append(aim)
    return out


def least_buckling(ev) -> dict:
    """Load case -> its buckling factor less its error."""
    return {c: f - ev.buckling_error.get(c, 0.0) for c, f in ev.buckling.items()}


def keeps_buckling(low: dict, least: float, tol: float) -> bool:
    """Whether no case buckles below ``least``, within ``tol`` of it, and in
    any case not under its load."""
    return all(f >= 1 and violation(f, least, ">=") <= tol for f in low.values())


def stands(row: dict, tol: float) -> bool:
    """Whether a check's ``row`` found one piece whose loads are held, and
    that no load case buckles it too soon.  What nobody looked at passes."""
    b = row.get("buckling") or {}
    low = {c: f - b["error"].get(c, 0.0) for c, f in b.get("factors", {}).items() if f is not None}
    return not row.get("unsupported_loads") and row.get("pieces", 1) <= 1 and not row.get("apart") and not row.get("necks") \
        and keeps_buckling(low, b.get("min", 1.0), tol)


def buckling_rows(row: dict, tol: float) -> list[str]:
    """The factors of a voxel check's ``row`` as a report's lines."""
    b = row.get("buckling") or {}
    least, rows = b.get("min", 1.0), []
    for case, f in b.get("factors", {}).items():
        name = f"buckling_factor{f'[{case}]' if case else ''}"
        if f is None:
            rows.append(f"  [OK ] {name}: none below {FACTOR_MAX:g} >= {least:g}")
            continue
        e = b.get("error", {}).get(case)
        tag = "OK " if keeps_buckling({case: f - (e or 0.0)}, least, tol) else \
            "UNSURE" if keeps_buckling({case: f}, least, tol) else "VIOLATED"
        rows.append(f"  [{tag}] {name} = {shown(f, e)} >= {least:g}"
                    + ("  (buckles below its load)" if f < 1 else ""))
    return rows + [f"  [NOT CHECKED] buckling_factor{f'[{case}]' if case else ''}: {why}"
                   for case, why in b.get("not_checked", {}).items()]


def buckling_data(ev, least: float) -> dict:
    """What a check row and its event say of buckling; {} if nobody looked."""
    if not ev.buckling and not ev.buckling_unchecked:
        return {}
    return {"buckling": {"min": least,
                         "factors": {c: f if np.isfinite(f) else None for c, f in ev.buckling.items()},
                         "error": dict(ev.buckling_error),
                         **({"not_checked": dict(ev.buckling_unchecked)} if ev.buckling_unchecked else {})}}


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
