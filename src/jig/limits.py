"""What a limit means to the drivers: its normalized constraint, its violation
and its target.

``optimize``, ``generate`` and ``refine`` hold a constraint to a *target*: its
limit, until a check on a finer grid re-aims it (``retarget``).  Limits and
targets can have any sign, and can be zero (``BoltHole.clamp() >= 0``):

* the optimizers see ``normalized``, dimensionless and positive when violated
  (theory manual (10.0));
* reports, ``feasible`` and ``check_tol`` see ``over_limit``: a fraction of
  the limit, or for a zero limit, which has no fraction, the violation itself
  in the response's unit.
"""

from __future__ import annotations

import numpy as np

from .errors import ModelError

# A target this small next to the constraint's scale is no scale itself.
VANISHING = 1e-3
# A first value this small (mm, N, N*mm, ...) is round-off, not a scale.
_ROUND_OFF = 1e-6


#: Ways a part can fail that jig has no model of, whatever the constraints
#: say.  Every verdict on a loaded part names them.  Buckling has one, in the
#: checks: a verdict that rests on one leaves buckling out.
NOT_MODELLED = ("buckling", "creep", "fatigue", "vibration")


def not_modelled(ev, buckling: bool = False) -> list[str]:
    """``NOT_MODELLED`` if ``ev`` analysed a loaded part, less buckling where
    ``ev`` checked it in every load case, else nothing (a study of heat alone
    passes no judgement on strength).  ``buckling``: a check looked for it."""
    checked = buckling or (ev.buckling and not ev.buckling_unchecked)
    return [n for n in NOT_MODELLED if not (checked and n == "buckling")] if "displacement" in ev.states else []


def not_modelled_note(ev, buckling: bool = False) -> list[str]:
    """That as a report's line: at most one."""
    names = not_modelled(ev, buckling)
    if not names:
        return []
    if "buckling" not in names:
        return [f"  [NOT CHECKED] {', '.join(names)}: jig has no model of them"]
    return [f"  [NOT CHECKED] {', '.join(names)}: nothing here looked at them.  A slender member in "
            "compression can buckle well below its stress limit; check_voxel and jig.validate check that"]


def check_min_buckling_factor(owner) -> None:
    """Refuse a ``min_buckling_factor`` that is no limit."""
    if not owner.min_buckling_factor >= 1:
        raise ModelError(f"{owner.kind}: min_buckling_factor must be at least 1, not "
                         f"{owner.min_buckling_factor}: below 1 the part collapses under its load")


def unread_buckling_note(owner, how: str) -> list[str]:
    """Where no body-fitted check ran: that the factor ``owner`` (a Study or
    Part) asks for was not looked at, as a report's line.  ``how`` to get it."""
    k = owner.min_buckling_factor
    return [f"  [NOT CHECKED] buckling_factor >= {k:g}: {how}"] if k > 1 else []


def violation(value: float, limit: float, sense: str) -> float:
    """How far ``value`` is past ``limit``, as a fraction of it: positive
    when violated, negative when met with slack.  For a zero limit there is
    no fraction to take, and it is the distance past it in the response's
    unit (N for a clamp force)."""
    scale = abs(limit) or 1.0
    return (value - limit) / scale if sense == "<=" else (limit - value) / scale


def over_limit(c, value: float) -> float:
    """``violation`` of constraint ``c`` when its response reads ``value``."""
    return violation(value, c.limit, c.sense)


def over_target(c, value: float, target: float) -> float:
    """``over_limit`` for an internal ``target`` of ``c``, in the same
    measure: absolute if the limit is zero, else a fraction (of the limit,
    if re-aiming has left the target next to nothing)."""
    if c.limit == 0:
        scale = 1.0
    else:
        scale = abs(c.limit if _vanishes(target, abs(c.limit)) else target)
    return (value - target) / scale if c.sense == "<=" else (target - value) / scale


def over_note(c, over: float, tol: float) -> str:
    """A tolerated violation ``over`` (``over_limit``) in words."""
    if c.limit == 0:
        unit = f" {type(c.response).unit}".rstrip()
        return f"{over:.2g}{unit} over, within the {tol:g}{unit} tolerance"
    return f"{100 * over:.1f}% over, within the {100 * tol:g}% tolerance"


def reference(limit: float, first: float = 0.0) -> float:
    """The scale of a constraint, > 0: its limit's magnitude; for a zero
    limit, that of the response's ``first`` value in the run; 1 if that is
    zero too (to round-off)."""
    return abs(limit) or (abs(first) if abs(first) > _ROUND_OFF else 1.0)


def _vanishes(target: float, scale: float) -> bool:
    return abs(target) < VANISHING * scale


def _sign(sense: str, target: float) -> float:
    """What ``value / target - 1`` is multiplied by to be positive when
    violated: dividing by a negative target turns the inequality round."""
    return 1.0 if (sense == "<=") == (target > 0) else -1.0


def normalized(sense: str, value: float, target: float, scale: float) -> float:
    """The constraint the optimizers see: <= 0 when ``value`` meets
    ``target``.  It is ``value / target - 1``, signed; where the target
    vanishes, the distance past it over ``scale`` (``reference``).

    Keep the form ``value / target - 1``: ``(value - target) / target`` rounds
    differently, and optimizers amplify round-off into different designs."""
    if _vanishes(target, scale):
        return (1.0 if sense == "<=" else -1.0) * (value - target) / scale
    return _sign(sense, target) * (value / target - 1.0)


def normalized_gradient(sense: str, gradient, target: float, scale: float):
    """Derivative of ``normalized``, from the response's ``gradient``."""
    if _vanishes(target, scale):
        return (1.0 if sense == "<=" else -1.0) * gradient / scale
    return _sign(sense, target) * gradient / target


def _near_binding(sense: str, model: float, target: float, scale: float) -> bool:
    """Whether the model's value is close enough to its target (0.8 of an
    upper limit, 1.25 of a lower one, in magnitude) for the target to be what
    holds the design."""
    if _vanishes(target, scale):
        return (target - model if sense == "<=" else model - target) <= 0.2 * scale
    if sense == "<=":
        return model >= (0.8 if target > 0 else 1.25) * target
    return model <= (1.25 if target > 0 else 0.8) * target


def retarget(constraints, model: dict, checked: dict, targets: list, check_tol: float,
             scales: list | None = None, loosen: bool = True, inside: list | None = None) -> list:
    """Re-aim the optimization-grid ``targets`` (one per constraint, changed
    in place) from a check on a finer grid: the target becomes the model
    value that should put the check on the limit.

    Where limit, check and model have one sign, that takes the model/check
    ratio measured at the current design.  Where they do not, or one is zero,
    a ratio means nothing (it can even loosen a violated limit), and the
    model/check difference is used instead.

    Violated constraints move fully; near-binding ones with more than 10%
    slack on the check move by the square root of the ratio, or half the
    difference (damped: the ratio drifts as the design changes, so full
    loosening steps overshoot).  Returns the indices of the targets that
    moved.  ``model`` and ``checked``: label -> value on the optimization and
    check grids.  ``scales``: each constraint's ``reference``, which measures
    slack where the limit is zero.  ``loosen=False`` leaves the slack ones
    alone.  ``inside``: for each constraint, how far inside its limit a
    violated one is aimed, a fraction of it.  ``generate``, ``refine`` and
    ``optimize`` share this rule."""
    moved = []
    for i, c in enumerate(constraints):
        m, v = model[c.response.label], checked[c.response.label]
        scale = reference(c.limit) if scales is None else scales[i]
        over = over_limit(c, v)
        slack = 0.10 if c.limit else 0.10 * scale
        if over > check_tol:
            full = True
        elif loosen and over < -slack and _near_binding(c.sense, m, targets[i], scale):
            full = False
        else:
            continue
        aim = c.limit
        if full and inside is not None:
            aim -= (1.0 if c.sense == "<=" else -1.0) * inside[i] * abs(aim)
        if min(c.limit, v, m) > 0 or max(c.limit, v, m) < 0:
            ratio = aim / v
            targets[i] = m * (ratio if full else np.sqrt(ratio))
        else:
            targets[i] = m + (1.0 if full else 0.5) * (aim - v)
        moved.append(i)
    return moved
