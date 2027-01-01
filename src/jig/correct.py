"""Check a generated shape, and correct the model that made it (theory §12).

``generate`` and the shape stage optimize a coarse model.  What the real
shape does is read by two better ones, and each gap re-aims the coarse
model's targets (``limits.retarget``) for another round:

1. **The voxel check**, up to ``check_rounds`` times, on its value and error
   together (``errorbars``).  A round that comes out worse than the best so
   far is undone: the next starts from the best again and goes half as far.
   A least-mass design is last moved to its limits by its surface level alone
   (``Loop.land``), which needs no optimizing.
2. **The body-fitted check** (``jig.validate``), up to ``validate_rounds``
   times, on the design that the voxel check leaves.  It is the final
   verdict, so it stops at the first design that passes it.

fTetWild's mesh differs from run to run, and the stress peak with it: over
14 meshings of one generated PLA bracket its standard deviation was 5%.  So
a stress limit that this check finds violated is aimed ``INSIDE`` below the
limit; aimed at the limit itself, a design would pass or fail by the luck of
the mesh.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .errorbars import keeps_buckling, worst_case
from .limits import over_limit, retarget, violation
from .responses import StressResponse

#: How far inside a violated stress limit the body-fitted check aims.
INSIDE = 0.10
#: A step this small, as a fraction of what a check asks for, is not worth a
#: round; nor is another after one that gained less than this of the objective.
LEAST_STEP, LEAST_GAIN = 0.25, 0.005
#: ``Loop.land``: the first change of the surface level, the largest, and how
#: many designs it may check.
LEVEL_STEP, LEVEL_REACH, LEVEL_TRIES = 0.01, 0.08, 4


@dataclass
class Design:
    """One round's design: what its loop needs to return it or go on from it."""
    z: np.ndarray
    beta: float                     # the projection's; 1 in the shape stage
    final: Any                      # its Evaluation on the optimized model
    shape: Any
    converged: bool
    message: str
    rho: np.ndarray | None = None
    level: float | None = None
    shift: float = 0.0              # how far ``Loop.land`` moved the level; later rounds keep it
    round: int = 0
    over: float = np.inf            # its worst violation on the check that judged it last ...
    passed: bool = False            # ... and whether that check passes it
    pieces: float = 1               # it falls into: inf if one of them drops a load
    validation: Any = None
    failure: str | None = None      # why the body-fitted check refused it


@dataclass
class Loop:
    """What the two stages do differently.

    ``again(design, round)`` optimizes on from ``design`` with the targets as
    they now are; ``check(design)`` reads a design on the voxel check grid,
    adds the round's row to ``rows`` and sends its event; ``validate(design)``
    runs the body-fitted check, ``(Validation or None, why not)``."""
    constraints: list
    objective: Callable[[dict], float]              # responses -> what is minimized
    targets: list
    scales: list
    check_tol: float
    again: Callable[[Design, int], Design]
    check: Callable[[Design], None]
    validate: Callable[[Design], tuple] | None
    announce: Callable[[int, list, "dict | None"], None]
    rows: list
    #: ``at_level(design, level)``: the same densities cut at another level,
    #: or None where that is no way to trade mass for strength.
    at_level: Callable[[Design, float], Design] | None = None
    #: Whether a design that meets its limits is thinned down to them.
    trim: bool = True
    #: How far inside a violated limit a voxel round aims, a fraction of it:
    #: an optimizer whose model is the check's own ends on its target, or a hair over.
    margin: float = 0.0

    def run(self, design: Design, check_rounds: int, validate_rounds: int) -> Design:
        design = self._voxel_rounds(design, check_rounds)
        return design if self.validate is None else self._body_fitted_rounds(design, validate_rounds)

    def _voxel_rounds(self, design: Design, rounds: int) -> Design:
        self._check(design)
        best, step = design, 1.0
        for _ in range(rounds):
            row = self.rows[best.round]
            self.targets[:] = row["targets"]        # those the best design was made with
            # A loosened target can undo what a tightened one mends: one or the other.
            moved = retarget(self.constraints, row["model"], self._judged(row), self.targets,
                             self.check_tol, self.scales, loosen=self._meets(best),
                             inside=[self.margin] * len(self.constraints))
            if not moved:
                break
            self.targets[:] = [a + step * (b - a) for a, b in zip(row["targets"], self.targets)]
            at = len(self.rows)
            self.announce(at, moved, None)
            design = self.again(best, at)
            self._check(design)
            gain = self._gain(best, design)
            if gain > 0:
                best, step = design, 1.0
                if self._meets(design) and gain < LEAST_GAIN:
                    break
            else:
                step *= 0.5
                if step < LEAST_STEP:
                    break
        return best if self.at_level is None or not rounds else self.land(best)

    def _gain(self, old: Design, new: Design) -> float:
        """How much better ``new`` is on the voxel check: positive if it is.
        The one in fewer pieces is better; then one that meets its limits beats
        one that does not; of two that do, the better objective, relative; of
        two that do not, the smaller violation."""
        if new.pieces != old.pieces:
            return 1.0 if new.pieces < old.pieces else -1.0
        if self._meets(new) != self._meets(old):
            return 1.0 if self._meets(new) else -1.0
        if self._meets(new):
            a, b = (self.objective(self.rows[d.round]["check"]) for d in (old, new))
            return (a - b) / (abs(a) or 1.0)
        return old.over - new.over

    def _meets(self, design: Design) -> bool:
        """The limits, whatever else is wrong: an interface that nothing
        reaches fails every round, and is no reason not to improve the rest."""
        return design.passed or design.over <= self.check_tol

    def land(self, best: Design) -> Design:
        """Move the surface of the best design until it just meets its limits
        (themselves, not ``check_tol`` beyond them): a higher level leaves less
        material.  Each trial costs a check and no optimizing, and the best
        design so far is always kept."""
        if self._meets(best) and (best.over > 0 or not self.trim):      # on its limits already
            return best
        start, up = best.level, self._meets(best)
        passes, fails, step = (start, None, LEVEL_STEP) if up else (None, start, -LEVEL_STEP)
        for _ in range(LEVEL_TRIES):
            if passes is not None and fails is not None:
                if abs(fails - passes) <= 0.2 * LEVEL_STEP:
                    break
                level = 0.5 * (passes + fails)
            else:
                level = (passes if up else fails) + step
                step *= 2.0
                if abs(level - start) > LEVEL_REACH:
                    break
            self.targets[:] = self.rows[best.round]["targets"]
            design = self.at_level(best, level)
            self.announce(len(self.rows), [], None)
            self._check(design)
            within = design.over <= 0 and design.pieces <= best.pieces
            if within:
                passes = level
            else:
                fails = level
            if self._gain(best, design) > 0 and (within or not self._meets(best)):
                best = design
        return best

    def _judged(self, row: dict) -> dict:
        return worst_case(self.constraints, row["check"], row.get("error"))

    def _check(self, design: Design) -> dict:
        design.round = len(self.rows)
        self.check(design)
        row = self.rows[design.round]
        design.pieces = np.inf if row["unsupported_loads"] else row.get("pieces", 1)
        design.over = self._worst(self._judged(row))
        b = row.get("buckling", {})
        low = {c: f - b["error"].get(c, 0.0) for c, f in b.get("factors", {}).items() if f is not None}
        if low and not keeps_buckling(low, b["min"], self.check_tol):
            design.over = max(design.over, violation(min(low.values()), b["min"], ">="))
        design.passed = row["feasible"]
        return row

    def _body_fitted_rounds(self, design: Design, rounds: int) -> Design:
        best = None
        for k in range(rounds + 1):
            values = self._validate(design)
            if best is None or (design.passed, -design.over) > (best.passed, -best.over):
                best = design                       # the others' meshes are let go
            if values is None or design.passed or k == rounds:
                break
            row = self.rows[design.round]
            self.targets[:] = row["targets"]        # those this design was made with
            moved = retarget(self.constraints, row["model"], values, self.targets, self.check_tol,
                             self.scales, loosen=False,
                             inside=[INSIDE if isinstance(c.response, StressResponse) else 0.0
                                     for c in self.constraints])
            if not moved:                           # buckling, or two pieces: no target answers for it
                break
            at = len(self.rows)
            self.announce(at, moved, {c.response.label: values[c.response.label] for c in self.constraints})
            design = self.again(design, at)
            self._check(design)
        return best

    def _validate(self, design: Design) -> dict | None:
        """The design's values on the body-fitted check, and the voxel
        check's where that has none; None if it was refused."""
        design.validation, design.failure = v, _ = self.validate(design)
        row = self.rows[design.round]
        if v is None:
            design.over, design.passed, row["body_fitted"] = np.inf, False, None
            return None
        values = dict(v.responses) | {k: row["check"][k] for k in v.not_checked}
        lowest = min(v.buckling.values(), default=np.inf)
        design.over = np.inf if v.buckling_unchecked or not v.one_piece else max(
            self._worst(values), violation(lowest, v.min_buckling_factor, ">="))
        design.passed = v.one_piece and v.buckling_met(self.check_tol) and all(
            over_limit(c, values[c.response.label]) <= self.check_tol for c in self.constraints)
        row["body_fitted"] = dict(v.responses)
        return values

    def _worst(self, values: dict) -> float:
        return max((over_limit(c, values[c.response.label]) / (1.0 if c.limit else s)
                    for c, s in zip(self.constraints, self.scales)), default=-np.inf)


def shape_values(design: Design, constraints) -> dict:
    """The optimized model's value of each constraint."""
    ev = design.final
    return {c.response.label: ev.peaks.get(c.response.label, ev.responses[c.response.label])
            for c in constraints}

