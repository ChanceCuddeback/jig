"""Check a generated shape, and correct the model that made it (theory §12).

``generate`` and the shape stage optimize a coarse model.  What the real
shape does is read by two better ones, and each gap re-aims the coarse
model's targets (``limits.retarget``) for another round:

1. **The voxel check**, up to ``check_rounds`` times.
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

from .limits import over_limit, retarget, violation
from .responses import StressResponse

#: How far inside a violated stress limit the body-fitted check aims.
INSIDE = 0.10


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
    round: int = 0
    over: float = np.inf            # its worst violation on the check that judged it last ...
    passed: bool = False            # ... and whether that check passes it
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

    def run(self, design: Design, check_rounds: int, validate_rounds: int) -> Design:
        design = self._voxel_rounds(design, check_rounds)
        return design if self.validate is None else self._body_fitted_rounds(design, validate_rounds)

    def _voxel_rounds(self, design: Design, rounds: int) -> Design:
        seen = []
        for k in range(rounds + 1):
            row = self._check(design)
            seen.append(design)
            # A loosened target can undo what a tightened one mends: one or the other.
            moved = retarget(self.constraints, row["model"], row["check"], self.targets,
                             self.check_tol, self.scales, loosen=row["feasible"])
            if not moved or k == rounds:
                break
            self.announce(design.round + 1, moved, None)
            design = self.again(design, design.round + 1)
        good = [d for d in seen if self.rows[d.round]["feasible"]]
        if good:
            return min(good, key=lambda d: self.objective(self.rows[d.round]["check"]))
        return min(seen, key=lambda d: d.over)

    def _check(self, design: Design) -> dict:
        design.round = len(self.rows)
        self.check(design)
        row = self.rows[design.round]
        design.over = np.inf if row["unsupported_loads"] else self._worst(row["check"])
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

