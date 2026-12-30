"""Optimizers for ``jig.generate``: the protocol they follow, a registry, and MMA.

``generate`` owns the problem.  It maps design variables to densities, runs
the analyses, scales the responses, steps the projection sharpness beta and
runs the shape checks.  An optimizer owns one thing: given the current design
and the responses and gradients there, propose the next design.  The problem
it sees each step, in the variables ``z`` (one per free voxel), is

    minimize    f0(z)
    subject to  g_i(z) <= 0,     i = 1..m
                lo <= z <= hi

with ``f0`` normalized to about 1 at the start and every ``g_i`` written as
``value / target - 1`` (sign flipped for ``>=``, and again for a negative
target; ``limits.normalized`` also covers zero targets), so 0 is the limit.
See ``docs/theory.md`` §10.

Hooks, in the order ``generate`` calls them:

``supports(problem)``  before the run: ``None``, or why this optimizer cannot
                       solve the problem (optimality criteria handle one
                       volume-type constraint only, say).  ``generate`` raises
                       with the reason instead of running.
``setup(problem)``     once per run, with the sizes, bounds and what each
                       constraint is.  Resolve problem-dependent defaults here.
``step(z, f0, df0, g, dg, probe)``
                       one design update.  ``probe(z) -> (f0, g)`` analyses a
                       trial design without gradients and with the problem
                       frozen (same beta, targets and stress scaling).  An
                       optimizer that needs more than one analysis per step,
                       such as GCMMA's inner loops or a line search, calls it;
                       ``generate`` counts every call.  MMA never does.
``phase(change)``      the problem changed under the optimizer: beta stepped
                       (continuation) or a shape check re-aimed the targets
                       (a new round).  The default forgets history (``reset``).
``info()``             JSON-safe state after a step (MMA: its move limit),
                       sent with every ``evaluation`` event.
``options()``          the settings, recorded with the run (``run.started``).

An optimizer that cannot be stepped, one that insists on driving its own
loop (IPOPT through cyipopt, SciPy's minimize), fits by running one phase per
call with ``probe`` as its function and cached gradients; that adapter is
future work, and the protocol leaves room for it rather than providing it.

Instances are declarations: ``generate`` copies the one you pass before
calling ``setup``, so a run never changes your object and one instance can
configure several runs.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar

import numpy as np

from .errors import ModelError
from .mma import GCMMA, MMA


@dataclass(frozen=True)
class ConstraintInfo:
    """One row of ``g``: what it constrains and where it came from."""

    label: str            # response label (regional stress: "s[3]")
    kind: str             # response class: "Volume", "Mass", "MaxVonMises", "MaxFailureIndex", ...
    sense: str            # "<=" or ">=" as written; g is already signed for "<="
    source: int           # index of the user's constraint it belongs to


@dataclass(frozen=True)
class Problem:
    """What an optimizer may know about the problem before the first step."""

    n: int                                  # design variables
    lo: float                               # bounds on every z
    hi: float
    objective: str                          # response label
    objective_kind: str                     # response class: "Mass", "Compliance", ...
    maximize: bool                          # f0 is already negated when True
    constraints: tuple[ConstraintInfo, ...] = ()

    @property
    def m(self) -> int:
        return len(self.constraints)

    @property
    def has_stress_limit(self) -> bool:
        """True if any constraint is a stress response (``MaxVonMises``,
        ``MaxFailureIndex`` or any other ``StressResponse``)."""
        return any(_is_stress(c.kind) for c in self.constraints)


def _is_stress(kind: str) -> bool:
    from .expr import _REGISTRY
    from .responses import StressResponse
    cls = _REGISTRY.get(kind)
    return isinstance(cls, type) and issubclass(cls, StressResponse)


@dataclass(frozen=True)
class Phase:
    """A change of the problem between two steps."""

    reason: str            # "beta" (continuation step) or "round" (targets re-aimed)
    beta: float            # projection sharpness from now on
    round: int             # check-and-correct round from now on


Probe = Callable[[np.ndarray], "tuple[float, np.ndarray]"]


class Optimizer(ABC):
    """Proposes the next design from responses and gradients; see the module docstring."""

    name: ClassVar[str] = "?"

    def supports(self, problem: Problem) -> str | None:
        return None

    def setup(self, problem: Problem) -> None:
        self.problem = problem

    @abstractmethod
    def step(self, z: np.ndarray, f0: float, df0: np.ndarray, g: np.ndarray, dg: np.ndarray,
             probe: Probe | None = None) -> np.ndarray:
        """Next design.  ``g`` (m,), ``dg`` (m, n); m may be 0."""

    def reset(self) -> None:
        """Forget what earlier steps taught (the problem changed)."""

    def phase(self, change: Phase) -> None:
        self.reset()

    def info(self) -> dict[str, Any]:
        return {}

    def options(self) -> dict[str, Any]:
        return {}

    def __repr__(self):
        opts = ", ".join(f"{k}={v!r}" for k, v in self.options().items())
        return f"{type(self).__name__}({opts})"


_OPTIMIZERS: dict[str, type[Optimizer]] = {}


def register_optimizer(cls: type[Optimizer]) -> type[Optimizer]:
    """Class decorator: make ``cls`` available to ``generate(optimizer=cls.name)``."""
    _OPTIMIZERS[cls.name] = cls
    return cls


def available_optimizers() -> list[str]:
    return sorted(_OPTIMIZERS)


def get_optimizer(spec: "str | Optimizer" = "mma", **options) -> Optimizer:
    """A fresh optimizer from a name (with options) or a copy of an instance."""
    if isinstance(spec, Optimizer):
        if options:
            raise TypeError("pass options to the optimizer's constructor, not alongside an instance")
        return copy.deepcopy(spec)
    if spec not in _OPTIMIZERS:
        raise ModelError(f"unknown optimizer {spec!r}; known: {available_optimizers()}")
    return _OPTIMIZERS[spec](**options)


@register_optimizer
@dataclass(repr=False)
class MMAOptimizer(Optimizer):
    """The method of moving asymptotes (``mma.py``; Svanberg 1987, 2007).

    ``move`` is the largest change of a variable per step: by default 0.05
    with a stress constraint, else 0.2.  Once beta passes 4 it shrinks as
    ``move * 4 / beta``, because a steep projection turns small steps in z
    into large jumps in density.  This schedule is jig's choice, in the
    manner of Wang, Lazarov & Sigmund 2011 (theory §9.5).  The asymptotes
    are reset whenever the problem changes."""

    name: ClassVar[str] = "mma"
    move: float | None = None
    asyinit: float = 0.5
    asyincr: float = 1.2
    asydecr: float = 0.7
    _mma: MMA | None = field(default=None, init=False, repr=False)

    def setup(self, problem: Problem) -> None:
        super().setup(problem)
        if self.move is None:
            self.move = 0.05 if problem.has_stress_limit else 0.2
        # MMA needs at least one constraint: without any, an inactive dummy.
        self._mma = MMA(problem.n, max(problem.m, 1), problem.lo, problem.hi, move=self.move,
                        asyinit=self.asyinit, asyincr=self.asyincr, asydecr=self.asydecr)

    def step(self, z, f0, df0, g, dg, probe=None):
        if len(g) == 0:
            g, dg = np.array([-1.0]), np.zeros((1, len(z)))
        return self._mma.step(z, f0, df0, g, dg)

    def reset(self) -> None:
        self._mma.reset()

    def phase(self, change: Phase) -> None:
        if change.reason == "beta":
            self._mma.move = self.move * min(1.0, 4.0 / change.beta)
        self.reset()

    def info(self) -> dict[str, Any]:
        return {"move": self._mma.move}

    def options(self) -> dict[str, Any]:
        return {"move": self.move, "asyinit": self.asyinit, "asyincr": self.asyincr,
                "asydecr": self.asydecr}


@register_optimizer
@dataclass(repr=False)
class GCMMAOptimizer(MMAOptimizer):
    """Globally convergent MMA (``mma.GCMMA``; Svanberg 2007).

    Like ``"mma"``, with inner iterations that re-solve the subproblem until
    its approximations do not underestimate any function at the candidate.
    Each inner iteration is one analysis through ``probe`` (at most
    ``max_inner`` per step), so a step can cost several analyses; in return
    no step is taken on an approximation the analysis contradicts."""

    name: ClassVar[str] = "gcmma"
    max_inner: int = 10

    def setup(self, problem: Problem) -> None:
        Optimizer.setup(self, problem)
        if self.move is None:
            self.move = 0.05 if problem.has_stress_limit else 0.2
        self._mma = GCMMA(problem.n, max(problem.m, 1), problem.lo, problem.hi, move=self.move,
                          asyinit=self.asyinit, asyincr=self.asyincr, asydecr=self.asydecr,
                          max_inner=self.max_inner)

    def step(self, z, f0, df0, g, dg, probe=None):
        if probe is None:
            raise ValueError("gcmma needs probe(z) -> (f0, g) for its inner iterations")
        if len(g) == 0:     # the inactive dummy constraint, as for MMA
            g, dg = np.array([-1.0]), np.zeros((1, len(z)))
            evaluate = lambda x: (probe(x)[0], np.array([-1.0]))  # noqa: E731
        else:
            evaluate = probe
        return self._mma.step(z, f0, df0, g, dg, evaluate)

    def info(self) -> dict[str, Any]:
        return {"move": self._mma.move, "inner": self._mma.inner}

    def options(self) -> dict[str, Any]:
        return {**super().options(), "max_inner": self.max_inner}


@register_optimizer
@dataclass(repr=False)
class OCOptimizer(Optimizer):
    """Optimality criteria (Bendsøe & Sigmund 2003, §1.2): the classic update
    for least compliance under one volume or mass limit.

    Each step scales every variable by ``(-df0 / (lam * dg))**damping`` within the
    move limit, with the multiplier ``lam`` found by bisection so that the
    linearized constraint is met.  One analysis per step and no history.  It
    assumes the objective falls as material is added and the constraint
    rises, which holds for compliance against volume or mass and for nothing
    else here, so ``supports`` refuses other problems.  ``move`` shrinks with
    beta as MMA's does.

    Two documented departures from top88 (Andreassen et al. 2011; theory
    §10.3, §13.4): each variable is floored at 1e-3 before it is scaled
    (``max(z, 1e-3)``), so one that reached 0 can grow again, where top88's
    stays at 0; and the bisection meets the *linearized* constraint, which
    is top88's own test when the constraint is linear in z (density filter,
    no projection) and is all the optimizer can check once projection makes
    it nonlinear, since it sees only the constraint and its gradient."""

    name: ClassVar[str] = "oc"
    move: float = 0.2
    damping: float = 0.5
    _move_now: float | None = field(default=None, init=False, repr=False)

    def supports(self, problem: Problem) -> str | None:
        if problem.maximize or problem.objective_kind != "Compliance":
            return "optimality criteria minimize compliance only"
        if (problem.m != 1 or problem.constraints[0].kind not in ("Volume", "Mass")
                or problem.constraints[0].sense != "<="):
            return "optimality criteria need exactly one constraint: a volume or mass limit (<=)"
        return None

    def setup(self, problem: Problem) -> None:
        super().setup(problem)
        self._move_now = self.move

    def step(self, z, f0, df0, g, dg, probe=None):
        z = np.asarray(z, float)
        lo = np.maximum(self.problem.lo, z - self._move_now)
        hi = np.minimum(self.problem.hi, z + self._move_now)
        # Where the sensitivities have the wrong sign (filter and projection
        # can make a few slightly positive), the variable just moves down.
        ratio = np.maximum(-np.asarray(df0, float), 0.0) / np.maximum(dg[0], 1e-12)
        base = np.maximum(z, 1e-3)          # so a variable at 0 can grow again
        l1, l2 = 1e-12, 1e12
        while l2 / l1 > 1 + 1e-9:           # bisection in log(lam): it spans decades
            lam = np.sqrt(l1 * l2)
            if g[0] + dg[0] @ (np.clip(base * (ratio / lam) ** self.damping, lo, hi) - z) > 0:
                l1 = lam
            else:
                l2 = lam
        return np.clip(base * (ratio / l2) ** self.damping, lo, hi)   # the feasible side

    def phase(self, change: Phase) -> None:
        if change.reason == "beta":
            self._move_now = self.move * min(1.0, 4.0 / change.beta)

    def info(self) -> dict[str, Any]:
        return {"move": self._move_now}

    def options(self) -> dict[str, Any]:
        return {"move": self.move, "damping": self.damping}
