"""The interface every physics implements: jig's own and yours alike.

A **physics** turns the part's material fields into *states*: nodal
displacements, temperatures, potentials.  It comes in two halves, like the
rest of jig:

``Physics``
    The declaration: plain data on ``Study.physics``.  It says which states
    it ``provides``, which states of other physics it ``reads`` (must have)
    or ``uses`` (takes if some physics provides them), and how to
    ``prepare`` a solver.
``PhysicsSolver``
    The numbers, on a discretized study, with two operations:

    * ``solve(model, states)`` -> the states it provides;
    * ``vjp(model, states, grads)`` -> given dR/d(state) for each response
      R, the same derivative carried back to the material fields and to the
      states it read.

If sources must reach a sink through material, as heat must, the solver puts
``(sources, sinks)``, two node masks, in ``disc.load_paths`` under its
state's name; a shape check then fails a shape that cuts them off.

``prepare_physics`` orders the physics so each runs after the states it
takes.  A backend then calls every ``solve`` in that order, evaluates the
responses, and calls every ``vjp`` in the reverse order.  That gives exact
gradients through one-way coupled physics without any of them knowing about
the others.  Two-way coupling is one physics that provides both states.

Material fields (``Model``) a solver may read and return partials for:

``fill``    (Ne, Q)  how full of the part's material each sub-cell is (shape
            model, Q = cells**3), or the element's density (density model,
            Q = 1).  Interpolate it with ``interpolate``.
``vol``     (Ne,)    volume fraction of the part's material;
``ws``      (Ne, S)  how far inside the material each sample point is;
``scale``   (Ne, Q)  elasticity's own weights, made from ``fill``.

States are ``(C, n)`` arrays, one row per load case of the study.

**Inputs** (``INPUTS``) are the states through which a physics feeds jig's
own without either knowing the other: ``heat_input`` (C, Nn), mW put into each
node, which heat conduction adds to its sources, and ``force_input``
(C, 3 Nn), N, which elasticity adds to its loads.  Any number of physics may
provide one; their values are summed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from ..errors import ModelError
from ..expr import Node

if TYPE_CHECKING:  # pragma: no cover
    from .discretize import Discretization

#: The material fields a partial may be taken with respect to.
MATERIAL_FIELDS = ("fill", "vol", "ws", "scale")

#: States that several physics may provide, summed: name -> the physics of
#: jig's that takes it (switched on if the study does not have it).
INPUTS = {"heat_input": "HeatConduction", "force_input": "Elasticity"}


def add_states(states: dict, new: dict) -> None:
    """Put a physics' states ``new`` with the others, summing the ``INPUTS``."""
    for k, v in new.items():
        states[k] = states[k] + v if k in INPUTS and k in states else v


@dataclass
class Model:
    """Material fields of one run, and the constant matrices they act on."""

    vol: np.ndarray        # (Ne,)
    scale: np.ndarray      # (Ne, Q)
    ws: np.ndarray         # (Ne, S)
    DB: np.ndarray         # (S, 6, 24) stress at each sample point
    kind: str              # "shape" or "density"
    fill: np.ndarray       # (Ne, Q)


class Condition(Node):
    """Base of a physics' boundary conditions and sources (``Study.conditions``).

    ``physics`` names the ``Physics`` class that reads it; using a condition
    switches that physics on.  Give a subclass a ``case`` field if it can
    belong to one load case; an empty ``case`` means every case."""

    physics: ClassVar[str] = ""


class Physics(Node):
    """Declaration of a physics.  Subclasses are dataclasses (see the module
    docstring)."""

    provides: ClassVar[tuple[str, ...]] = ()
    reads: ClassVar[tuple[str, ...]] = ()
    uses: ClassVar[tuple[str, ...]] = ()

    def accepts(self, condition: Condition) -> bool:
        """Whether this physics reads ``condition``, one that names it.  One
        it does not read is refused, never left out without a word."""
        return True

    def prepare(self, disc: "Discretization") -> "PhysicsSolver":
        """A solver for the discretized study ``disc``."""
        raise NotImplementedError(f"{self.kind} does not implement prepare()")

    def prepare_body_fitted(self, mesh_model):
        """A solver for the body-fitted check (``jig.validate``), or None if
        this physics has none: its responses are then reported as not
        checked.  ``mesh_model`` is a ``body_fitted.MeshModel``."""
        return None


class PhysicsSolver(ABC):
    """A physics on a discretized study.  It may keep factorizations between
    ``solve`` and ``vjp``: ``vjp`` is only called for the model that was
    solved last."""

    @abstractmethod
    def shapes(self) -> dict[str, tuple]:
        """The shape of each state ``solve`` returns, ``(C, n)``."""

    @abstractmethod
    def solve(self, model: Model, states: dict) -> dict[str, np.ndarray]:
        """The states this physics provides.  ``states`` holds those of the
        physics that ran before it."""

    @abstractmethod
    def vjp(self, model: Model, states: dict, grads: dict) -> dict[str, np.ndarray]:
        """``grads[state]``: dR/d(state) of R responses, (R, C, n), for every
        state this physics provides.  Returns {material field or read state:
        its partial}, each with the same leading axis of R responses."""

    def element_fields(self, states: dict) -> dict[str, np.ndarray]:
        """Per-element fields (Ne,) to plot and record, by name."""
        return {}

    def warnings(self, states: dict) -> list[str]:
        """Where the run just made left the range its model is valid in, one
        sentence each: reported with the results (``Evaluation.warnings``)."""
        return []


def study_physics(study) -> list[Physics]:
    """The physics a study needs, in the order they run: the ones on
    ``study.physics``, the one of every condition, and elasticity where
    there are supports, loads or a response that reads displacements (or
    nothing else to analyse)."""
    from ..expr import node_class
    from .elasticity import Elasticity

    active = list(study.physics)
    names = [p.kind for p in active]
    wanted = []
    for c in study.conditions:
        cls = node_class(c.physics) if c.physics else None
        if cls is None or not issubclass(cls, Physics):
            raise ModelError(f"condition {c.kind} names the physics {c.physics!r}, which is not a "
                             "known Physics class")
        wanted.append((c, cls))
    # A subclass does its parent's job too, so the most derived come first.
    for c, cls in sorted(wanted, key=lambda w: -len(w[1].__mro__)):
        if not any(isinstance(p, cls) for p in active):
            try:
                active.append(cls())
            except TypeError as e:       # it has fields without defaults
                raise ModelError(f"condition {c.kind} needs {cls.kind}, which has no default "
                                 f"settings; add it to Study.physics ({e})") from None
            names.append(cls.kind)
    for c in study.conditions:
        cls = node_class(c.physics)
        owner = next(p for p in active if isinstance(p, cls))
        if not owner.accepts(c):
            raise ModelError(f"condition {c.kind} names {cls.kind}, which does not read it.  To add heat "
                             "or force, give your own physics that provides heat_input or force_input; for a "
                             "film or a pressure on the part's surface, subclass SurfaceFilm or SurfacePressure")
    for name, reader in INPUTS.items():
        cls = node_class(reader)
        if any(name in p.provides for p in active) and not any(isinstance(p, cls) for p in active):
            active.append(cls())
    needed = {s for r in study.responses() for s in r.reads}
    provided = {s for p in active for s in p.provides}
    if "displacement" not in provided and (
            study.supports or study.loads or "displacement" in needed or not active):
        active.append(Elasticity())

    provider: dict[str, Physics] = {}
    for p in active:
        for s in p.provides:
            if s in provider and s not in INPUTS:
                raise ModelError(f"both {provider[s].kind} and {p.kind} provide {s!r}; "
                                 "a study can have one physics per state")
            provider[s] = p
    for r in study.responses():
        missing = [s for s in r.reads if s not in provider]
        if missing:
            raise ModelError(f"response {r.label!r} reads {missing}, which no physics of the study "
                             f"provides (it has {[p.kind for p in active]}); add the physics or a "
                             "condition that belongs to it")
    for p in active:
        missing = [s for s in p.reads if s not in provider]
        if missing:
            raise ModelError(f"{p.kind} reads {missing}, which no physics of the study provides")

    order: list[Physics] = []
    waiting = list(active)
    while waiting:
        ready = [p for p in waiting
                 if not any(s in q.provides for q in waiting for s in (*p.reads, *p.uses))]
        if not ready:
            raise ModelError(f"{[p.kind for p in waiting]} need each other's states.  Two-way "
                             "coupling has to be one physics that provides them all")
        order.append(ready[0])
        waiting.remove(ready[0])
    return order


def prepare_physics(disc: "Discretization") -> list[PhysicsSolver]:
    """A solver for each physics of the study, in the order they run."""
    return [p.prepare(disc) for p in disc.physics]


def interpolate(disc: "Discretization", model_kind: str, fill, void_ratio: float, penal: float,
                inclusion=None):
    """Weights (Ne, Q) of a property on its unit basis from the material's
    ``fill``, and their derivative with respect to it.

    ``void_ratio + (1 - void_ratio) * fill`` for a shape, whose cut cells are
    partly full, and SIMP, ``void_ratio + (1 - void_ratio) * fill**penal``,
    for a density field.  ``inclusion``: the property of each inclusion
    over the part's, as ``Discretization.inclusion_weights`` returns it."""
    e = void_ratio
    if model_kind == "shape":
        w, dw = e + (1.0 - e) * fill, np.full(np.shape(fill), 1.0 - e)
        return (w if inclusion is None else w + disc.incl_fill * inclusion[0]), dw
    w, dw = e + (1.0 - e) * fill ** penal, (1.0 - e) * penal * fill ** (penal - 1.0)
    if inclusion is None:
        return w, dw
    beta = disc.incl_fill_el[:, None]
    return (1.0 - beta) * w + beta * inclusion[1][:, None], (1.0 - beta) * dw


@dataclass
class ResponseView:
    """What ``Response.evaluate`` sees of an analysis, the same on every
    backend: NumPy arrays of the material fields and states of one run."""

    discretization: "Discretization"
    model: Model
    states: dict
    scale: float = 1.0     # the aggregate's calibration (``Response.aggregate``)

    @property
    def kind(self) -> str:
        """``"shape"`` or ``"density"``."""
        return self.model.kind

    @property
    def fill(self) -> np.ndarray:
        return self.model.fill

    @property
    def vol(self) -> np.ndarray:
        return self.model.vol

    @property
    def sym_factor(self) -> float:
        """2 with a symmetry plane: what an extensive quantity is multiplied by."""
        return self.discretization.sym_factor

    def cases(self, response) -> list[int]:
        """Rows of the states that ``response`` reads (its load cases)."""
        return self.discretization.response_cases(response)

    def node_fill(self) -> tuple[np.ndarray, np.ndarray]:
        """How much material surrounds each node, 0 to 1 (the mean ``vol`` of
        the elements that share it), and the element-node table (Ne, 8)."""
        d = self.discretization
        nodes = d.element_nodes
        count = np.bincount(nodes.ravel(), minlength=d.grid.n_nodes)
        w = np.bincount(nodes.ravel(), np.repeat(self.vol, 8), minlength=d.grid.n_nodes)
        return w / count, nodes

    def node_fill_vjp(self, grad: np.ndarray) -> np.ndarray:
        """Carry a partial with respect to ``node_fill`` back to ``vol``."""
        d = self.discretization
        nodes = d.element_nodes
        count = np.bincount(nodes.ravel(), minlength=d.grid.n_nodes)
        return (grad / count)[nodes].sum(1)
