"""Physical responses (objectives / constraints).

Responses are declarations only.  How each one is computed and
differentiated lives in the analysis backends (``backends/numpy_backend.py``,
``backends/jax_backend.py``).

Writing ``Mass() <= 0.2`` or ``MaxVonMises() <= 120`` creates a declarative
``Constraint`` node.
"""

from __future__ import annotations

from dataclasses import dataclass

from .expr import Node
from .geometry import Shape


# ---------------------------------------------------------------------------
# Regions and boundary conditions
# ---------------------------------------------------------------------------

@dataclass(eq=False)
class Region(Node):
    """A named region of space selected by a shape (not by face IDs), so it
    survives any change in the part's topology."""

    name: str
    selector: Shape


@dataclass(eq=False)
class Fixed(Node):
    region: Region
    dofs: str = "xyz"


@dataclass(eq=False)
class Force(Node):
    """Total force (N) spread evenly over the nodes of a region."""

    region: Region
    total: tuple

    def __post_init__(self):
        self.total = tuple(float(v) for v in self.total)


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------

class Response(Node):
    """A physical quantity of a design.  Responses are pure declarations;
    each analysis backend implements (and differentiates) the ones it
    supports, so the same Study runs on any backend."""

    @property
    def label(self) -> str:
        return getattr(self, "name", "") or self.kind

    def __le__(self, limit):
        return Constraint(self, "<=", float(limit))

    def __ge__(self, limit):
        return Constraint(self, ">=", float(limit))


@dataclass(eq=False)
class Mass(Response):
    """Part mass in kg."""

    name: str = "mass"


@dataclass(eq=False)
class Volume(Response):
    """Part volume in mm^3."""

    name: str = "volume"


@dataclass(eq=False)
class Compliance(Response):
    """External work F.u (N*mm): the classic global stiffness measure."""

    name: str = "compliance"


@dataclass(eq=False)
class Displacement(Response):
    """Mean displacement (mm) of a region along a direction."""

    region: Region = None
    direction: tuple = (0.0, 0.0, -1.0)
    name: str = ""

    def __post_init__(self):
        self.direction = tuple(float(v) for v in self.direction)
        if not self.name:
            self.name = f"displacement[{self.region.name}]"


@dataclass(eq=False)
class MaxVonMises(Response):
    """Smooth upper estimate of peak von Mises stress (MPa).

    Uses relaxed element stress ``s_e = rho_e**relax * vm_e`` (so void
    elements carry no stress) aggregated with a P-norm.  ``scale`` is
    recalibrated by the optimizer between rounds so the aggregate tracks the
    actual peak (Le et al., 2010); backends report that peak in
    ``Evaluation.peaks``.  Stress is sampled at element centres, which
    under-reads surface stress by roughly h/2 of the stress gradient: always
    check the final design with a body-fitted solver.
    """

    P: float = 8.0
    relax: float = 0.5
    scale: float = 1.0
    name: str = "max_von_mises"


# ---------------------------------------------------------------------------
# Objective and constraints
# ---------------------------------------------------------------------------

@dataclass(eq=False)
class Constraint(Node):
    response: Response
    sense: str
    limit: float

    def __repr__(self):
        return f"{self.response.label} {self.sense} {self.limit:g}"


@dataclass(eq=False)
class Minimize(Node):
    response: Response


@dataclass(eq=False)
class Maximize(Node):
    response: Response
