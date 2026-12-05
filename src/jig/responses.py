"""Physical responses (objectives / constraints).

Responses are declarations only.  How each one is computed and
differentiated lives in the analysis backends (``backends/numpy_backend.py``,
``backends/jax_backend.py``).

Writing ``Mass() <= 0.2`` or ``MaxVonMises() <= 120`` creates a declarative
``Constraint`` node.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .expr import Node
from .geometry import Shape
from .physics.fem import VON_MISES_FORM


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
    supports, so the same Study runs on any backend.

    ``unit`` is the unit of the response's value; run events report it."""

    unit: ClassVar[str] = ""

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

    unit: ClassVar[str] = "kg"
    name: str = "mass"


@dataclass(eq=False)
class Volume(Response):
    """Part volume in mm^3."""

    unit: ClassVar[str] = "mm^3"
    name: str = "volume"


@dataclass(eq=False)
class Compliance(Response):
    """External work F.u (N*mm): the classic global stiffness measure."""

    unit: ClassVar[str] = "N*mm"
    name: str = "compliance"


@dataclass(eq=False)
class Displacement(Response):
    """Mean displacement (mm) of a region along a direction."""

    unit: ClassVar[str] = "mm"
    region: Region = None
    direction: tuple = (0.0, 0.0, -1.0)
    name: str = ""

    def __post_init__(self):
        self.direction = tuple(float(v) for v in self.direction)
        if not self.name:
            self.name = f"displacement[{self.region.name}]"


@dataclass(eq=False)
class StressResponse(Response):
    """Smooth estimate of the peak of a stress measure: the base of
    ``MaxVonMises`` and ``MaxFailureIndex``, which differ only in the
    measure.  Each measure is a quadratic form, ``sqrt(sigma^T H sigma)``
    with ``H`` from ``form`` (theory manual §8.1).

    The value is a P-norm of relaxed samples ``w**relax * measure``, where
    ``w`` says how much a sample point is inside the material (so void carries
    no stress).  For an explicit shape the samples are the finite-cell
    sub-cell centres; for a density field (topology optimization) they are
    element centres.  The aggregate is multiplied by a scale that the
    optimizer recalibrates so it tracks the true peak (Le et al., 2010).
    That scale is solver state, kept on the ``Analysis``
    (``stress_scales``), not on this declaration.

    The true peak is reported in ``Evaluation.peaks``.  For an explicit shape
    it is recovered on the surface (``Discretization.surface_stress``);
    for a density field it is the largest relaxed element-centre value.

    ``ignore_near_bcs`` (mm) leaves out elements whose centre is that close
    to a support or load node.  A rigid clamp or a uniformly spread load is
    an idealization with a stress singularity at its edge: the peak there
    grows without bound as the grid is refined and no amount of material
    removes it.  Ignoring a zone of a voxel or two is standard practice;
    the stress there needs a proper joint model (contact, bolt preload),
    not this response.

    ``within`` restricts the measure to a region, e.g. a tighter limit near
    a weld, or several regional constraints instead of one global one.
    """

    P: float = 8.0
    relax: float = 0.5
    name: str = ""
    ignore_near_bcs: float = 0.0
    within: Shape | None = None   # only count elements whose centre is inside this shape

    def form(self, material) -> np.ndarray:
        """The 6x6 matrix ``H`` of the measure, in grid axes."""
        raise NotImplementedError


@dataclass(eq=False)
class MaxVonMises(StressResponse):
    """Peak von Mises stress (MPa), for any material.  Compare it with a
    yield strength only for an isotropic material; for an anisotropic one
    (``OrthotropicMaterial``) constrain ``MaxFailureIndex`` instead.  See
    ``StressResponse`` for the options."""

    unit: ClassVar[str] = "MPa"
    name: str = "max_von_mises"

    _legacy_fields = ("scale",)   # stored on the response before 0.2; ignored on load

    def form(self, material):
        return VON_MISES_FORM


@dataclass(eq=False)
class MaxFailureIndex(StressResponse):
    """Peak failure index of the material (dimensionless): stress as a
    fraction of the strength the material has in that direction, so 1.0 is
    at strength and ``<= 1 / safety_factor`` is the usual constraint.

    For an isotropic ``Material`` it is von Mises stress over
    ``yield_strength``.  For an ``OrthotropicMaterial`` it is the
    strength-scaled von Mises measure of theory manual §8.1, which reads
    sigma / X_i under uniaxial stress along material axis i and tau / S_ij
    under shear.  See ``StressResponse`` for the options."""

    unit: ClassVar[str] = ""
    name: str = "max_failure_index"

    def form(self, material):
        return material.strength_form()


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
