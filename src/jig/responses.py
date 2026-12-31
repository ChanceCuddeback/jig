"""Physical responses (objectives / constraints).

Responses are declarations only.  How each one is computed and
differentiated lives in the analysis backend (``backends/numpy_backend.py``).

Writing ``Mass() <= 0.2`` or ``MaxVonMises() <= 120`` creates a declarative
``Constraint`` node.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .errors import ModelError
from .expr import Node
from .geometry import Shape
from .physics.fem import VON_MISES, StressMeasure, shape_functions


# ---------------------------------------------------------------------------
# Regions and boundary conditions
# ---------------------------------------------------------------------------

@dataclass(eq=False)
class Region(Node):
    """A named region of space selected by a shape (not by face IDs), so it
    survives any change in the part's topology.

    It does not follow a change in the part's *dimensions*.  The grid nodes
    inside ``selector`` are picked once, when an analysis is prepared, so a
    Param with bounds in it raises ``ModelError``: the optimizer would move
    the part and leave the region behind.  Place it with plain numbers, or
    Params without bounds, where it suits every value the bounds allow.
    Running with another value of such a Param is refused too; build the
    study with that value instead.  The same holds for
    ``StressResponse.within``, ``Inclusion.shape`` and every condition."""

    name: str
    selector: Shape


@dataclass(eq=False)
class Fixed(Node):
    """Holds the displacement of a region's nodes along the axes in ``dofs``."""

    region: Region
    dofs: str = "xyz"

    def __post_init__(self):
        if not self.dofs or set(self.dofs) - set("xyz") or len(set(self.dofs)) != len(self.dofs):
            raise ModelError(f"Fixed {self.region.name!r}: dofs names the held axes, a subset of "
                             f"'xyz' such as 'z' or 'xy', not {self.dofs!r}")


@dataclass(eq=False)
class Spring(Node):
    """An elastic support: ties a region's nodes to the ground by springs.

    ``stiffness`` is the springs' total stiffness (N/mm) along x, y and z,
    a 3-vector or one number for all three; 0 leaves an axis free.  It is
    spread evenly over the region's nodes, as a ``Force`` is, so a rigid
    translation of the region by d takes a force of ``stiffness * d``.
    It is what a bolt is to the part it clamps (``BoltHole(stiffness=)``),
    or a soft mount.  Linear: it pulls as well as it pushes.  The force on
    the springs is a reaction (``ReactionForce`` on ``region``).

    ``preload`` is the force (N, a vector) the springs put on the part once
    they are tightened and before any load comes on: a bolt's pull on its
    seat, which presses the part on a ``Contact``.  A dict of load case name
    -> vector tightens it differently in each, such as new and crept.
    ``sleeve`` is what it squeezes on the way there: stress responses leave
    it out with the supports (``ignore_near_bcs``), since no shape of the
    part can lower the stress in it.

    ``anchor_on`` a ``Body``, in its region ``anchor``, the spring's other end
    pulls on that body instead of the ground: a bolt through two parts.  It
    then pulls evenly on both, following their mean displacement, and does not
    resist its seats tilting."""

    region: Region
    stiffness: tuple | float = 0.0
    preload: tuple | dict = (0.0, 0.0, 0.0)
    sleeve: Region | None = None
    anchor_on: Node | None = None
    anchor: Region | None = None

    def __post_init__(self):
        if (self.anchor_on is None) != (self.anchor is None):
            raise ModelError(f"Spring {self.region.name!r}: anchor_on (a Body) and anchor (a Region of it) go together")
        k = self.stiffness
        k = (k, k, k) if isinstance(k, (int, float)) else k
        self.stiffness = tuple(float(v) for v in k)
        if len(self.stiffness) != 3 or min(self.stiffness) < 0 or not any(self.stiffness):
            raise ModelError(f"Spring {self.region.name!r}: stiffness is the total N/mm along x, "
                             f"y and z, none negative and not all zero, not {k!r}")
        by_case = isinstance(self.preload, dict)
        each = {str(c): tuple(float(v) for v in f) for c, f in (self.preload if by_case else {"": self.preload}).items()}
        for f in each.values():
            if len(f) != 3 or any(v and not k for v, k in zip(f, self.stiffness)):
                raise ModelError(f"Spring {self.region.name!r}: preload is a force (N) along axes that have "
                                 f"stiffness, not {f!r}")
        self.preload = each if by_case else each[""]

    def preload_in(self, case: str) -> tuple:
        """The preload in load case ``case``."""
        return self.preload.get(case, (0.0, 0.0, 0.0)) if isinstance(self.preload, dict) else self.preload

    @property
    def tightened(self) -> bool:
        return any(any(f) for f in self.preload.values()) if isinstance(self.preload, dict) else any(self.preload)

    @property
    def dofs(self) -> str:
        """The axes it acts along."""
        return "".join(a for a, k in zip("xyz", self.stiffness) if k > 0)


@dataclass(eq=False)
class Force(Node):
    """Total force (N) spread evenly over a region, through its middle.

    ``case`` names the load case the force belongs to.  A study whose loads
    carry no case names has one load case; otherwise every load must name
    one, and each case is solved separately on the same supports."""

    region: Region
    total: tuple
    case: str = ""

    def __post_init__(self):
        self.total = tuple(float(v) for v in self.total)


@dataclass(eq=False)
class RemoteLoad(Node):
    """A force (N) and moment (N*mm) applied at ``point`` and carried by the
    nodes of a region: a load at an offset, such as a shelf load on a pin.

    The region's nodes share it the way an RBE3 element does: each takes an
    even part of the force, plus a part of the moment proportional to its
    distance from the nodes' centroid, so the nodal forces add up to the
    same force and to the same moment about ``point`` (theory manual (3.4a)).
    The region must not be a line if the moment has a component along it.
    ``case`` as for ``Force``."""

    region: Region
    point: tuple
    force: tuple = (0.0, 0.0, 0.0)
    moment: tuple = (0.0, 0.0, 0.0)
    case: str = ""

    def __post_init__(self):
        self.point = tuple(float(v) for v in self.point)
        self.force = tuple(float(v) for v in self.force)
        self.moment = tuple(float(v) for v in self.moment)


@dataclass(eq=False)
class Inclusion(Node):
    """A body of another, stiffer material in the part: a heat-set insert,
    a pressed-in bushing, a moulded-in nut.  Fixed, not designed.

    Inside ``shape`` the stiffness is the part's elasticity scaled by
    ``material``'s modulus over the part's reference modulus, whatever the
    part's own geometry says there (an insert usually sits in a hole of the
    part).  That is exact for an isotropic part with the inclusion's
    Poisson's ratio; otherwise the inclusion takes the part's anisotropy,
    which matters little when it is many times stiffer (theory manual
    §5.5).  The inclusion's mass and stress are not the part's: ``Mass``,
    ``Volume`` and the stress responses leave it out."""

    name: str
    shape: Shape
    material: object = None      # an ElasticMaterial; its modulus is what is used

    def modulus(self) -> float:
        if self.material is None:
            raise ModelError(f"Inclusion {self.name!r} needs a material")
        return float(self.material.elasticity()[0])


def _case_label(response, base: str) -> str:
    """``base[case]`` when the response is restricted to one load case."""
    return f"{base}[{response.case}]" if response.case else base


def _direction(response) -> tuple:
    d = tuple(float(v) for v in response.direction)
    if len(d) != 3 or not any(d):
        raise ModelError(f"{response.kind}: direction must be a nonzero 3-vector, got {d}")
    return d


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------

class Response(Node):
    """A physical quantity of a design.  Responses are pure declarations;
    each analysis backend implements (and differentiates) the ones it
    supports, so the same Study runs on any backend.

    ``unit`` is the unit of the response's value; run events report it.
    ``reads`` names the states it needs some physics to provide.

    A response jig does not have is one method, ``evaluate``, which works on
    every backend.  The backends' own functions (``@NumpyBackend.implements``)
    are for the responses that need more speed or a shared solve."""

    unit: ClassVar[str] = ""
    reads: ClassVar[tuple[str, ...]] = ()
    #: Reads one load case, so ``case`` must name it when there are several.
    one_case: ClassVar[bool] = False
    #: A smooth estimate of a peak, ``base + scale * aggregate``, whose
    #: ``scale`` the drivers recalibrate to the true peak (``peak``).
    aggregate: ClassVar[bool] = False
    #: The element field (docs/icd.md §5.3) whose largest value this is, if it
    #: is one, such as ``"von_mises"``: the viewer then colours that field up
    #: to this response's limit, and red above it.
    peak_of: ClassVar[str] = ""

    def evaluate(self, view) -> tuple:
        """``(value, {name: partial}, peak)`` from a ``ResponseView``: the
        partials of the value with respect to the material fields (``fill``,
        ``vol``, ``ws``) and states it depends on, each shaped like the field
        or state, and the true peak of an ``aggregate`` (else None)."""
        raise NotImplementedError(f"{self.kind} does not implement evaluate()")

    def aggregate_base(self, study) -> float:
        """The constant an ``aggregate`` is measured from."""
        return 0.0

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
    """External work F.u (N*mm): the classic global stiffness measure.

    With several load cases it is the sum over the cases, or with ``case``
    the work of that case alone (labelled ``compliance[case]``)."""

    unit: ClassVar[str] = "N*mm"
    reads: ClassVar[tuple] = ("displacement",)
    name: str = ""
    case: str = ""

    def __post_init__(self):
        if not self.name:
            self.name = _case_label(self, "compliance")


@dataclass(eq=False)
class BucklingIndex(Response):
    """One load case's load over the load that buckles the part, 1 at
    collapse: the inverse of its buckling factor, and 0 where no mode is
    below ``buckling.FACTOR_MAX``.  Only a shape has one, and not beside
    another elastic body: NaN there.  jig adds it where a check or the shape
    stage looks at ``min_buckling_factor``; the limit itself goes there."""

    unit: ClassVar[str] = ""
    reads: ClassVar[tuple] = ("displacement",)
    name: str = ""
    case: str = ""

    def __post_init__(self):
        if not self.name:
            self.name = _case_label(self, "buckling_index")


@dataclass(eq=False)
class Displacement(Response):
    """Mean displacement (mm) of a region along a direction.  With several
    load cases, ``case`` says which one; one constraint per case keeps a
    deflection limit in all of them.

    With ``point``, the displacement of that point instead, as if it were
    rigidly tied to the region the way a ``RemoteLoad`` is (an RBE3
    reference point): the region's mean motion plus its mean rotation times
    the lever arm.  Use it for something mounted on the part, such as a
    motor's shaft or centre of mass, which the point may lie outside of
    (theory manual (7.3a))."""

    unit: ClassVar[str] = "mm"
    reads: ClassVar[tuple] = ("displacement",)
    one_case: ClassVar[bool] = True
    region: Region = None
    direction: tuple = (0.0, 0.0, -1.0)
    name: str = ""
    case: str = ""
    point: tuple | None = None

    def __post_init__(self):
        self.direction = _direction(self)
        if self.point is not None:
            self.point = tuple(float(v) for v in self.point)
        if not self.name:
            self.name = _case_label(self, f"displacement[{self.region.name}]")


@dataclass(eq=False)
class Reaction(Response):
    """Base of ``ReactionForce`` and ``ReactionMoment``: what the supported
    nodes of ``region`` pass to their supports, F - K u at those nodes
    (theory manual (7.5)).

    ``region`` is usually a support's own region (a bolt face, an insert's
    bore); it may cover several supports, or part of one.  Only its held
    degrees of freedom count, so it must contain some.  The value is what
    the *part* pushes on the support; the support pushes back with its
    negative.  With a symmetry plane it is the reaction of the full region,
    mirror image included.  One load case, as for ``Displacement``.

    At a ``Spring`` support's nodes the reaction is the springs' force,
    what the part stretches them by.  ``offset`` is added to the value as
    it is, a constant: ``BoltHole.tension()`` puts the bolt's preload
    there, so that it reads, and is limited as, the bolt's whole tension."""

    reads: ClassVar[tuple] = ("displacement",)
    one_case: ClassVar[bool] = True

    region: Region = None
    direction: tuple = (0.0, 0.0, 1.0)
    name: str = ""
    case: str = ""
    offset: float = 0.0

    def __post_init__(self):
        self.offset = float(self.offset)
        self.direction = _direction(self)


@dataclass(eq=False)
class ReactionForce(Reaction):
    """Force (N) the part puts on the supports in ``region``, along
    ``direction``: a bolt's or insert's pull-out, the clamp force on a face.
    See ``Reaction``."""

    unit: ClassVar[str] = "N"

    def __post_init__(self):
        super().__post_init__()
        if not self.name:
            self.name = _case_label(self, f"reaction_force[{self.region.name}]")


@dataclass(eq=False)
class ReactionMoment(Reaction):
    """Moment (N*mm) the part puts on the supports in ``region``, about the
    axis through ``about`` along ``direction``, right-handed: an insert's
    torque-out about its own axis, or the prying moment on a bolt pattern.
    See ``Reaction``."""

    unit: ClassVar[str] = "N*mm"
    about: tuple = (0.0, 0.0, 0.0)

    def __post_init__(self):
        super().__post_init__()
        self.about = tuple(float(v) for v in self.about)
        if not self.name:
            self.name = _case_label(self, f"reaction_moment[{self.region.name}]")


@dataclass(eq=False)
class StressResponse(Response):
    """Smooth estimate of the peak of a stress measure: the base of
    ``MaxVonMises`` and ``MaxFailureIndex``, which differ only in the
    measure, a ``StressMeasure`` from ``measure`` (theory manual §8.1).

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
    not this response.  A distance that leaves no element to read, alone or
    together with ``within``, is refused with a ``ModelError``.

    ``within`` restricts the measure to a region, e.g. a tighter limit near
    a weld, or several regional constraints instead of one global one.

    With several load cases the samples of every case enter one P-norm, so
    the response is the worst case; ``case`` restricts it to one case (and
    adds ``[case]`` to the default label).
    """

    reads: ClassVar[tuple] = ("displacement",)
    aggregate: ClassVar[bool] = True

    P: float = 8.0
    relax: float = 0.5
    name: str = ""
    ignore_near_bcs: float = 0.0
    within: Shape | None = None   # only count elements whose centre is inside this shape
    case: str = ""

    def __post_init__(self):
        if self.case and self.name == type(self).__dataclass_fields__["name"].default:
            self.name = _case_label(self, self.name)

    def measure(self, material) -> StressMeasure:
        """The stress measure for ``material``, in grid axes."""
        raise NotImplementedError

    def softening(self, material):
        """The ``Thermal`` whose ``strength`` table the measure is divided by
        where the study has a temperature, or None."""
        return None


@dataclass(eq=False)
class MaxVonMises(StressResponse):
    """Peak von Mises stress (MPa), for any material.  Compare it with a
    yield strength only for an isotropic material; for an anisotropic one
    (``OrthotropicMaterial``) constrain ``MaxFailureIndex`` instead.  See
    ``StressResponse`` for the options."""

    unit: ClassVar[str] = "MPa"
    peak_of: ClassVar[str] = "von_mises"
    name: str = "max_von_mises"

    _legacy_fields = ("scale",)   # stored on the response before 0.2; ignored on load

    def measure(self, material):
        return VON_MISES


@dataclass(eq=False)
class MaxFailureIndex(StressResponse):
    """Peak failure index of the material (dimensionless): 1.0 at failure,
    and the factor by which the stress state could be scaled before it
    fails, so ``<= 1 / safety_factor`` is a safety factor on the load.

    For an isotropic ``Material`` it is von Mises stress over
    ``yield_strength``.  For an ``OrthotropicMaterial`` it is the Tsai-Wu
    criterion as an inverse strength ratio (theory manual §8.1), which reads
    sigma / Xk under uniaxial tension along material axis k, |sigma| / Xck
    under compression and tau / Xkl under shear.  See ``StressResponse`` for
    the options.

    Where the study has a temperature and the material a strength table
    (``Thermal.strength``), the index is over the strength left at each
    point's temperature."""

    unit: ClassVar[str] = ""
    peak_of: ClassVar[str] = "failure_index"
    name: str = "max_failure_index"

    def measure(self, material):
        return material.strength_measure()

    def softening(self, material):
        thermal = getattr(material, "thermal", None)
        return thermal if thermal is not None and thermal.strength is not None else None


@dataclass(eq=False)
class MeanTemperature(Response):
    """Mean temperature (deg C) of a region's nodes.  With several load cases,
    ``case`` says which one.  The mean temperature where heat enters is the
    usual objective for conducting it away with little material (theory
    manual §7.7)."""

    unit: ClassVar[str] = "degC"
    reads: ClassVar[tuple] = ("temperature",)
    one_case: ClassVar[bool] = True

    region: Region = None
    name: str = ""
    case: str = ""

    def __post_init__(self):
        if not self.name:
            self.name = _case_label(self, f"mean_temperature[{self.region.name}]")

    def evaluate(self, view):
        c = view.cases(self)[0]
        T = view.states["temperature"]
        grad = np.zeros_like(T)
        grad[c] = view.discretization.mean_weights(self.region)
        return grad[c] @ T[c], {"temperature": grad}, None


@dataclass(eq=False)
class MaxTemperature(Response):
    """Peak temperature (deg C) of the material, over the load cases (or
    ``case`` alone) and, with ``within``, inside that shape.

    The value is a P-norm of the temperature's rise over the coldest one
    the conditions impose, at the points where a ``StressResponse`` reads
    stress, weighted by how full of material each is, and scaled like a
    ``StressResponse`` to track the true peak (theory manual §7.7).
    ``Evaluation.peaks`` holds the true peak: for a shape, the hottest point
    inside the material.  Nodes are not read, because those just outside a
    heated surface continue the gradient beyond it."""

    unit: ClassVar[str] = "degC"
    reads: ClassVar[tuple] = ("temperature",)
    aggregate: ClassVar[bool] = True
    peak_of: ClassVar[str] = "temperature"

    P: float = 8.0
    relax: float = 0.5
    name: str = ""
    within: Shape | None = None
    case: str = ""

    def __post_init__(self):
        if not self.name:
            self.name = _case_label(self, "max_temperature")

    def aggregate_base(self, study):
        from .physics.heat import coldest
        return coldest(study)

    def evaluate(self, view):
        P, q, k = self.P, self.relax, view.cases(self)
        base = self.aggregate_base(view.discretization.study)
        d, T = view.discretization, view.states["temperature"]
        shape = view.kind == "shape"
        N = shape_functions(d.xi_sub if shape else np.zeros((1, 3)))        # (S, 8)
        w = np.maximum(view.fill, 1e-9)                                     # (Ne, S)
        keep = np.ones(w.shape)
        if self.within is not None:
            keep[self.within.evaluate(d.sub_points if shape else d.centers).reshape(w.shape) > 0] = 0.0
            if not keep.any():
                raise ModelError(f"{self.label}: no sample points inside its shape `within`")
        rise = np.maximum(T[k][:, d.element_nodes] @ N.T - base, 0.0)       # (c, Ne, S)
        s = keep * w ** q * rise
        smax = s.max()
        peak = base + float((keep * (w >= 0.5) * rise).max() if shape else smax)
        dT = np.zeros_like(T)
        if smax <= 0:
            return base, {"temperature": dT}, peak
        ratio = s / smax
        A = np.sum(ratio ** P)
        value = base + view.scale * smax * A ** (1.0 / P)
        ds = view.scale * A ** (1.0 / P - 1.0) * ratio ** (P - 1.0) * keep
        for row, g in zip(k, (ds * w ** q) @ N):
            dT[row] = np.bincount(d.element_nodes.ravel(), g.ravel(), minlength=d.grid.n_nodes)
        return value, {"temperature": dT, "fill": (ds * q * w ** (q - 1.0) * rise).sum(0)}, peak


# ---------------------------------------------------------------------------
# Objective and constraints
# ---------------------------------------------------------------------------

@dataclass(eq=False)
class Constraint(Node):
    """``response <= limit`` or ``response >= limit``.  The limit can have any
    sign, or be zero (``BoltHole.clamp() >= 0``).  Violations and
    ``check_tol`` are fractions of the limit's magnitude; a zero limit has
    none to take, so there they are amounts in the response's ``unit``:
    ``check_tol=0.02`` lets a clamp force fall 0.02 N below zero.  Where that
    is too strict or too loose, limit the response to a small margin."""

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
