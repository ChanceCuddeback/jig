"""Requirements-driven design: describe a part by its interfaces, not its shape.

A ``Part`` lists where the part may exist (``domain``, optional ``envelope``),
what it touches (``interfaces``), what it is made of and what it must do.
``jig.generate(part)`` then finds the material layout (topology optimization).

Every interface compiles to three things:

* ``solid()``    material that must exist (a boss round a bolt hole, a pad);
* ``void()``     space that must stay empty (the bore, head access, keep-outs);
* ``supports()`` / ``loads()``  boundary conditions on the analysis model.

Axis strings are ``"+x" "-x" "+y" "-y" "+z" "-z"``.  For a face-type
interface (bolt hole, load pad) the axis is the face's *outward* normal: the
direction from the part toward whatever it mates with.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .errors import ModelError
from . import geometry as G
from .expr import Node
from .geometry import Shape
from .materials import ElasticMaterial
from .responses import Fixed, Force, Region, RemoteLoad
from .study import Domain, Settings, Study

# ISO 273 medium clearance holes and ISO 4762 socket-head diameters (mm).
CLEARANCE = {"M3": 3.4, "M4": 4.5, "M5": 5.5, "M6": 6.6, "M8": 9.0, "M10": 11.0, "M12": 13.5}
HEAD = {"M3": 5.5, "M4": 7.0, "M5": 8.5, "M6": 10.0, "M8": 13.0, "M10": 16.0, "M12": 18.0}
_FAR = 1_000.0  # "through everything" length for clearance volumes, mm


def _axis(axis: str) -> tuple[str, np.ndarray]:
    if len(axis) != 2 or axis[0] not in "+-" or axis[1] not in "xyz":
        raise ModelError(f"axis must be like '+x' or '-z', got {axis!r}")
    n = np.zeros(3)
    n["xyz".index(axis[1])] = 1.0 if axis[0] == "+" else -1.0
    return axis[1], n


def _per_case(v):
    """A load vector as a float 3-tuple, or a dict of case -> such tuples."""
    if isinstance(v, dict):
        return {str(k): tuple(float(x) for x in vec) for k, vec in v.items()}
    return tuple(float(x) for x in v)


def _cyl(start, n, letter, radius, length) -> G.Cylinder:
    """Cylinder from ``start`` running ``length`` along unit vector ``n``."""
    c = np.asarray(start, float) + n * (length / 2.0)
    return G.Cylinder(tuple(c), radius, length, letter)


def _slab(center, n, letter, size2, thickness) -> G.Box:
    """Box centred at ``center``: ``thickness`` along ``n``, ``size2`` across."""
    k = "xyz".index(letter)
    dims, it = [0.0] * 3, iter(size2)
    for i in range(3):
        dims[i] = thickness if i == k else float(next(it))
    return G.Box(tuple(float(v) for v in center), tuple(dims))


class Interface(Node):
    """Base: something the part must provide or respect."""

    def solid(self) -> Shape | None:
        return None

    def void(self) -> Shape | None:
        return None

    def supports(self) -> list:
        return []

    def loads(self) -> list:
        return []


@dataclass(eq=False)
class BoltHole(Interface):
    """A clearance hole for a bolt, with a boss of material round it.

    ``at`` is the hole centre on the mating face and ``axis`` the face's
    outward normal.  The boss runs ``depth`` into the part; the bolt head
    sits on its inner end, and a clear path for the head and tool runs on
    from there.  With ``fixed`` the mating face (an annulus) is clamped.
    """

    name: str
    at: tuple
    axis: str = "-x"
    size: str = "M6"
    boss: float = 4.0            # wall thickness round the clearance hole, mm
    depth: float = 8.0           # boss length into the part, mm
    fixed: bool = True
    head_access: bool = True
    diameter: float = 0.0        # clearance diameter; 0 = from ``size``

    def __post_init__(self):
        self.at = tuple(float(v) for v in self.at)
        _axis(self.axis)
        if not self.diameter and self.size not in CLEARANCE:
            raise ModelError(f"unknown bolt size {self.size!r}; give diameter= instead")

    @property
    def clearance(self) -> float:
        return self.diameter or CLEARANCE[self.size]

    @property
    def outer_radius(self) -> float:
        return self.clearance / 2 + self.boss

    def solid(self):
        letter, n = _axis(self.axis)
        return _cyl(self.at, -n, letter, self.outer_radius, self.depth)

    def void(self):
        letter, n = _axis(self.axis)
        at = np.asarray(self.at)
        bore = _cyl(at + n, -n, letter, self.clearance / 2, self.depth + 2.0)
        if not self.head_access:
            return bore
        head = HEAD.get(self.size, 1.6 * self.clearance) + 2.0
        access = _cyl(at - n * self.depth, -n, letter, head / 2, _FAR)
        return G.union(bore, access)

    @property
    def region(self) -> Region:
        """The mating face: an annulus round the hole."""
        letter, n = _axis(self.axis)
        disk = G.Cylinder(self.at, self.outer_radius, 1.0, letter)
        hole = G.Cylinder(self.at, self.clearance / 2, 2.0, letter)
        return Region(self.name, G.Difference(disk, hole))

    def supports(self):
        return [Fixed(self.region)] if self.fixed else []


@dataclass(eq=False)
class LoadPad(Interface):
    """A face that receives a load: a rectangular pad of material whose
    outer face (centre ``at``, outward normal ``normal``) carries ``force``
    (N), spread evenly.

    ``force`` is one vector, or a dict of load case name -> vector for a
    pad loaded differently in several cases.  ``moment`` (N*mm, same forms)
    adds a moment, and ``about`` moves the point the load acts at off the
    face (a pin or arm sticking out of it): then the pad carries the force
    and moment as a ``RemoteLoad``, by the RBE3 rule.  A case named in
    ``moment`` but not in ``force`` carries a moment alone."""

    name: str
    at: tuple
    normal: str = "+z"
    size: tuple = (10.0, 10.0)   # pad extent across the normal, in axis order
    force: tuple | dict = (0.0, 0.0, 0.0)
    thickness: float = 3.0       # solid pad depth under the face, mm
    moment: tuple | dict = (0.0, 0.0, 0.0)
    about: tuple | None = None   # where the load acts; None: the face centre ``at``

    def __post_init__(self):
        self.at = tuple(float(v) for v in self.at)
        self.size = tuple(float(v) for v in self.size)
        self.force = _per_case(self.force)
        self.moment = _per_case(self.moment)
        per_case_force = isinstance(self.force, dict)
        other = self.moment if per_case_force else self.force   # the one that may be a vector
        if per_case_force != isinstance(self.moment, dict) and any(other):
            raise ModelError(f"LoadPad {self.name!r}: give force and moment both per case (dicts) "
                             "or both as one vector")
        if self.about is not None:
            self.about = tuple(float(v) for v in self.about)
        _axis(self.normal)

    def solid(self):
        letter, n = _axis(self.normal)
        return _slab(np.asarray(self.at) - n * self.thickness / 2, n, letter, self.size, self.thickness)

    @property
    def region(self) -> Region:
        letter, n = _axis(self.normal)
        return Region(self.name, _slab(self.at, n, letter, self.size, 1.0))

    def loads(self):
        if isinstance(self.force, dict) or isinstance(self.moment, dict):
            forces = self.force if isinstance(self.force, dict) else {}
            moments = self.moment if isinstance(self.moment, dict) else {}
            cases = list(dict.fromkeys([*forces, *moments]))
        else:
            forces, moments, cases = {"": self.force}, {"": self.moment}, [""]
        region, zero = self.region, (0.0, 0.0, 0.0)
        out = []
        for case in cases:
            f, m = forces.get(case, zero), moments.get(case, zero)
            if self.about is None and not any(m):
                out.append(Force(region, f, case))
            else:
                out.append(RemoteLoad(region, self.about or self.at, f, m, case))
        return out


@dataclass(eq=False)
class KeepOut(Interface):
    """Space the part must not occupy (another component, a cable run)."""

    name: str
    shape: Shape

    def void(self):
        return self.shape


@dataclass(eq=False)
class KeepIn(Interface):
    """Material the part must keep (a datum surface, a label area)."""

    name: str
    shape: Shape

    def solid(self):
        return self.shape


@dataclass(eq=False)
class Process(Node):
    """Manufacturing limits.  ``min_feature`` (mm) sets the density filter
    radius, which is what keeps members from getting thinner than about that
    size.  It is raised to 1.5 voxels if smaller."""

    min_feature: float = 0.0


@dataclass(eq=False)
class Part(Node):
    """A part defined by requirements.  Generate it with ``jig.generate``."""

    domain: Domain
    material: ElasticMaterial      # Material (isotropic) or OrthotropicMaterial
    interfaces: list
    objective: Node
    constraints: list = field(default_factory=list)
    monitor: list = field(default_factory=list)
    envelope: Shape | None = None    # optional: material only inside this shape
    process: Process = field(default_factory=Process)
    settings: Settings = field(default_factory=Settings)
    name: str = "part"

    def solids(self) -> list[Shape]:
        return [s for i in self.interfaces if (s := i.solid()) is not None]

    def voids(self) -> list[Shape]:
        return [s for i in self.interfaces if (s := i.void()) is not None]

    def to_study(self, geometry: Shape | None = None) -> Study:
        """The analysis problem.  ``geometry`` defaults to the design space;
        pass a generated shape to re-analyse it like any parametric design."""
        if geometry is None:
            geometry = self.envelope or G.box_between(self.domain.lo, self.domain.hi)
        return Study(
            geometry=geometry, material=self.material, domain=self.domain,
            supports=[s for i in self.interfaces for s in i.supports()],
            loads=[ld for i in self.interfaces for ld in i.loads()],
            objective=self.objective, constraints=list(self.constraints),
            settings=self.settings, name=self.name, monitor=list(self.monitor))
