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

from dataclasses import dataclass, field, replace

import numpy as np

from .errors import ModelError
from . import geometry as G
from .expr import Node
from .fasteners import Fastener
from .geometry import Shape
from .limits import check_min_buckling_factor
from .materials import ElasticMaterial, OrthotropicMaterial
from .responses import (Fixed, Force, Inclusion, ReactionForce, ReactionMoment, Region, RemoteLoad,
                        Spring)
from .study import Domain, Settings, Study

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


def _case(case: str) -> str:
    """Label suffix for a response restricted to one load case."""
    return f"[{case}]" if case else ""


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
    """Base: something the part must provide or respect.

    A mount (a fixed ``BoltHole`` or ``HeatSetInsert``) is ``required``: a
    generated part has to reach it and let it carry ``Part.mount_share`` of
    what it would in an even group.  With ``required=False`` ``generate`` may
    leave it out, hole and all, where nothing reaches it."""

    def solid(self) -> Shape | None:
        return None

    def void(self) -> Shape | None:
        return None

    def supports(self) -> list:
        return []

    def loads(self) -> list:
        return []

    def inclusions(self) -> list:
        """Bodies of other material it puts in the part (``Inclusion``)."""
        return []

    def contacts(self) -> list:
        """What the part rests or is pressed on because of it (``jig.Contact``)."""
        return []

    def conditions(self) -> list:
        """Conditions of physics other than elasticity, such as a
        ``HeatSource`` on its face (``jig.Condition``)."""
        return []


@dataclass(eq=False)
class BoltHole(Interface):
    """A clearance hole for a bolt, with a boss of material round it.

    ``at`` is the hole centre on the mating face and ``axis`` the face's
    outward normal.  The boss runs ``depth`` into the part; its inner end is
    the seat the head (or washer) bears on, and a clear path for the head
    and its tool runs on from there.  A countersunk head sinks into the
    seat instead, its top flush with the boss's end.  With ``fixed`` the
    mating face (an annulus) is clamped.

    ``fastener`` says which bolt: head type, washer, tool
    (``jig.Fastener``).  ``size="M6"`` alone is short for
    ``fastener=jig.Fastener("M6")``, a socket-head cap screw.  The boss is
    at least ``seat`` wider all round than what bears on it, and for a
    countersunk head at least ``seat`` longer than the countersink.

    The bolt itself: with ``stiffness`` (N/mm, the bolt's axial stiffness,
    e.g. ``fastener.axial_stiffness(grip)``) the head holds the seat to the
    wall by a ``Spring`` along the axis, while the clamped face bears on the
    wall (held: the linear stand-in for contact, sound while the face stays
    in compression).  A load on the part then splits between more bolt
    tension and less clamp force as their stiffnesses say (the joint
    diagram).  ``preload`` (N, or a dict per load case) is the bolt's
    tension once tightened.  The joint is linear, so the tightened state
    adds to the loaded one: the preload adds to ``tension()``, the bolt's
    tension, to hold under its proof load, and to ``clamp()``, the force
    the face still presses on the wall with, to keep above zero (or a
    margin) so the joint does not open.  It is not a load in the analysis:
    the boss's own squeeze under the head is left out (theory manual §9.1).
    ``checks(material)`` gives the limits that keep the joint sound, that
    squeeze among them; a ``Part`` refuses a preload that crushes its
    material.

    ``contact=True`` replaces that stand-in by the thing itself: the wall is a
    ``jig.Contact`` of the part (``Part.contacts``), and nothing holds the
    face but the bolt's pull on its seat, the wall's push wherever the part
    touches it, and friction.  The part can then lift, pry and slide.  Give
    ``stiffness`` and ``preload``; ``tension()`` is the bolt's real tension,
    prying included.

    ``through=body`` bolts the part to that ``jig.Body``: the bolt ends in a
    nut that bears on the body ``nut`` mm behind the face, and squeezes the
    two together.  Give the body its clearance hole (``shank()``).
    """

    name: str
    at: tuple
    axis: str = "-x"
    size: str | None = None      # short for fastener=Fastener(size); default M6
    boss: float = 4.0            # wall thickness round the clearance hole, mm
    depth: float = 8.0           # boss length into the part, mm
    fixed: bool = True
    head_access: bool = True
    diameter: float = 0.0        # clearance diameter; 0 = from the fastener
    fastener: Fastener | None = None
    seat: float = 1.0            # least boss margin round the bearing face, mm
    stiffness: float = 0.0       # bolt's axial stiffness, N/mm; 0 = no bolt spring
    preload: float | dict = 0.0  # bolt tension, N (or per load case)
    contact: bool = False        # held by the bolt's pull on a jig.Contact, not by its face
    through: Node | None = None  # with contact: the jig.Body it is bolted to, instead of fixed ground
    nut: float = 0.0             # with through: how far behind the face the nut bears on that body, mm
    required: bool = True        # False: generate may leave it out, where nothing reaches it

    def __post_init__(self):
        self.at = tuple(float(v) for v in self.at)
        _axis(self.axis)
        self.stiffness = float(self.stiffness)
        self.preload = ({str(k): float(v) for k, v in self.preload.items()}
                        if isinstance(self.preload, dict) else float(self.preload))
        pre = self.preload.values() if isinstance(self.preload, dict) else [self.preload]
        if self.stiffness < 0 or min(pre) < 0:
            raise ModelError(f"BoltHole {self.name!r}: stiffness and preload must not be negative")
        bolt = self.stiffness > 0 or any(pre)
        if bolt and not self.fixed:
            raise ModelError(f"BoltHole {self.name!r}: stiffness and preload model the bolt "
                             "clamping the face to the wall, so the hole must be fixed=True")
        if self.fastener is None:
            self.fastener = Fastener(self.size or "M6", diameter=self.diameter)
        elif self.size not in (None, self.fastener.size):
            raise ModelError(f"BoltHole {self.name!r}: size {self.size!r} disagrees with its "
                             f"fastener's {self.fastener.size!r}; give one or the other")
        elif self.diameter and self.diameter != self.fastener.diameter:
            self.fastener = replace(self.fastener, diameter=self.diameter)
        self.size = self.fastener.size
        if self.contact and not (self.stiffness > 0 and any(pre)):
            raise ModelError(f"BoltHole {self.name!r}: with contact=True only the bolt holds the part, so it needs "
                             "stiffness and preload")
        if self.through is not None and not (self.contact and self.nut > 0):
            raise ModelError(f"BoltHole {self.name!r}: a bolt through a Body needs contact=True and nut=, how far "
                             "behind the face the nut bears on it, mm")
        if self.seat < 0:
            raise ModelError(f"BoltHole {self.name!r}: seat must not be negative, got {self.seat}")
        if self.fastener.countersunk and self.depth < self.fastener.countersink_depth + self.seat:
            raise ModelError(
                f"BoltHole {self.name!r}: a {self.size} countersunk head needs a boss at least "
                f"{self.fastener.countersink_depth + self.seat:.2f} mm deep "
                f"(countersink {self.fastener.countersink_depth:.2f} + seat {self.seat}), "
                f"got depth={self.depth}")
        if bolt and self.fastener.countersunk:
            raise ModelError(f"BoltHole {self.name!r}: a countersunk head bears on its cone, not "
                             "a flat seat; stiffness and preload are not modelled for it yet")

    @property
    def clearance(self) -> float:
        return self.fastener.clearance

    @property
    def outer_radius(self) -> float:
        return max(self.clearance / 2 + self.boss, self.fastener.bearing_diameter / 2 + self.seat)

    def solid(self):
        letter, n = _axis(self.axis)
        return _cyl(self.at, -n, letter, self.outer_radius, self.depth)

    def void(self):
        letter, n = _axis(self.axis)
        at = np.asarray(self.at)
        f = self.fastener
        seat = at - n * self.depth                     # the boss's inner end
        parts = [_cyl(at + n, -n, letter, self.clearance / 2, self.depth + 2.0)]   # the bore
        if f.countersunk:
            # 90 degree cone: the head's diameter at the seat, the bore's
            # at countersink_depth below it; run on 1 mm past the seat so
            # the cut opens cleanly.
            c = f.countersink_depth
            centre = seat + n * (c - 1.0) / 2
            wide, narrow = f.head_diameter / 2 + 1.0, f.clearance / 2
            # Cone's r1 is at the low end of the axis: the wide end if n points up it.
            r1, r2 = (wide, narrow) if n.sum() > 0 else (narrow, wide)
            parts.append(G.Cone(tuple(centre), r1, r2, c + 1.0, letter))
        if self.head_access:
            stand = 0.0 if f.countersunk else f.head_height
            length = stand + f.tool_length if f.tool_length else _FAR
            parts.append(_cyl(seat, -n, letter, f.access_diameter / 2, length))
        return parts[0] if len(parts) == 1 else G.union(*parts)

    @property
    def region(self) -> Region:
        """The mating face: an annulus round the hole."""
        letter, n = _axis(self.axis)
        disk = G.Cylinder(self.at, self.outer_radius, 1.0, letter)
        hole = G.Cylinder(self.at, self.clearance / 2, 2.0, letter)
        return Region(self.name, G.Difference(disk, hole))

    @property
    def seat_region(self) -> Region:
        """The seat the head (or washer) bears on: an annulus at the boss's
        inner end, from the bore to the bearing diameter."""
        letter, n = _axis(self.axis)
        c = tuple(np.asarray(self.at) - n * self.depth)
        disk = G.Cylinder(c, self.fastener.bearing_diameter / 2, 1.0, letter)
        hole = G.Cylinder(c, self.clearance / 2, 2.0, letter)
        return Region(f"{self.name}.seat", G.Difference(disk, hole))

    @property
    def nut_region(self) -> Region:
        """What the nut bears on, on the body ``through``: as large as the head."""
        letter, n = _axis(self.axis)
        c = tuple(np.asarray(self.at) + n * self.nut)
        return Region(f"{self.name}.nut", G.Difference(G.Cylinder(c, self.fastener.bearing_diameter / 2, 1.0, letter),
                                                       G.Cylinder(c, self.clearance / 2, 2.0, letter)))

    def shank(self) -> Shape:
        """The clearance hole through the body ``through``, to cut from it."""
        letter, n = _axis(self.axis)
        c = tuple(np.asarray(self.at) + n * self.nut / 2)
        return G.Cylinder(c, self.clearance / 2, self.nut + 2.0, letter)

    @property
    def grip(self) -> float:
        """The bolt's clamp length: the boss, the body it goes ``through``, and
        the washer under the head."""
        from .fasteners import WASHER
        return self.depth + self.nut + (WASHER[self.size][1] if self.fastener.washer else 0.0)

    def supports(self):
        if not self.fixed:
            return []
        if not self.stiffness:
            return [Fixed(self.region)]
        letter, n = _axis(self.axis)
        k = tuple(self.stiffness if a == letter else 0.0 for a in "xyz")
        if self.contact:
            pull = {c: tuple(P * n) for c, P in self.preload.items()} if isinstance(self.preload, dict) else \
                tuple(self.preload * n)
            c = tuple(np.asarray(self.at) - n * self.depth / 2)
            sleeve = Region(f"{self.name}.sleeve", G.Cylinder(c, self.outer_radius, self.depth + 1.0, letter))
            if self.through is None:
                return [Spring(self.seat_region, k, pull, sleeve)]
            return [Spring(self.seat_region, k, pull, sleeve, self.through, self.nut_region)]
        return [Fixed(self.region), Spring(self.seat_region, k)]

    def _preload(self, case: str) -> float:
        return self.preload.get(case, 0.0) if isinstance(self.preload, dict) else self.preload

    def tension(self, case: str = "") -> ReactionForce:
        """The bolt's tension (N): its preload plus what the part stretches
        it by, a reaction on the seat's spring (theory manual (7.5)).  Needs
        ``stiffness``."""
        if not self.stiffness:
            raise ModelError(f"BoltHole {self.name!r}: tension() needs the bolt's stiffness; "
                             "give stiffness= (e.g. fastener.axial_stiffness(grip))")
        _, n = _axis(self.axis)
        return ReactionForce(self.seat_region, tuple(-n), name=f"tension[{self.name}]" + _case(case),
                             case=case, offset=0.0 if self.contact else self._preload(case))

    def clamp(self, case: str = "") -> ReactionForce:
        """The force (N) the face presses on the wall with: the preload, less
        what the load takes off it (a reaction on the face, (7.5)).  Below
        zero, the joint would open."""
        if not self.fixed:
            raise ModelError(f"BoltHole {self.name!r}: clamp() reads the face's reaction, so the "
                             "hole must be fixed=True")
        if self.contact:
            raise ModelError(f"BoltHole {self.name!r}: with contact=True the whole face presses on the wall, not "
                             "each bolt's; read jig.ContactForce of the contact instead of clamp()")
        _, n = _axis(self.axis)
        return ReactionForce(self.region, tuple(n), name=f"clamp[{self.name}]" + _case(case),
                             case=case, offset=self._preload(case))

    def checks(self, material, case=None, **options) -> list:
        """The constraints that keep this bolt's joint sound in a part of
        ``material``: the seat not crushed, the bolt under its proof load, the
        face shut and not slipping.  Add them to ``constraints``:

            constraints=[..., *bolt.checks(jig.materials.PLA_FFF)]

        ``options`` are ``jig.Joint``'s: ``friction``, ``safety``,
        ``preload_left``, ``grade``, ``slips``.  Slip is judged for this bolt
        alone; ``jig.Joint(bolts).checks(material)`` judges the bolts of a
        face together, as they slip (theory manual §9.1)."""
        from .joints import Joint
        return Joint([self], name=self.name, **options).checks(material, case)


@dataclass(eq=False)
class HeatSetInsert(Interface):
    """A threaded insert melted into the part (brass, by default), and the
    screw in it.

    ``at`` is the centre of the insert's top, flush with the mating face,
    and ``axis`` the face's outward normal.  ``diameter`` and ``length`` are
    the insert's, from its datasheet; the pilot hole runs ``extra`` deeper,
    and the boss keeps ``wall`` of the part round it and ``floor`` under it.

    The insert is an ``Inclusion`` (theory manual §5.5), modelled solid:
    the screw fills its bore.  Two regions read and carry its loads:
    ``screw`` (the nodes inside the thread's diameter, along the insert)
    and ``face`` (the mating annulus round it).

    * ``fixed=True``: the screw holds the part (a mount): ``screw`` is held,
      and with ``clamp_face`` the face too (bonded: the linear stand-in for
      contact, sound while the face stays in compression).
    * ``fixed=False``: the screw carries ``force`` and ``moment`` (one
      vector, or a dict per load case) into the part, acting at ``about``
      (default: ``at``), spread over ``screw`` as a ``RemoteLoad``.

    ``preload`` (N, or a dict per load case) is the screw's tension: it
    pulls the insert out along ``axis`` and the mating part pushes ``face``
    in, a pair that balances itself.  On a fixed insert the screw is the
    support, so it supplies the pull and only the face's push is a load.
    With both ``screw`` and ``face`` held the preload would act on held
    nodes only, so that is refused.

    ``pull_out()`` and ``torque_out()`` are the responses to limit against
    the insert's rated pull-out force and torque: what the plastic puts on
    the insert, against the screw (fixed inserts only)."""

    name: str
    at: tuple
    axis: str = "+z"
    size: str = "M3"             # thread; the screw's nominal diameter
    diameter: float = 0.0        # insert's outside diameter, mm (datasheet)
    length: float = 0.0          # insert's length, mm (datasheet)
    wall: float = 2.0            # part round the insert, mm
    extra: float = 1.0           # pilot hole past the insert, mm
    floor: float = 1.0           # part under the pilot hole, mm
    material: object = None      # default: brass C36000
    fixed: bool = True
    clamp_face: bool = True
    preload: float | dict = 0.0
    force: tuple | dict = (0.0, 0.0, 0.0)
    moment: tuple | dict = (0.0, 0.0, 0.0)
    about: tuple | None = None
    required: bool = True        # False: generate may leave it out, where nothing reaches it

    def __post_init__(self):
        self.at = tuple(float(v) for v in self.at)
        _axis(self.axis)
        if not (self.diameter > 0 and self.length > 0):
            raise ModelError(f"HeatSetInsert {self.name!r}: give the insert's diameter and length "
                             "(mm) from its datasheet")
        if self.thread >= self.diameter:
            raise ModelError(f"HeatSetInsert {self.name!r}: a {self.size} thread does not fit in a "
                             f"{self.diameter} mm insert")
        for f in ("wall", "extra", "floor"):
            if getattr(self, f) < 0:
                raise ModelError(f"HeatSetInsert {self.name!r}: {f} must not be negative")
        if self.material is None:
            from .materials import BRASS_C36000
            self.material = BRASS_C36000
        self.force, self.moment = _per_case(self.force), _per_case(self.moment)
        if not isinstance(self.preload, dict):
            self.preload = float(self.preload)
        else:
            self.preload = {str(k): float(v) for k, v in self.preload.items()}
        if self.about is not None:
            self.about = tuple(float(v) for v in self.about)
        carries = any(self.force) if not isinstance(self.force, dict) else bool(self.force)
        carries |= any(self.moment) if not isinstance(self.moment, dict) else bool(self.moment)
        if self.fixed and carries:
            raise ModelError(f"HeatSetInsert {self.name!r}: a fixed insert holds the part; give "
                             "force or moment only with fixed=False")
        if self.fixed and self.clamp_face and self._has_preload():
            raise ModelError(f"HeatSetInsert {self.name!r}: with the screw and the face both held, "
                             "preload acts on held nodes only and does nothing; set "
                             "clamp_face=False to model it")

    def _has_preload(self) -> bool:
        return any(self.preload.values()) if isinstance(self.preload, dict) else bool(self.preload)

    @property
    def thread(self) -> float:
        try:
            return float(self.size.lstrip("Mm"))
        except ValueError:
            raise ModelError(f"HeatSetInsert {self.name!r}: size must be a metric thread like "
                             f"'M3', got {self.size!r}") from None

    @property
    def outer_radius(self) -> float:
        return self.diameter / 2 + self.wall

    def _along(self, radius, start, length) -> G.Cylinder:
        """Cylinder of ``radius`` from ``start`` mm below the face, ``length`` deep."""
        letter, n = _axis(self.axis)
        return _cyl(np.asarray(self.at) - n * start, -n, letter, radius, length)

    def solid(self):
        return self._along(self.outer_radius, 0.0, self.length + self.extra + self.floor)

    def void(self):
        # The pilot hole, from 1 mm proud of the face so the cut opens cleanly.
        return self._along(self.diameter / 2, -1.0, self.length + self.extra + 1.0)

    def inclusions(self):
        return [Inclusion(self.name, self._along(self.diameter / 2, 0.0, self.length), self.material)]

    @property
    def screw(self) -> Region:
        """The screw in the insert: nodes inside the thread's diameter."""
        return Region(f"{self.name}.screw", self._along(self.thread / 2, 0.0, self.length))

    @property
    def face(self) -> Region:
        """The mating annulus round the insert."""
        letter, _ = _axis(self.axis)
        disk = G.Cylinder(self.at, self.outer_radius, 1.0, letter)
        hole = G.Cylinder(self.at, self.diameter / 2, 2.0, letter)
        return Region(f"{self.name}.face", G.Difference(disk, hole))

    def supports(self):
        if not self.fixed:
            return []
        return [Fixed(self.screw)] + ([Fixed(self.face)] if self.clamp_face else [])

    def pull_out(self, case: str = "") -> "ReactionForce":
        """Force (N) pulling the insert out of the part: what the part puts
        on the screw, along -axis (theory manual (7.5))."""
        self._check_fixed("pull_out")
        _, n = _axis(self.axis)
        return ReactionForce(self.screw, tuple(-n), name=f"pull_out[{self.name}]" + _case(case), case=case)

    def torque_out(self, case: str = "") -> "ReactionMoment":
        """Torque (N*mm) about the insert's axis that the part puts on the
        screw, right-handed about ``axis``."""
        self._check_fixed("torque_out")
        _, n = _axis(self.axis)
        return ReactionMoment(self.screw, tuple(n), about=self.at,
                              name=f"torque_out[{self.name}]" + _case(case), case=case)

    def _check_fixed(self, what):
        if not self.fixed:
            raise ModelError(f"HeatSetInsert {self.name!r}: {what} reads the screw's reaction, so the "
                             "insert must be fixed=True")

    def loads(self):
        _, n = _axis(self.axis)
        out = []
        pre = self.preload if isinstance(self.preload, dict) else {"": self.preload}
        for case, p in pre.items():
            if p:
                if not self.fixed:       # a fixed screw is the support: it supplies the pull
                    out.append(Force(self.screw, tuple(n * p), case))
                out.append(Force(self.face, tuple(-n * p), case))
        if not self.fixed:
            if isinstance(self.force, dict) or isinstance(self.moment, dict):
                forces = self.force if isinstance(self.force, dict) else {}
                moments = self.moment if isinstance(self.moment, dict) else {}
                cases = list(dict.fromkeys([*forces, *moments]))
            else:
                forces, moments, cases = {"": self.force}, {"": self.moment}, [""]
            zero = (0.0, 0.0, 0.0)
            for case in cases:
                f, m = forces.get(case, zero), moments.get(case, zero)
                if any(f) or any(m):
                    out.append(RemoteLoad(self.screw, self.about or self.at, f, m, case))
        return out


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
    size.  It is raised to 1.5 voxels if smaller.

    ``min_thickness`` (mm) is the thinnest member allowed.  The shape stage
    (``jig.refine``, ``generate``'s shape stage) holds the generated
    surface to it, and to at least two voxels of its grid.  The density stage
    cannot: there it only raises the filter radius to it.

    ``build`` is the direction the part is printed in, ``"+z"`` say: the way
    the layers pile up, away from the plate.  With it, a result's
    ``print_check`` measures what overhangs.  An ``OrthotropicMaterial``
    must be oriented to match (``material.oriented(raster="x", build="z")``);
    a ``Part`` whose two disagree is refused.

    ``max_overhang`` (needs ``build``) also keeps overhangs out of generated
    material (``printing.OverhangFilter``, theory §9.6).  It is the largest
    angle between a downward-facing surface and the build direction, in
    degrees: 0 is an upright wall, 45 the usual limit, 90 a flat ceiling.
    The density stage works at 45 degrees, the angle of its cubic voxels: it
    holds a limit above 45 by keeping to 45, and ``generate`` refuses one
    below.  Required solids and voids stay as you wrote them, so a bore's
    roof still overhangs, and the shape stage does not know the limit: see
    ``print_check``, which is reported and is never part of ``feasible``.

    Both are off by default (None)."""

    min_feature: float = 0.0
    min_thickness: float = 0.0
    build: str | None = None
    max_overhang: float | None = None

    def __post_init__(self):
        for name in ("min_feature", "min_thickness"):
            if not (np.isfinite(getattr(self, name)) and getattr(self, name) >= 0):
                raise ModelError(f"Process: {name} must be a size in mm, 0 or more, "
                                 f"not {getattr(self, name)!r}")
        if self.build is not None:
            _axis(self.build)
        if self.max_overhang is not None:
            if self.build is None:
                raise ModelError("Process: max_overhang needs the build direction, such as build='+z'")
            if not 0 < self.max_overhang < 90:
                raise ModelError("Process: max_overhang is an angle from the vertical between 0 and 90 "
                                 f"degrees, not {self.max_overhang!r}")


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
    conditions: list = field(default_factory=list)   # as Study.conditions, beside the interfaces' own
    physics: list = field(default_factory=list)      # as Study.physics
    min_buckling_factor: float = 1.0                 # as Study.min_buckling_factor
    contacts: list = field(default_factory=list)     # as Study.contacts, beside the interfaces' own
    #: What each required mount must carry at least, over its force in a group
    #: of equally stiff ones (``joints.MountShare``); 0 asks for nothing.
    mount_share: float = 0.25

    def __post_init__(self):
        check_min_buckling_factor(self)
        if not 0 <= self.mount_share < 1:
            raise ModelError(f"Part {self.name!r}: mount_share is a fraction of an even share, 0 to 1, "
                             f"not {self.mount_share!r}")
        self._check_build()
        self._check_preloads()

    def _check_build(self):
        """The layers of a printed material lie across the build direction."""
        build, m = self.process.build, self.material
        if build is not None and isinstance(m, OrthotropicMaterial) and m.axes[2] != build[1]:
            raise ModelError(
                f"Part {self.name!r} is printed along {build} (Process.build), but {m.name} has its "
                f"layers across {m.axes[2]}: orient it to match, material.oriented(raster=..., "
                f"build={build[1]!r}), or change Process.build")

    def _check_preloads(self):
        """No bolt is tightened so far that it crushes the part."""
        from .joints import refuse_crushing
        if type(self.material).strength_measure is ElasticMaterial.strength_measure:
            return                       # a material of your own that states no strength
        for i in self.interfaces:
            if isinstance(i, BoltHole):
                refuse_crushing(i, self.material)

    def solids(self) -> list[Shape]:
        return [s for i in self.interfaces if (s := i.solid()) is not None]

    def voids(self) -> list[Shape]:
        """What must stay empty: the interfaces' voids, and the obstacles
        that reach into the domain."""
        lo, hi = np.array(self.domain.lo), np.array(self.domain.hi)
        x = np.stack(np.meshgrid(*[np.linspace(a, b, 25) for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
        return [s for i in self.interfaces if (s := i.void()) is not None] + [
            c.obstacle for c in self.all_contacts()
            if c.of is None and c.obstacle.evaluate(x).min() < -1e-6 * np.ptp([lo, hi], 0).max()]

    def mounts(self) -> list:
        """The interfaces that hold the part by a face or a thread.  A bolt
        that holds it by its pull on a ``Contact`` is none: what it carries is
        mostly its own preload."""
        return [i for i in self.interfaces if isinstance(i, (BoltHole, HeatSetInsert)) and i.fixed
                and not getattr(i, "contact", False)]

    def mount_constraints(self) -> list:
        """``MountShare(...) >= mount_share`` of every required mount, if there
        are two or more to share the load (theory manual §9.1)."""
        from .joints import MountShare, mount_forces
        mounts = self.mounts()
        if len(mounts) < 2 or not self.mount_share:
            return []
        loads = [(ld.case, ld.total if hasattr(ld, "total") else ld.force, getattr(ld, "moment", (0.0, 0.0, 0.0)),
                  getattr(ld, "point", i.at)) for i in self.interfaces if hasattr(i, "at") for ld in i.loads()]
        even = mount_forces(np.array([m.at for m in mounts]), loads)
        # A case that loads the group little says nothing of it.  One that by
        # statics would leave a mount idle asks half an average force of it.
        most = max((e.mean() for e in even.values()), default=0.0)
        even = {c: np.maximum(e, 0.5 * e.mean()) for c, e in even.items() if e.mean() > 0.1 * most}
        out = []
        for k, m in enumerate(mounts):
            mine = {c: float(e[k]) for c, e in even.items()}
            if m.required and mine:
                where = Region(m.name, G.union(*[s.region.selector for s in m.supports()]))
                out.append(MountShare(where, mine, name=f"share[{m.name}]") >= self.mount_share)
        return out

    def all_contacts(self) -> list:
        return [c for i in self.interfaces for c in i.contacts()] + list(self.contacts)

    def to_study(self, geometry: Shape | None = None) -> Study:
        """The analysis problem.  ``geometry`` defaults to the design space;
        pass a generated shape to re-analyse it like any parametric design."""
        self._check_build()          # a material changed since
        if geometry is None:
            geometry = self.envelope or G.box_between(self.domain.lo, self.domain.hi)
        return Study(
            geometry=geometry, material=self.material, domain=self.domain,
            supports=[s for i in self.interfaces for s in i.supports()],
            loads=[ld for i in self.interfaces for ld in i.loads()],
            objective=self.objective, constraints=list(self.constraints),
            settings=self.settings, name=self.name, monitor=list(self.monitor),
            inclusions=[c for i in self.interfaces for c in i.inclusions()],
            conditions=[c for i in self.interfaces for c in i.conditions()] + list(self.conditions),
            physics=list(self.physics), min_buckling_factor=self.min_buckling_factor,
            contacts=self.all_contacts())
