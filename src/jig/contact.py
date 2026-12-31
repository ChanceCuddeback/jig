"""Contact: a part's surface against something that can push it but not pull
it (theory manual §3.10): a rigid shape, or another elastic ``Body`` (§3.11).

    wall = jig.Contact("wall", G.box_between((-10, -50, -50), (0, 50, 50)), friction=0.3)
    study = jig.Study(..., contacts=[wall])

``against`` is any ``Shape``: a wall, a pin in the part's hole, a groove, a
ball.  Where the part's surface meets it, it presses back, holds by friction
up to ``friction`` times the pressure, and lets go where the part would pull
away.  Nothing else about the part or the obstacle is assumed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .bodies import Body
from .errors import ModelError
from .expr import Node
from .geometry import Shape
from .responses import Response, _case_label


@dataclass(eq=False)
class Contact(Node):
    """The part's surface against ``against``: a rigid ``Shape``, or a
    ``Body``, which gives as the part does and is pushed back.

    * ``friction``: Coulomb's coefficient; 0 lets the part slide freely.
    * ``within``: only the part's surface inside this shape can touch;
      default all of it that lies near the obstacle.
    * ``reach``: how far from the obstacle (mm) a surface is still looked at,
      default one element.  Give more if the part closes a wider gap.
    * ``stiffness``: the obstacle's own, as a bed of springs, MPa per mm.
      Default rigid.

    The part and the obstacle are drawn where they are before anything is
    loaded: a gap between them has to close first, and an overlap is an
    interference fit.  Displacements are small, so a surface keeps the
    obstacle's normal it starts with.  Each load case is applied in one step:
    friction depends on the path of the load, and this is the straight one.

    A preloaded ``Spring`` (a bolt) is tightened before the loads come on.

    * ``of``: the ``Body`` whose surface it is, instead of the part's: one
      that rests on a floor, or two of them against each other."""

    name: str
    against: Shape | Body
    friction: float = 0.0
    within: Shape | None = None
    reach: float | None = None
    stiffness: float | None = None
    of: Body | None = None

    def __post_init__(self):
        if self.of is not None and isinstance(self.against, Body) and self.of.name == self.against.name:
            raise ModelError(f"Contact {self.name!r}: a body cannot touch itself")
        if not (np.isfinite(self.friction) and self.friction >= 0):
            raise ModelError(f"Contact {self.name!r}: friction must be 0 or more, not {self.friction}")
        for f in ("reach", "stiffness"):
            v = getattr(self, f)
            if v is not None and not (np.isfinite(v) and v > 0):
                raise ModelError(f"Contact {self.name!r}: {f} must be positive, not {v}")

    @property
    def obstacle(self) -> Shape:
        """The shape it is against."""
        return self.against.shape if isinstance(self.against, Body) else self.against

    def gap(self, x: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
        """The obstacle's distance (n,) from points ``x`` (n, 3), and its
        outward unit normal there (n, 3)."""
        g = np.empty((len(x), 3))
        for i in range(3):
            d = np.zeros(3)
            d[i] = step
            g[:, i] = self.obstacle.evaluate(x + d) - self.obstacle.evaluate(x - d)
        return self.obstacle.evaluate(x), g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-300)


class ContactResponse(Response):
    """Base: something read off one ``Contact``, named by ``contact``, in one
    load case."""

    reads: ClassVar[tuple] = ("displacement",)
    one_case: ClassVar[bool] = True

    def read(self, pressure, shear, area) -> float:
        """From the points' ``pressure`` (MPa), ``shear`` (P, 3) and ``area`` (mm^2)."""
        raise NotImplementedError

    def index(self, names: list) -> int:
        """Which of the study's contacts ``names`` it reads."""
        if self.contact not in names:
            raise ModelError(f"{self.label}: the study has no contact {self.contact!r}; it has {names}")
        return names.index(self.contact)

    def check_body_fitted(self, mm) -> float:
        el = mm.solvers["displacement"]
        here = el.points.which == self.index([c.name for c in mm.study.contacts])
        found = el.found[mm.case_rows(self)[0]]
        return self.read(found.pressure[here], found.shear[here], el.points.area[here])


@dataclass(eq=False)
class ContactForce(ContactResponse):
    """The force (N) that presses the part and the obstacle of ``contact``
    together: the pressure over the area that touches."""

    unit: ClassVar[str] = "N"
    contact: str = ""
    name: str = ""
    case: str = ""

    def __post_init__(self):
        self.name = self.name or _case_label(self, f"contact_force[{self.contact}]")

    def read(self, pressure, shear, area):
        return float(pressure @ area)


@dataclass(eq=False)
class ContactPressure(ContactResponse):
    """The highest pressure (MPa) between the part and the obstacle of
    ``contact``.  At a sharp edge it grows without end as the mesh is refined,
    as a stress does."""

    unit: ClassVar[str] = "MPa"
    contact: str = ""
    name: str = ""
    case: str = ""

    def __post_init__(self):
        self.name = self.name or _case_label(self, f"contact_pressure[{self.contact}]")

    def read(self, pressure, shear, area):
        return float(pressure.max(initial=0.0))
