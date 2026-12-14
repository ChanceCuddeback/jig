"""A rocket nozzle's contour from what it must do (theory manual §3.12).

``NozzleContour.for_thrust`` turns a gas, the chamber's pressure and
temperature, the pressure outside and a thrust into a bore: the throat and the
exit by isentropic flow, the chamber by its characteristic length, and with
``bell`` the diverging wall of most thrust from the supersonic flow
(``moc.py``).  No optimizer is involved.  Every dimension may then be replaced by a ``Param``::

    c = jig.NozzleContour.for_thrust(500.0, gas, 2.0, 2900.0, characteristic_length=1000.0)
    c = dataclasses.replace(c, throat_radius=jig.Param("throat", c.throat_radius, bounds=(7.0, 8.2)))
    bore = c.points(exit_at=120.0)                  # (x, radius) corners

and ``jig.Thrust`` tells the optimizer what the changed contour delivers.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, fields, replace

import numpy as np

from ..errors import ModelError
from ..expr import Expr, Node, sqrt, value_of
from .moc import optimum_bell
from .nozzle import Gas, KELVIN, area_ratio, mach_at_pressure, static_pressure_ratio, thrust

ARC = 6         # straight pieces per arc
BELL = 12       # and in a bell


DIMENSIONS = ("throat_radius", "exit_radius", "length", "chamber_radius", "chamber_length")


def _cone_length(expansion: float, angle: float, arc: float) -> float:
    """From the throat to the exit of a cone at ``angle`` (radians), over the
    throat's radius."""
    rise = np.sqrt(expansion) - 1 - arc * (1 - np.cos(angle))
    if rise <= 0:
        raise ModelError(f"an expansion of {expansion:.3g} ends within the throat's arc at a "
                         f"{np.degrees(angle):g} degree half angle; use a smaller angle or downstream_arc")
    return arc * np.sin(angle) + rise / np.tan(angle)


def _bell(expansion: float, fraction: float, gamma: float, shape: dict, cls) -> dict:
    """The fields of a ``NozzleContour`` that hold the bell, and its exit's
    angle."""
    up, down = (shape.get(k, getattr(cls, k)) for k in ("upstream_arc", "downstream_arc"))
    cone = _cone_length(expansion, np.radians(15.0), down)
    if not 0.3 <= fraction <= 2:
        raise ModelError(f"bell is the length over that of a 15 degree cone, such as 0.8, not {fraction:g}")
    b = optimum_bell(float(expansion), float(fraction * cone), float(gamma), float(up), float(down))
    along, rise = ((b.wall - b.wall[0]) / (b.wall[-1] - b.wall[0])).T
    at = np.linspace(0, 1, BELL + 1)[1:] ** 1.3
    simple = float(thrust(1.0, expansion, np.radians(b.end), gamma, 1.0, 0.0))
    return {"bell": tuple(zip(map(float, at), map(float, np.interp(at, along, rise)))),
            "bell_angle": b.start, "flow_factor": b.from_walls / simple, "exit_angle": b.end}


@dataclass(eq=False)
class NozzleContour(Node):
    """The inside of a thrust chamber: a cylinder, an arc, a cone, the
    throat's two arcs, and a diverging cone or bell.  Radii and lengths in mm, each a
    number or an expression of ``Param``s; angles in degrees, numbers.

    ``length``: from the throat to the exit.  ``chamber_length``: of the cylinder.

    The diverging cone starts tangent to the throat's arc and ends at
    ``exit_radius``, so its angle follows from the two.  A bell instead starts
    where the arc has turned by ``bell_angle`` and follows ``bell``: points
    (along, up) as fractions of the way from there to the exit, as
    ``for_thrust`` computes them.  It stretches with the dimensions, which
    near the ones it was made for costs no thrust to first order.
    ``flow_factor``: its thrust in vacuum from the flow field over that of
    (3.17); give it to ``Thrust``.

    The arcs' radii, over the throat's: ``chamber_arc`` where the cylinder
    ends, ``upstream_arc`` and ``downstream_arc`` at the throat; 1.5 and 0.382
    are the customary ones (Huzel & Huang 1992)."""

    throat_radius: Expr | float
    exit_radius: Expr | float
    length: Expr | float
    chamber_radius: Expr | float
    chamber_length: Expr | float
    converging_angle: float = 30.0
    chamber_arc: float = 1.0
    upstream_arc: float = 1.5
    downstream_arc: float = 0.382
    bell: tuple = ()
    bell_angle: float = 0.0
    flow_factor: float = 1.0

    _tuple_fields = ("bell",)

    def __post_init__(self):
        if not (0 < self.converging_angle < 90 and min(self.chamber_arc, self.upstream_arc, self.downstream_arc) > 0):
            raise ModelError("NozzleContour: converging_angle must be between 0 and 90 degrees and the "
                             "arcs' radii positive")
        # The least cone is at a corner of the parameters' box: it is linear in
        # the dimensions, and so in their parameters, unless you write otherwise.
        boxes = [[(p.name, v) for v in {p.value, *(p.bounds or ())}] for p in self.params()]
        for corner in itertools.product(*boxes):
            self._check(dict(corner))

    def _check(self, values: dict) -> None:
        where = "" if not values else " at " + ", ".join(f"{k} = {v:g}" for k, v in values.items())
        d = {k: value_of(getattr(self, k), values) for k in DIMENSIONS}
        Rt, Re, Rc = d["throat_radius"], d["exit_radius"], d["chamber_radius"]
        if min(Rt, d["length"]) <= 0 or d["chamber_length"] < 0:
            raise ModelError(f"NozzleContour: the throat and the lengths must be positive{where}")
        if Re <= Rt:
            raise ModelError(f"NozzleContour: the exit ({Re:.4g} mm) must be wider than the throat "
                             f"({Rt:.4g} mm){where}")
        if d["length"] <= self.downstream_arc * Rt:
            raise ModelError(f"NozzleContour: {d['length']:.4g} mm from throat to exit is too short for the "
                             f"throat's arc{where}")
        if self.bell and Re <= self.downstream_arc * Rt * (1 - np.cos(np.radians(self.bell_angle))) + Rt:
            raise ModelError(f"NozzleContour: the bell starts wider than the exit, {Re:.4g} mm{where}")
        arcs = (1 - np.cos(np.radians(self.converging_angle))) * (self.chamber_arc + self.upstream_arc) * Rt
        if Rc - Rt < arcs:
            raise ModelError(f"NozzleContour: the converging arcs need {arcs:.3g} mm between the throat's and "
                             f"the chamber's radius, and there are {Rc - Rt:.3g}{where}; widen the chamber, "
                             "or reduce chamber_arc, upstream_arc or converging_angle")

    # -- sizing ----------------------------------------------------------------
    @classmethod
    def for_thrust(cls, force: float, gas: Gas, chamber_pressure: float, chamber_temperature: float,
                   ambient: float = 0.101325, *, characteristic_length: float, contraction: float = 8.0,
                   expansion: float | None = None, half_angle: float = 15.0, bell: float | None = None,
                   **shape) -> "NozzleContour":
        """The contour that gives ``force`` (N) at ``ambient`` (MPa), from
        ``chamber_pressure`` (MPa) and ``chamber_temperature`` (deg C).

        ``expansion``: exit over throat area.  By default the gas leaves at
        the ambient pressure, which gives the most thrust for the gas burnt;
        in vacuum there is no such exit, and you must give one.

        The diverging part is a cone of ``half_angle`` degrees, or with
        ``bell`` the contour of most thrust (Rao 1958) in that fraction of the
        length of a 15 degree cone; 0.8 is customary.  A bell pays at large
        expansions.  At an area ratio of 14 one of 0.8 gives 1.0% more thrust
        than the 15 degree cone; at 4.7 it gives 0.5% less, and 0.4% more than
        the cone of its own length.

        ``characteristic_length`` (mm): the chamber's volume up to the throat
        over the throat's area.  Combustion decides it, which jig does not
        model, so take it from experience with your propellants.
        ``contraction``: chamber over throat area.  ``shape``: the fields of
        ``NozzleContour`` that set angles and arcs."""
        if not (force > 0 and chamber_pressure > 0 and chamber_temperature > -KELVIN and ambient >= 0
                and characteristic_length > 0 and contraction > 1 and 0 < half_angle < 60):
            raise ModelError("NozzleContour.for_thrust: force, pressure and characteristic_length must be "
                             "positive, contraction above 1 and half_angle between 0 and 60 degrees")
        choked = static_pressure_ratio(1.0, gas.gamma) * chamber_pressure
        if ambient >= choked:
            raise ModelError(f"{chamber_pressure:g} MPa in the chamber does not choke the nozzle against "
                             f"{ambient:g} MPa outside; it takes {ambient * chamber_pressure / choked:.3g} MPa")
        if expansion is None:
            if ambient == 0:
                raise ModelError("NozzleContour.for_thrust: in vacuum a larger exit always gives more "
                                 "thrust; give the expansion ratio")
            expansion = float(area_ratio(mach_at_pressure(ambient / chamber_pressure, gas.gamma), gas.gamma))
        if not expansion > 1:
            raise ModelError("NozzleContour.for_thrust: expansion must be above 1")
        curve = {}
        if bell is not None:
            curve, half_angle = _bell(expansion, bell, gas.gamma, shape, cls), 15.0
        angle = curve.pop("exit_angle", half_angle)
        vacuum = float(thrust(1.0, expansion, np.radians(angle), gas.gamma, chamber_pressure, 0.0))
        per_area = curve.get("flow_factor", 1.0) * vacuum - ambient * expansion
        if per_area <= 0:
            raise ModelError(f"an expansion of {expansion:g} gives no thrust against {ambient:g} MPa")
        throat = np.sqrt(force / per_area / np.pi)
        exit_, a = throat * np.sqrt(expansion), np.radians(half_angle)
        length = throat * _cone_length(expansion, a, shape.get("downstream_arc", cls.downstream_arc))
        c = cls(float(throat), float(exit_), float(length * (1.0 if bell is None else bell)),
                float(throat * np.sqrt(contraction)), 0.0, **shape, **curve)
        volume = characteristic_length * np.pi * throat ** 2
        left = volume - c.chamber_volume()
        if left < 0:
            raise ModelError(f"the converging part alone holds {c.chamber_volume() / np.pi / throat ** 2:.3g} mm of "
                             "characteristic length, more than asked for; reduce contraction")
        return replace(c, chamber_length=float(left / (np.pi * c.chamber_radius ** 2)))

    # -- the curve ----------------------------------------------------------------
    def points(self, exit_at: float = 0.0) -> list[tuple[Expr, Expr]]:
        """The contour's corners ``(x, radius)`` from the injector's face to
        the exit, with the exit at ``x = exit_at`` (mm): for ``Revolve``
        profiles and ``Sweep`` paths.  Arcs are cut into straight pieces."""
        Rt, L = self.throat_radius, self.length
        throat = exit_at - L
        b = np.radians(self.converging_angle)
        up, start = self.upstream_arc * Rt, self.chamber_arc * Rt
        turn = np.linspace(0.0, b, ARC + 1)
        rise = [(throat - up * float(np.sin(t)), Rt + up * float(1 - np.cos(t))) for t in turn]     # throat to cone
        x1, r1 = rise[-1]
        # the cylinder's arc, tangent to the cone
        r2 = self.chamber_radius - start * float(1 - np.cos(b))
        x2 = x1 - (r2 - r1) / float(np.tan(b))
        edge = x2 - start * float(np.sin(b))                                # where the cylinder ends
        top = [(edge + start * float(np.sin(t)), self.chamber_radius - start * float(1 - np.cos(t))) for t in turn]
        sin, cos = self._turn()
        down, half = self.downstream_arc * Rt, sin / (1 + cos)              # tan(angle / 2)
        fall = []
        for k in range(1, ARC + 1):
            u = half * (k / ARC)
            fall.append((throat + down * 2 * u / (1 + u * u), Rt + down * 2 * u * u / (1 + u * u)))
        if self.bell:
            (xn, rn), L, Re = fall[-1], throat + L, self.exit_radius
            fall += [(xn + (L - xn) * float(s), rn + (Re - rn) * float(u)) for s, u in self.bell[:-1]]
        inlet = [(edge - self.chamber_length, self.chamber_radius)]
        line = [*inlet, *top, *reversed(rise), *fall, (exit_at, self.exit_radius)]
        return line[1:] if isinstance(self.chamber_length, (int, float)) and self.chamber_length == 0 else line

    def _turn(self):
        """Sine and cosine of the angle the throat's arc turns by: the
        bell's, or that of the cone tangent to the arc that ends at the exit."""
        if self.bell:
            return float(np.sin(np.radians(self.bell_angle))), float(np.cos(np.radians(self.bell_angle)))
        r, L = self.downstream_arc * self.throat_radius, self.length
        D = self.exit_radius - self.throat_radius - r
        square = L * L + D * D
        root = sqrt(square - r * r)
        return (L * r + D * root) / square, (L * root - D * r) / square

    def nominal(self, values: dict | None = None) -> "NozzleContour":
        """The contour with numbers for its Params: their present values, or
        ``values`` by name.  Regions and coolant paths, which do not follow the
        design, are drawn from it."""
        return replace(self, **{k: value_of(getattr(self, k), values) for k in DIMENSIONS})

    # -- what it amounts to -----------------------------------------------------------
    @property
    def exit_angle(self) -> float:
        """The wall's angle to the axis at the exit, degrees, at the Params'
        present values."""
        (x0, r0), (x1, r1) = [[value_of(v) for v in p] for p in self.points()[-2:]]
        return float(np.degrees(np.arctan2(r1 - r0, x1 - x0)))

    @property
    def expansion(self) -> float:
        """Exit over throat area, at the Params' present values."""
        return (value_of(self.exit_radius) / value_of(self.throat_radius)) ** 2

    @property
    def throat_curvature(self) -> float:
        """Mean radius of the throat's two arcs (mm), for ``NozzleHeat``."""
        return 0.5 * (self.upstream_arc + self.downstream_arc) * value_of(self.throat_radius)

    def chamber_volume(self) -> float:
        """From the injector's face to the throat, mm^3."""
        line = self.nominal().points(exit_at=value_of(self.length))         # the throat at x = 0
        x, r = np.array([[value_of(v) for v in p] for p in line]).T
        x, r = x[x <= 1e-9], r[x <= 1e-9]
        return float(np.pi / 3 * np.sum(np.diff(x) * (r[1:] ** 2 + r[1:] * r[:-1] + r[:-1] ** 2)))
