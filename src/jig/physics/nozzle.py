"""Gas in a rocket nozzle, from the nozzle's contour (theory manual §3.11).

The flow is one-dimensional, isentropic and choked: the open area at each
station along the axis, read off the shape's ``fill``, over the smallest one,
the throat's, gives the Mach number, and that gives pressure and temperature.
On the part's surface it acts through two conditions:

* ``NozzleHeat``: the film of the hot gas, by Bartz's or a pipe-flow
  correlation;
* ``NozzlePressure``: the static pressure on the wall.

``Thrust`` reads what the nozzle delivers.  So the contour can be designed, and
the throat is wherever it is narrowest.  The body-fitted check has the same
flow on sections of the exact shape (``tet_flow.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..errors import ModelError
from ..expr import Node
from ..responses import Region, Response
from .correlations import with_derivatives
from .surface import SurfaceField, SurfaceFilm, SurfaceMeasure, SurfacePressure, region_mask

KELVIN = 273.15
GAS_CONSTANT = 8314.46     # J/(kmol K)


@dataclass(eq=False)
class Gas(Node):
    """Combustion gas with constant properties: ``gamma``, ``molar_mass``
    (kg/kmol), and at the chamber temperature ``viscosity`` (Pa s) and
    ``prandtl``.  ``viscosity_exponent``: viscosity goes as T to this power."""

    name: str
    gamma: float
    molar_mass: float
    viscosity: float
    prandtl: float
    viscosity_exponent: float = 0.6

    def __post_init__(self):
        if not (self.gamma > 1 and min(self.molar_mass, self.viscosity, self.prandtl) > 0):
            raise ModelError(f"{self.name}: gamma must be above 1 and the other properties positive")

    @property
    def specific_heat(self) -> float:
        """J/(kg K)."""
        return self.gamma / (self.gamma - 1) * GAS_CONSTANT / self.molar_mass

    def characteristic_velocity(self, T0: float) -> float:
        """c* (m/s) at stagnation temperature ``T0`` (K)."""
        g = self.gamma
        return float(np.sqrt(GAS_CONSTANT / self.molar_mass * T0 / g)
                     * ((g + 1) / 2) ** ((g + 1) / (2 * (g - 1))))


@dataclass(eq=False)
class Nozzle(Node):
    """Chamber conditions and where the nozzle is.

    ``region``: encloses the bore and the wall surface around it, from the
    first station of the chamber to the exit, and no other cavity.  ``axis``:
    the direction of flow along the grid, ``"x"`` or ``"-x"`` and so on.
    ``chamber_pressure`` in MPa and ``chamber_temperature`` in deg C are the
    stagnation values.  ``sector``: the part of the full circle that the study
    models, 1/2 for a domain cut through the axis (a study's ``symmetry`` is
    accounted for by itself)."""

    region: Region
    gas: Gas
    chamber_pressure: float
    chamber_temperature: float
    axis: str = "x"
    sector: float = 1.0

    def __post_init__(self):
        if self.axis.lstrip("-") not in ("x", "y", "z"):
            raise ModelError(f"Nozzle: axis must be 'x', '-x', 'y', ..., not {self.axis!r}")
        if not (self.chamber_pressure > 0 and self.chamber_temperature > -KELVIN and 0 < self.sector <= 1):
            raise ModelError("Nozzle: chamber_pressure must be positive, the temperature above absolute "
                             "zero, and sector in (0, 1]")

    @property
    def T0(self) -> float:
        """Stagnation temperature, K."""
        return self.chamber_temperature + KELVIN


# ---------------------------------------------------------------------------
# Isentropic flow
# ---------------------------------------------------------------------------

def area_ratio(M, gamma):
    """A/A* of isentropic flow at Mach number ``M``."""
    e = (gamma + 1) / (2 * (gamma - 1))
    return (2 / (gamma + 1) * (1 + (gamma - 1) / 2 * M ** 2)) ** e / M


def mach_number(ratio: np.ndarray, gamma: float, supersonic: np.ndarray) -> np.ndarray:
    """The Mach number at each area ratio >= 1, on the branch asked for, by
    bisection in log M."""
    ratio = np.asarray(ratio, float)
    lo = np.where(supersonic, 0.0, np.log(1e-6))
    hi = np.where(supersonic, np.log(1e3), 0.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        low = (area_ratio(np.exp(mid), gamma) < ratio) == supersonic      # M is too small
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return np.exp(0.5 * (lo + hi))


def static_pressure_ratio(M, gamma):
    """p / p0."""
    return (1 + (gamma - 1) / 2 * M ** 2) ** (-gamma / (gamma - 1))


def mach_at_pressure(ratio, gamma):
    """The Mach number where p / p0 is ``ratio``."""
    return np.sqrt(2 / (gamma - 1) * (ratio ** (-(gamma - 1) / gamma) - 1))


def thrust(throat, ratio, angle, gamma, p0, ambient):
    """Thrust (N) of a choked nozzle: throat area ``throat`` (mm^2), exit over
    throat area ``ratio``, the wall's ``angle`` (radians) to the axis at the
    exit, pressures in MPa.  Theory (3.17)."""
    M = mach_number(ratio, gamma, np.ones(np.shape(ratio), bool))
    return _thrust(throat, ratio, M, angle, gamma, p0, ambient)


def _thrust(throat, ratio, M, angle, gamma, p0, ambient):
    p = static_pressure_ratio(M, gamma)
    speed = np.sqrt(2 * gamma ** 2 / (gamma - 1) * (2 / (gamma + 1)) ** ((gamma + 1) / (gamma - 1))
                    * (1 - p ** ((gamma - 1) / gamma)))           # exit momentum over p0 A_t
    return throat * (0.5 * (1 + np.cos(angle)) * p0 * speed + (p0 * p - ambient) * ratio)


def adiabatic_wall_ratio(M, gas: Gas):
    """T_aw / T0 with the turbulent recovery factor Pr^(1/3)."""
    k = (gas.gamma - 1) / 2 * M ** 2
    return (1 + gas.prandtl ** (1 / 3) * k) / (1 + k)


def bartz(M, ratio, throat, gas: Gas, p0: float, T0: float, wall: float, curvature: float):
    """Bartz's (1957) film coefficient, W/(m^2 K), at Mach ``M`` and area
    ratio ``ratio`` of a nozzle with throat diameter ``throat`` (mm), throat
    radius of curvature ``curvature`` (mm), ``p0`` in MPa, ``T0`` and the wall
    temperature ``wall`` in K."""
    D, w = 1e-3 * throat, gas.viscosity_exponent
    k = 1 + (gas.gamma - 1) / 2 * M ** 2
    sigma = (0.5 * wall / T0 * k + 0.5) ** -(0.8 - w / 5) * k ** -(w / 5)
    return (0.026 / D ** 0.2 * gas.viscosity ** 0.2 * gas.specific_heat / gas.prandtl ** 0.6
            * (1e6 * p0 / gas.characteristic_velocity(T0)) ** 0.8
            * (throat / curvature) ** 0.1 * ratio ** -0.9 * sigma)


def pipe_flow(M, ratio, throat, gas: Gas, p0: float, T0: float, wall: float, curvature: float):
    """St Pr^0.6 = 0.023 Re_D^-0.2 with the free stream's static properties,
    W/(m^2 K); ``wall`` and ``curvature`` do not enter."""
    G = 1e6 * p0 / gas.characteristic_velocity(T0) / ratio                # kg/(m^2 s)
    mu = gas.viscosity * (1 + (gas.gamma - 1) / 2 * M ** 2) ** -gas.viscosity_exponent
    Re = G * 1e-3 * throat * ratio ** 0.5 / mu
    return 0.023 * Re ** -0.2 * gas.prandtl ** -0.6 * G * gas.specific_heat


CORRELATIONS = {"bartz": bartz, "pipe": pipe_flow}


# ---------------------------------------------------------------------------
# On the grid
# ---------------------------------------------------------------------------

class Stations:
    """A nozzle's flow at stations ``w`` mm apart along its axis, at the
    positions ``at``, in rising order.  ``set_areas`` sets it."""

    nozzle: Nozzle
    at: np.ndarray
    w: float

    @property
    def downstream(self) -> int:
        return -1 if self.nozzle.axis.startswith("-") else 1

    def set_areas(self, A: np.ndarray) -> None:
        """Throat and Mach number from the open area at every station."""
        t = int(np.argmin(A))
        if A[t] < self.w ** 2:
            raise ModelError(f"the nozzle is closed at {self.at[t]:.4g} mm along its axis; its region "
                             "must hold the open bore only, not the closed end of a chamber")
        self.A, self.t, g = A, t, self.nozzle.gas.gamma
        self.ratio = A / A[t]
        past = (np.arange(len(A)) - t) * self.downstream > 0
        M = mach_number(self.ratio, g, past)
        M[t] = 1.0
        self.M = M
        with np.errstate(divide="ignore", invalid="ignore"):
            self.dM = M / self.ratio * (1 + (g - 1) / 2 * M ** 2) / (M ** 2 - 1)      # dM/d(ratio)
        self.dM[self.ratio <= 1.0] = 0.0
        self.throat = 2 * np.sqrt(A[t] / np.pi)


class NozzleFlow(Stations):
    """The nozzle on the sub-cells: one station per layer of them along the axis."""

    def __init__(self, nozzle: Nozzle, disc, measure):
        self.nozzle, self.measure, self.disc, self.w = nozzle, measure, disc, measure.w
        self.mask = region_mask(disc, nozzle.region)
        a = "xyz".index(nozzle.axis[-1])
        if disc.symmetry_axis == a:
            raise ModelError("a symmetry plane cannot lie across a nozzle's axis")
        self.layer = measure.index[..., a]                        # (Ne, Q)
        n = measure.shape[a]
        self.share = nozzle.sector * (1.0 if disc.symmetry_axis is None else 0.5)
        self.used = np.flatnonzero(np.bincount(self.layer[self.mask], minlength=n))
        self.at = disc.grid.origin[a] + (self.used + 0.5) * measure.w             # mm along the axis
        row = np.full(n, -1)
        row[self.used] = np.arange(len(self.used))
        self.row = row[self.layer]

    def flow(self, fill: np.ndarray) -> None:
        """Area, throat and Mach number at every station, read off ``fill``."""
        open_ = 1.0 - self.measure.solid(fill)
        k = self.measure.w ** 2 / self.share
        self.set_areas(k * np.bincount(self.row[self.mask], open_[self.mask], minlength=len(self.used)))

    def spread(self, per_station: np.ndarray) -> np.ndarray:
        """A station's value at its sub-cells in the region, (Ne, Q)."""
        return np.where(self.mask, per_station[self.row], 0.0)

    def gather(self, per_cell: np.ndarray) -> np.ndarray:
        return np.bincount(self.row[self.mask], per_cell[self.mask], minlength=len(self.used))

    def pull(self, dM, dratio, dthroat: float) -> np.ndarray:
        """Partials with respect to each station's Mach number and area ratio
        and to the throat's diameter, carried back to ``fill``."""
        dratio = dratio + dM * self.dM
        dA = dratio / self.A[self.t]
        dA[self.t] += dthroat * self.throat / (2 * self.A[self.t]) - dratio @ self.ratio / self.A[self.t]
        return -self.measure.w ** 2 / self.share * self.spread(dA)


class _HeatField(SurfaceField):
    def __init__(self, c: "NozzleHeat", flow: Stations):
        self.c, self.flow = c, flow

    def film(self, wall: float):
        c, n = self.c, self.c.nozzle
        f = CORRELATIONS[c.correlation]
        return lambda M, ratio, throat: 1e-3 * c.factor * f(
            M, ratio, throat, n.gas, n.chamber_pressure, n.T0, wall, c.throat_curvature)

    def stations(self) -> tuple:
        """The film coefficient and the adiabatic wall temperature (deg C)
        at the stations, from the flow that is set."""
        fl, n = self.flow, self.c.nozzle
        throat = np.full(len(fl.M), fl.throat)
        self.h, self.dh = with_derivatives(self.film(self.c.wall_temperature + KELVIN), fl.M, fl.ratio, throat)
        r, (self.dT,) = with_derivatives(lambda M: n.T0 * adiabatic_wall_ratio(M, n.gas), fl.M)
        return self.h, r - KELVIN

    def values(self, fill):
        self.flow.flow(fill)
        return tuple(self.flow.spread(v) for v in self.stations())

    def at(self, x):
        return tuple(self.flow.at_points(v, x) for v in self.stations())

    def vjp(self, fill, grads):
        gh, gT = (self.flow.gather(g) for g in grads)
        return self.flow.pull(gh * self.dh[0] + gT * self.dT, gh * self.dh[1], float(gh @ self.dh[2]))

    def warnings(self, wall):
        if self.c.correlation != "bartz":
            return []
        fl, found = self.flow, wall + KELVIN
        there = self.film(found)(fl.M, fl.ratio, fl.throat)
        off = (there / self.h - 1)[fl.t]
        if abs(off) < 0.05:
            return []
        return [f"NozzleHeat was given a wall at {self.c.wall_temperature:g} degC and the wall came out at "
                f"{wall:.0f} degC on average, where Bartz's coefficient is {100 * off:+.0f}%; set "
                "wall_temperature to it and run again"]


@dataclass(eq=False)
class NozzleHeat(SurfaceFilm):
    """Heat from the gas of a ``Nozzle`` into the wall around it.

    ``wall_temperature`` (deg C): the hot wall's, roughly; the coefficient
    depends on it weakly, and a run whose wall comes out elsewhere says so.
    ``throat_curvature`` (mm): the contour's radius of curvature at the
    throat.  ``factor`` multiplies the coefficient, for a measured correction.

    ``correlation``: ``"bartz"`` (1957), the usual one for sizing, is
    conservative: against the heat transfer Back, Massier & Gier (1965)
    measured in a cooled nozzle with heated air it read 21% to 116% high, 44%
    where the transfer was highest.  ``"pipe"``, fully developed pipe flow at
    the local free stream, read -10% to +78%, and 16% there (theory §13.1).
    Neither models radiation, film cooling, the
    boundary layer's history, or a shock."""

    nozzle: Nozzle
    wall_temperature: float
    throat_curvature: float
    correlation: str = "bartz"
    factor: float = 1.0

    physics: ClassVar[str] = "HeatConduction"

    def __post_init__(self):
        if self.correlation not in CORRELATIONS:
            raise ModelError(f"NozzleHeat: correlation is one of {sorted(CORRELATIONS)}, not {self.correlation!r}")
        if not (self.throat_curvature > 0 and self.factor > 0 and self.wall_temperature > -KELVIN):
            raise ModelError("NozzleHeat: throat_curvature and factor must be positive, and the wall's "
                             "temperature above absolute zero")

    @property
    def region(self) -> Region:
        return self.nozzle.region

    def coldest(self) -> float:
        """The adiabatic wall at infinite Mach number."""
        return self.nozzle.T0 * min(1.0, self.nozzle.gas.prandtl ** (1 / 3)) - KELVIN

    def surface_field(self, disc, measure):
        return _HeatField(self, NozzleFlow(self.nozzle, disc, measure))

    def on_mesh(self, mesh_model):
        from .tet_flow import MeshNozzle
        return _HeatField(self, MeshNozzle.of(mesh_model, self.nozzle))


class _PressureField(SurfaceField):
    def __init__(self, c: "NozzlePressure", flow: Stations):
        self.c, self.flow = c, flow

    def stations(self) -> np.ndarray:
        """The pressure on the wall over the ambient one, at the stations."""
        n = self.c.nozzle
        self.p, (self.dp,) = with_derivatives(
            lambda M: n.chamber_pressure * static_pressure_ratio(M, n.gas.gamma), self.flow.M)
        return self.p - self.c.ambient

    def values(self, fill):
        self.flow.flow(fill)
        return (self.flow.spread(self.stations()),)

    def at(self, x):
        return (self.flow.at_points(self.stations(), x),)

    def vjp(self, fill, grads):
        return self.flow.pull(self.flow.gather(grads[0]) * self.dp, np.zeros(len(self.p)), 0.0)

    def warnings(self, wall=None):
        out, c, g = [], self.c, self.c.nozzle.gas.gamma
        if c.ambient > c.nozzle.chamber_pressure * static_pressure_ratio(1.0, g):
            out.append(f"the nozzle is not choked at {c.nozzle.chamber_pressure:g} MPa against "
                       f"{c.ambient:g} MPa outside; its flow model assumes it is")
        elif self.p.min() < 0.4 * c.ambient:
            out.append(f"the gas expands to {self.p.min():.3g} MPa, below 0.4 of the {c.ambient:g} MPa "
                       "outside: the flow would separate from the wall (Summerfield's criterion)")
        return out


@dataclass(eq=False)
class NozzlePressure(SurfacePressure):
    """The static pressure of a ``Nozzle``'s gas on the wall around it, over
    the ``ambient`` pressure (MPa) outside the part."""

    nozzle: Nozzle
    ambient: float = 0.101325
    case: str = ""

    physics: ClassVar[str] = "SurfaceLoads"

    @property
    def region(self) -> Region:
        return self.nozzle.region

    def surface_field(self, disc, measure):
        return _PressureField(self, NozzleFlow(self.nozzle, disc, measure))

    def on_mesh(self, mesh_model):
        from .tet_flow import MeshNozzle
        return _PressureField(self, MeshNozzle.of(mesh_model, self.nozzle))


# ---------------------------------------------------------------------------
# What it delivers
# ---------------------------------------------------------------------------

@dataclass(eq=False)
class Thrust(Response):
    """Thrust (N) of a ``Nozzle`` against the ``ambient`` pressure (MPa), of
    the whole nozzle where the study models a part of it.

    The throat and the exit are read off the shape.  The exit is where the
    nozzle's region ends, or the domain if that ends first, so it must be the
    same plane for every design.  The wall's angle there gives the loss to
    divergence.  ``factor`` multiplies the thrust in vacuum: a bell's
    ``NozzleContour.flow_factor``, or a measured efficiency.  Friction, incomplete combustion, two-phase flow and separation
    are not modelled: the real thrust is lower (theory §3.12)."""

    unit: ClassVar[str] = "N"
    nozzle: Nozzle
    ambient: float = 0.101325
    factor: float = 1.0
    name: str = "thrust"

    def __post_init__(self):
        if self.ambient < 0 or self.factor <= 0:
            raise ModelError("Thrust: ambient must not be negative, and factor must be positive")

    def evaluate(self, view):
        disc, n = view.discretization, self.nozzle
        key = ("nozzle", id(n))
        if key not in disc._region_cache:
            disc._region_cache[key] = NozzleFlow(n, disc, SurfaceMeasure(disc))
        fl = disc._region_cache[key]
        fl.measure.check(view.fill)
        fl.flow(view.fill)
        F, dA = self._read(fl)
        return F, {"fill": -fl.w ** 2 / fl.share * fl.spread(dA)}, None

    def check_body_fitted(self, mesh_model):
        from .tet_flow import MeshNozzle
        return self._read(MeshNozzle.of(mesh_model, self.nozzle))[0]

    def _read(self, fl: Stations) -> tuple[float, np.ndarray]:
        """The thrust, and its partial with respect to each station's area."""
        n, A, t, w = self.nozzle, fl.A, fl.t, fl.w
        order = np.arange(len(A))[::fl.downstream]                 # from the chamber to the exit
        last = order[-1]
        # The exit's radius and slope: a line through the stations within half
        # an exit radius of it, and nearer to it than to the throat.  Which
        # stations those are is not differentiated; on a cone it makes no
        # difference.
        beyond = abs(int(last) - t)                                # stations past the throat
        count = min(int(round(0.5 * np.sqrt(A[last] / np.pi) / w)), beyond // 2)
        if count < 2:
            raise ModelError(f"{self.label}: {beyond} stations of {w:.3g} mm lie between the throat and the "
                             "exit, and it takes 4; refine the grid, or let the nozzle's region reach "
                             "from the chamber to the exit")
        near = order[-count:]
        r = np.sqrt(A[near] / np.pi)
        x = (np.arange(count) - (count - 0.5)) * w                 # mm from the exit plane
        weights = np.linalg.pinv(np.stack([np.ones(count), x], 1))
        (a0, b0), g, p0 = weights @ r, n.gas.gamma, n.chamber_pressure

        def force(At, radius, slope):
            ratio = np.pi * radius ** 2 / At
            M0 = mach_number(np.real(ratio), g, np.array(True))
            # M carries its derivative by (3.15), which the bisection loses.
            dM = M0 / np.real(ratio) * (1 + (g - 1) / 2 * M0 ** 2) / (M0 ** 2 - 1)
            M = M0 + dM * (ratio - np.real(ratio))
            return self.factor * _thrust(At, ratio, M, np.arctan(slope), g, p0, 0.0) - self.ambient * At * ratio

        if np.pi * a0 ** 2 <= A[t]:
            raise ModelError(f"{self.label}: the nozzle does not widen between its throat and its exit")
        F, (dAt, da, db) = with_derivatives(force, A[t], a0, b0)
        dA = np.zeros(len(A))
        dA[near] = (da * weights[0] + db * weights[1]) / (2 * np.pi * r)
        dA[t] += dAt
        return float(np.real(F)), dA
