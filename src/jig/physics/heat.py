"""Steady heat conduction (theory manual §3.8).

``HeatConduction`` provides ``temperature`` (C, Nn), deg C.  It is switched
on by any of its conditions on ``Study.conditions``:

* ``FixedTemperature``: a region held at a temperature;
* ``HeatSource``: a power put into a region;
* ``Convection``: a region losing heat to a fluid at an ambient temperature.

**Units.**  You write W, W/(m K), W/(m^2 K) and deg C.  Inside, with mm and
N, power is mW = N mm/s, so a conductivity keeps its number
(1 W/(m K) = 1 mW/(mm K)) and a power or a conductance in W/K is multiplied
by 1000.

All three conditions act on a fixed region of space, as supports and loads
do.  Convection from a surface that the optimizer moves is not modelled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..errors import ModelError
from ..responses import Region
from .base import Condition, Physics
from .elasticity import require_thermal
from .fem import scalar_stiffness
from .linear import LinearVoxelSolver

MW = 1000.0      # mW per W


@dataclass(eq=False)
class FixedTemperature(Condition):
    """Holds a region at ``temperature`` (deg C), in every load case."""

    physics: ClassVar[str] = "HeatConduction"

    region: Region
    temperature: float


@dataclass(eq=False)
class HeatSource(Condition):
    """Total ``power`` (W) into a region, spread evenly over its nodes;
    negative takes heat out.  Without ``case`` it is on in every load case."""

    physics: ClassVar[str] = "HeatConduction"

    region: Region
    power: float
    case: str = ""


@dataclass(eq=False)
class Convection(Condition):
    """A region that exchanges heat with a fluid at ``ambient`` (deg C)
    through a film: ``coefficient`` (W/(m^2 K)) times ``area`` (mm^2) is its
    total conductance, spread evenly over the region's nodes.

    ``area`` is the wetted area.  It is given rather than measured, because
    a region selects grid nodes, not faces."""

    physics: ClassVar[str] = "HeatConduction"

    region: Region
    coefficient: float
    area: float
    ambient: float = 20.0

    def __post_init__(self):
        if not (self.coefficient > 0 and self.area > 0):
            raise ModelError(f"Convection {self.region.name!r}: coefficient (W/(m^2 K)) and area "
                             f"(mm^2) must be positive, not {self.coefficient} and {self.area}")

    @property
    def conductance(self) -> float:
        """W/K."""
        return self.coefficient * self.area * 1e-6


@dataclass(eq=False)
class HeatConduction(Physics):
    """Steady conduction, ``-div(k grad T) = 0`` with the conditions above.

    ``void_ratio`` is the void's conductivity over the material's, and
    ``penal`` the SIMP exponent of the density model (default: the study's
    ``Settings.penal``)."""

    provides: ClassVar[tuple] = ("temperature",)

    void_ratio: float = 1e-6
    penal: float | None = None

    def prepare(self, disc):
        return HeatSolver(self, disc)

    def prepare_body_fitted(self, mesh_model):
        from ..body_fitted import TetHeat
        return TetHeat(self, mesh_model)


def conditions_of(study) -> list:
    return [c for c in study.conditions if isinstance(c, (FixedTemperature, HeatSource, Convection))]


def coldest(study) -> float:
    """The lowest temperature the conditions impose, deg C.  With no negative
    source nothing is colder (the maximum principle)."""
    check_sink(study)
    return min([c.temperature for c in study.conditions if isinstance(c, FixedTemperature)]
               + [c.ambient for c in study.conditions if isinstance(c, Convection)])


def check_sink(study) -> None:
    if not any(isinstance(c, (FixedTemperature, Convection)) for c in study.conditions):
        raise ModelError("heat conduction has nowhere to send the heat: give a FixedTemperature or "
                         "a Convection condition, or the temperature is undetermined")


class HeatSolver(LinearVoxelSolver):
    def __init__(self, physics: HeatConduction, disc):
        study = disc.study
        check_sink(study)
        require_thermal(disc.material, "heat conduction")
        for inc in study.inclusions:
            require_thermal(inc.material, f"heat conduction through inclusion {inc.name!r}")
        k = disc.material.thermal_properties()[0]             # (3,) along grid axes
        k0 = float(k.max())
        sub = scalar_stiffness(disc.grid.h, np.diag(k / k0), disc.cells)          # (Q, 8, 8)
        # An inclusion is as conductive as the mean of its axes (it is
        # usually a metal), on the part's anisotropy, as its stiffness is.
        inclusion = disc.inclusion_weights(
            lambda m: float(m.thermal_properties()[0].mean()) / k0)
        super().__init__(disc, "temperature", k0, {"shape": sub, "density": sub.sum(0)[None]},
                         physics.void_ratio,
                         disc.penal if physics.penal is None else physics.penal, inclusion)

        n = disc.grid.n_nodes
        T = np.full(n, np.nan)
        per_case = any(getattr(c, "case", "") for c in conditions_of(study))
        self.sources = np.zeros((len(disc.cases) if per_case else 1, n))
        self.film, film_load = np.zeros(n), np.zeros(n)
        for c in conditions_of(study):
            if isinstance(c, FixedTemperature):
                nodes = disc.region_nodes(c.region, allow_mirrored=True)
                clash = nodes[~np.isnan(T[nodes]) & (T[nodes] != c.temperature)]
                if clash.size:
                    raise ModelError(f"{clash.size} node(s) of {c.region.name!r} are already held at "
                                     f"another temperature than {c.temperature:g} deg C")
                T[nodes] = c.temperature
                continue
            nodes, w = disc.region_weights(c.region)
            if isinstance(c, HeatSource):
                rows = [disc.cases.index(c.case)] if c.case else slice(None)
                self.sources[rows, nodes[None] if c.case else nodes] += MW * c.power * w
            else:
                self.film[nodes] += MW * c.conductance * w
                film_load[nodes] += MW * c.conductance * w * c.ambient
        if disc.symmetry_axis is not None:
            self._check_symmetric(conditions_of(study))
        fixed = np.flatnonzero(~np.isnan(T))
        disc.load_paths["temperature"] = (np.abs(self.sources).max(0) > 0,
                                          ~np.isnan(T) | (self.film > 0))
        self.set_conditions(fixed, T[fixed], self.sources + film_load,
                            self.film if self.film.any() else None)

    def _check_symmetric(self, conditions) -> None:
        """Refuse conditions that the symmetry plane would mirror into
        something else (as ``Discretization._check_symmetric`` for loads).
        Each kind of condition, per load case, must be the same seen from
        both sides of the plane."""
        d = self.disc
        plane = d._on_plane()
        groups: dict = {}
        for c in conditions:
            if isinstance(c, FixedTemperature):
                terms = [("held", lambda n: 1.0), ("temperature", lambda n, v=c.temperature: v)]
            elif isinstance(c, HeatSource):
                terms = [(f"power {c.case}", lambda n, v=c.power: v / n)]
            else:
                terms = [("film", lambda n, v=c.conductance: v / n),
                         ("film load", lambda n, v=c.conductance * c.ambient: v / n)]
            here, there, pts = d._region_points(c.region)
            for name, value in terms:
                a, b, names = groups.setdefault(name, (np.zeros(len(plane)), np.zeros(len(plane)), []))
                v = value(len(pts))
                a[here] += v
                b[there] += v
                b[here[plane[here]]] += v
                names.append(c.region.name)
        for a, b, names in groups.values():
            if np.abs(a - b).max() > 1e-9 * max(np.abs(a).max(), np.abs(b).max(), 1e-300):
                sym = d.study.domain.symmetry
                raise ModelError(f"symmetry={sym!r} analyses half the part and mirrors it, so thermal "
                                 f"conditions must be mirror-symmetric; those on {', '.join(names)} "
                                 "are not.  Add the mirror image of each one-sided condition, or "
                                 "analyse the full part (symmetry=None)")

    def element_fields(self, states):
        """``temperature``: the mean of each element's nodes, the hottest of
        the load cases."""
        return {"temperature": states["temperature"][:, self.disc.element_nodes].mean(2).max(0)}
