"""Steady heat conduction (theory manual §3.8).

``HeatConduction`` provides ``temperature`` (C, Nn), deg C.  It is switched
on by any of its conditions on ``Study.conditions``:

* ``FixedTemperature``: a region held at a temperature;
* ``HeatSource``: a power put into a region;
* ``Convection``: a region, or the part's own surface inside a region,
  losing heat to a fluid at an ambient temperature;
* any other ``SurfaceFilm``, such as the gas in a nozzle (``nozzle.py``).

It adds ``heat_input`` (C, Nn), mW, if other physics provide it.

**Units.**  You write W, W/(m K), W/(m^2 K) and deg C.  Inside, with mm and
N, power is mW = N mm/s, so a conductivity keeps its number
(1 W/(m K) = 1 mW/(mm K)) and a power or a conductance in W/K is multiplied
by 1000.

``FixedTemperature``, ``HeatSource`` and a ``Convection`` with an ``area`` act
on the nodes of a fixed region of space, as supports and loads do.  The films
on the part's own surface follow it as the design moves (``surface.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..errors import ModelError
from ..responses import Region
from .base import Condition, Physics
from .elasticity import require_thermal
from .fem import scalar_stiffness, shape_functions
from .linear import LinearVoxelSolver
from .surface import Given, GivenAt, SurfaceFilm, SurfaceMeasure, mesh_fields, region_mask

MW = 1000.0      # mW per W
FILM = 1e-3      # mW/(mm^2 K) per W/(m^2 K)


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
class Convection(SurfaceFilm):
    """Heat exchanged with a fluid at ``ambient`` (deg C) through a film of
    ``coefficient`` W/(m^2 K).

    Without ``area`` it acts on the part's own surface inside ``region``, and
    follows that surface as the design moves it.  This needs a shape: the
    density model of ``generate`` has no surface.

    With ``area`` (mm^2) it acts on the region's nodes: ``coefficient * area``
    is their total conductance, spread evenly, wherever the surface is."""

    physics: ClassVar[str] = "HeatConduction"

    region: Region
    coefficient: float
    area: float | None = None
    ambient: float = 20.0

    def __post_init__(self):
        if not (self.coefficient > 0 and (self.area is None or self.area > 0)):
            raise ModelError(f"Convection {self.region.name!r}: coefficient (W/(m^2 K)) and area "
                             f"(mm^2) must be positive, not {self.coefficient} and {self.area}")

    @property
    def conductance(self) -> float:
        """W/K, where the area is given."""
        return self.coefficient * self.area * 1e-6

    def surface_field(self, disc, measure):
        mask = region_mask(disc, self.region)
        return Given(FILM * self.coefficient * mask, np.full(mask.shape, float(self.ambient)))

    def on_mesh(self, mesh_model):
        return GivenAt(lambda x: (np.full(len(x), FILM * self.coefficient), np.full(len(x), float(self.ambient))))

    def coldest(self) -> float:
        return float(self.ambient)


@dataclass(eq=False)
class HeatConduction(Physics):
    """Steady conduction, ``-div(k grad T) = 0`` with the conditions above.

    ``void_ratio`` is the void's conductivity over the material's, and
    ``penal`` the SIMP exponent of the density model (default: the study's
    ``Settings.penal``)."""

    provides: ClassVar[tuple] = ("temperature",)
    uses: ClassVar[tuple] = ("heat_input",)

    void_ratio: float = 1e-6
    penal: float | None = None

    def accepts(self, condition):
        return isinstance(condition, (FixedTemperature, HeatSource, SurfaceFilm))

    def prepare(self, disc):
        return HeatSolver(self, disc)

    def prepare_body_fitted(self, mesh_model):
        from ..body_fitted import TetHeat
        films = mesh_fields(surface_films(mesh_model.study), mesh_model)
        return None if films is None else TetHeat(self, mesh_model, films)


def conditions_of(study) -> list:
    return [c for c in study.conditions if isinstance(c, (FixedTemperature, HeatSource, SurfaceFilm))]


def on_nodes(c) -> bool:
    """Whether a condition acts on a region's nodes, not on the part's surface."""
    return not isinstance(c, SurfaceFilm) or (isinstance(c, Convection) and c.area is not None)


def surface_films(study) -> list:
    """The films on the part's own surface, coolant channels among them."""
    return [c for c in conditions_of(study) if not on_nodes(c)]


def coldest(study) -> float:
    """The lowest temperature the conditions impose, deg C.  With no negative
    source nothing is colder (the maximum principle)."""
    check_sink(study)
    found = [c.temperature for c in study.conditions if isinstance(c, FixedTemperature)]
    return float(min(found + [c.coldest() for c in study.conditions if isinstance(c, SurfaceFilm)]))


def check_sink(study) -> None:
    if not any(isinstance(c, (FixedTemperature, SurfaceFilm)) for c in study.conditions):
        raise ModelError("heat conduction has nowhere to send the heat: give a FixedTemperature or "
                         "a Convection condition, or the temperature is undetermined")


class HeatSolver(LinearVoxelSolver):
    inputs = ("heat_input",)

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
        # The films on the part's surface: one more basis matrix per sub-cell,
        # N^T N at its centre, weighted by its film coefficient times area.
        self.measure, self.N = None, shape_functions(disc.xi_sub)                  # (Q, 8)
        if surface_films(study):
            self.measure = SurfaceMeasure(disc)
            sub = np.concatenate([sub, np.einsum("qa,qb->qab", self.N, self.N)])
        self.films = [(c, c.surface_field(disc, self.measure)) for c in self.film_conditions(study)]
        super().__init__(disc, "temperature", k0, {"shape": sub, "density": sub[:disc.cells ** 3].sum(0)[None]},
                         physics.void_ratio,
                         disc.penal if physics.penal is None else physics.penal, inclusion)

        n = disc.grid.n_nodes
        T = np.full(n, np.nan)
        per_case = any(getattr(c, "case", "") for c in conditions_of(study))
        self.sources = np.zeros((len(disc.cases) if per_case else 1, n))
        self.film, film_load = np.zeros(n), np.zeros(n)
        nodal = [c for c in conditions_of(study) if on_nodes(c)]
        for c in nodal:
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
            self._check_symmetric(nodal)
        fixed = np.flatnonzero(~np.isnan(T))
        self.paths = np.abs(self.sources).max(0) > 0, ~np.isnan(T) | (self.film > 0)
        disc.load_paths["temperature"] = self.paths
        self.set_conditions(fixed, T[fixed], self.sources + film_load,
                            self.film if self.film.any() else None)
        for system in self.systems.values():
            system.grounded = self.measure is not None

    # -- the films on the surface ------------------------------------------------
    def film_conditions(self, study) -> list:
        """The films whose fluid has a temperature of its own."""
        return surface_films(study)

    def _films(self, fill) -> tuple[np.ndarray, np.ndarray]:
        """Each sub-cell's film conductance (mW/K) and the same times its
        fluid's temperature, (Ne, Q), summed over the films."""
        self.area = self.measure.area(fill)
        g, gT = np.zeros(fill.shape), np.zeros(fill.shape)
        self.film_values = [field.values(fill) for _, field in self.films]
        for (c, _), (h, T) in zip(self.films, self.film_values):
            if not np.any(h * self.area):
                raise ModelError(f"{c.kind} {c.region.name!r} finds no surface of the part in its region")
            g += h * self.area
            gT += h * T * self.area
        return g, gT

    def _films_vjp(self, fill, dg, dgT) -> tuple[np.ndarray, np.ndarray]:
        """Partials of ``sum(dg * g + dgT * gT)`` with respect to the area in
        each sub-cell, and to ``fill`` at fixed area."""
        darea, dfill = np.zeros(fill.shape), np.zeros(fill.shape)
        for (_, field), (h, T) in zip(self.films, self.film_values):
            each = dg + dgT * T
            darea += h * each
            more = field.vjp(fill, (each * self.area, dgT * h * self.area))
            if more is not None:
                dfill += more
        return darea, dfill

    def weights(self, model):
        w, dw = super().weights(model)
        if self.measure is None:
            return w, dw
        self.measure.check(model.fill)
        g, self.gT = self._films(model.fill)
        # The films are heat sinks too, for the load-path test.
        sinks = self.paths[1].copy()
        sinks[self.disc.element_nodes[(g > 0).any(1)]] = True
        self.disc.load_paths["temperature"] = (self.paths[0], sinks)
        return np.concatenate([w, g / self.systems[model.kind].E], 1), dw

    def loads(self, model, states):
        F = self.F
        if self.films:
            F = F + self.to_nodes(self.gT)
        return F + states["heat_input"] if "heat_input" in states else F

    def to_nodes(self, per_cell: np.ndarray) -> np.ndarray:
        """Nodal values (Nn,) of a power in each sub-cell (Ne, Q)."""
        return np.bincount(self.disc.element_nodes.ravel(), (per_cell @ self.N).ravel(),
                           minlength=self.disc.grid.n_nodes)

    def at_cells(self, x: np.ndarray) -> np.ndarray:
        """A nodal field (Nn,) at the sub-cells' centres, (Ne, Q)."""
        return x[self.disc.element_nodes] @ self.N.T

    def pull(self, model, lam, x, dw):
        """``LinearVoxelSolver.pull`` plus the films' share."""
        c = self.systems[model.kind].contract(lam, x)
        Q = model.fill.shape[1]
        out = -c[:, :Q] * dw
        if self.films:
            darea, dfill = self._films_vjp(model.fill, -c[:, Q:] / self.systems[model.kind].E,
                                           self.at_cells(lam.sum(0)))
            out += dfill + self.measure.area_vjp(model.fill, darea)
        return out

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

    def warnings(self, states):
        out = []
        for (_, field), (h, _) in zip(self.films, getattr(self, "film_values", ())):
            w = h * self.area
            hottest = np.asarray(states["temperature"]).max(0)
            out += field.warnings(float((w * self.at_cells(hottest)).sum() / w.sum()))
        return out

    def element_fields(self, states):
        """``temperature``: the mean of each element's nodes, the hottest of
        the load cases."""
        return {"temperature": states["temperature"][:, self.disc.element_nodes].mean(2).max(0)}
