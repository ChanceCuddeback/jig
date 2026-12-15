"""Coolant channels, one-dimensional along their length and coupled to the
wall (theory manual §3.10).

``ConjugateHeat`` is ``HeatConduction`` with coolant in it.  It is switched on
by a ``CoolantChannel`` and provides, besides ``temperature``,

* ``coolant_temperature``: the bulk temperature (deg C) at the edges of each
  channel's stations, in flow order, channel after channel;
* ``coolant_pressure``: the static pressure there, MPa.

The wall heats the coolant and the coolant sets what the wall loses its heat
to, so neither can be solved first: it is one physics, solved as one linear
system.

The channel's size is read off the shape, from its ``fill``: the open area and
the wetted perimeter at each station.  So the channel can be designed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.sparse import csr_matrix

from ..errors import ModelError
from ..expr import Node
from ..responses import Region, Response
from .correlations import LAMINAR, TURBULENT, darcy_friction, nusselt, with_derivatives
from .heat import FILM, MW, HeatConduction, HeatSolver, surface_films
from .surface import SurfaceFilm, SurfaceMeasure, mesh_fields, region_mask


@dataclass(eq=False)
class Fluid(Node):
    """A coolant with constant properties: ``density`` (kg/m^3), ``viscosity``
    (Pa s), ``conductivity`` (W/(m K)) and ``specific_heat`` (J/(kg K)), taken
    at the bulk temperature you expect.

    ``valid``: the range of bulk temperatures (deg C) in which they hold; a
    run whose coolant leaves it says so (``Evaluation.warnings``)."""

    name: str
    density: float
    viscosity: float
    conductivity: float
    specific_heat: float
    valid: tuple | None = None

    _tuple_fields: ClassVar[tuple] = ("valid",)

    def __post_init__(self):
        if min(self.density, self.viscosity, self.conductivity, self.specific_heat) <= 0:
            raise ModelError(f"{self.name}: a fluid's properties must be positive")

    @property
    def prandtl(self) -> float:
        return self.specific_heat * self.viscosity / self.conductivity


@dataclass(eq=False)
class CoolantChannel(SurfaceFilm):
    """Coolant flowing through a channel of the part.

    ``path``: the channel's centreline, a polyline of points in the direction
    of flow.  ``region`` must enclose the channel and its walls and no other
    cavity: everything empty in it is taken as the channel.  It is fixed, so it
    must do so for every design within the bounds; a run in which it reaches
    out of the part says so.  ``mass_flow`` in
    kg/s, ``inlet_temperature`` in deg C, ``inlet_pressure`` in MPa.

    The film coefficient and the friction are those of fully developed flow in
    a smooth round pipe of the channel's hydraulic diameter
    (``correlations.py``).  Not modelled: the entry length, curvature,
    roughness, boiling, and properties that change with temperature.  For
    other correlations subclass it and override ``film``, ``pressure_drop``
    and ``flow_warnings``: the voxel model and the body-fitted check both
    use them."""

    physics: ClassVar[str] = "ConjugateHeat"

    name: str
    region: Region
    path: tuple
    fluid: Fluid
    mass_flow: float
    inlet_temperature: float = 20.0
    inlet_pressure: float = 0.0

    def __post_init__(self):
        try:
            self.path = tuple(tuple(float(v) for v in p) for p in self.path)
        except TypeError:
            raise ModelError(f"CoolantChannel {self.name!r}: the path is fixed, so it takes numbers, not "
                             "Params; a channel may move a little around it") from None
        steps = np.linalg.norm(np.diff(np.array(self.path), axis=0), axis=1) if len(self.path) > 1 else [0.0]
        if min(steps) <= 0 or any(len(p) != 3 for p in self.path):
            raise ModelError(f"CoolantChannel {self.name!r}: path needs two or more distinct points (x, y, z)")
        if not self.mass_flow > 0:
            raise ModelError(f"CoolantChannel {self.name!r}: mass_flow must be positive (reverse the "
                             "path to reverse the flow)")

    def coldest(self) -> float:
        return float(self.inlet_temperature)

    def length(self) -> float:
        return float(np.linalg.norm(np.diff(np.array(self.path), axis=0), axis=1).sum())

    def reynolds(self, perimeter):
        """Reynolds number of the flow, ``4 mdot / (P mu)``."""
        return 4e3 * self.mass_flow / (perimeter * self.fluid.viscosity)

    def film(self, area, perimeter):
        """The film coefficient (W/(m^2 K)) at stations of open ``area``
        (mm^2) and wetted ``perimeter`` (mm), arrays of one shape.  It must
        take complex numbers too: they give its derivatives (complex step)."""
        D = 4.0 * area / perimeter                                         # mm
        f = self.fluid
        return 1e3 * nusselt(self.reynolds(perimeter), f.prandtl) * f.conductivity / D

    def pressure_drop(self, area, perimeter, length: float):
        """Friction's pressure drop (MPa) over ``length`` mm at each station;
        complex numbers as for ``film``."""
        D = 4.0 * area / perimeter
        speed = 1e6 * self.mass_flow / (self.fluid.density * area)        # m/s
        return 1e-6 * darcy_friction(self.reynolds(perimeter)) * (length / D) * 0.5 * self.fluid.density * speed ** 2

    def flow_warnings(self, area, perimeter) -> list[str]:
        """Where the flow at the stations leaves the correlations' range."""
        f, out = self.fluid, []
        re = self.reynolds(perimeter)
        lo, hi = re.min(), re.max()
        if hi > LAMINAR and lo < TURBULENT:
            out.append(f"coolant channel {self.name!r}: Re {lo:.0f} to {hi:.0f} reaches the transition to "
                       "turbulence (2300 to 4000), where heat transfer and friction are uncertain")
        if hi > 5e6 or (hi > LAMINAR and not 0.5 < f.prandtl < 2000):
            out.append(f"coolant channel {self.name!r}: Re {hi:.2g}, Pr {f.prandtl:.2g} is outside "
                       "Gnielinski's correlation (Re < 5e6, 0.5 < Pr < 2000)")
        D = 4.0 * (area / perimeter).mean()
        entry = 0.05 * hi * max(f.prandtl, 1.0) if hi < LAMINAR else 10.0
        if self.length() < entry * D:
            out.append(f"coolant channel {self.name!r} is {self.length() / D:.0f} diameters long; its flow "
                       f"develops over the first {entry:.0f}, where the film coefficient is higher")
        return out

    def stations(self, h: float) -> int:
        """How many stations it is cut into on a grid of voxel ``h``."""
        return max(2, round(self.length() / h))


def channels_of(study) -> list[CoolantChannel]:
    found = [c for c in study.conditions if isinstance(c, CoolantChannel)]
    if len({c.name for c in found}) < len(found):
        raise ModelError("coolant channels need distinct names")
    return found


@dataclass(eq=False)
class ConjugateHeat(HeatConduction):
    """``HeatConduction`` together with its ``CoolantChannel``s."""

    provides: ClassVar[tuple] = ("temperature", "coolant_temperature", "coolant_pressure")

    def prepare(self, disc):
        return ConjugateSolver(self, disc)

    def prepare_body_fitted(self, mesh_model):
        from .tet_flow import TetConjugateHeat
        films = mesh_fields([c for c in surface_films(mesh_model.study) if not isinstance(c, CoolantChannel)],
                            mesh_model)
        return None if films is None else TetConjugateHeat(self, mesh_model, films)


class ChannelFlow:
    """The flow along one channel: ``n`` stations of length ``ds`` (mm),
    coolant of heat capacity flow ``W`` (mW/K).  ``set_section`` sets it from
    the channel's size, which the voxel model and the body-fitted check each
    read off the shape in their own way."""

    c: CoolantChannel
    n: int
    ds: float
    W: float
    leak: float            # mm^2 of the region's edge that lies in the open

    def set_section(self, area: np.ndarray, perimeter: np.ndarray, wall: np.ndarray) -> None:
        """``area`` (mm^2), ``perimeter`` (mm) and ``wall``, the surface that
        exchanges heat (mm^2), of each station (n,)."""
        c = self.c
        self.area, self.perimeter, self.wall = area, perimeter, wall
        self.h, self.dh = with_derivatives(lambda A, P: FILM * c.film(A, P), area, perimeter)    # mW/(mm^2 K)
        self.dp, self.ddp = with_derivatives(lambda A, P: c.pressure_drop(A, P, self.ds), area, perimeter)
        self.hA = wall * self.h                                           # (n,) mW/K
        N = self.hA / self.W
        small = N < 1e-4
        n = np.where(small, 1.0, N)
        # e_next = E e + alpha y,  b = phi e + beta y,  y = sum of (h A) T_wall
        self.E = np.exp(-N)
        self.phi = np.where(small, 1 - N / 2 + N ** 2 / 6, -np.expm1(-n) / n)
        dphi = np.where(small, -0.5 + N / 3, (self.E - self.phi) / n)
        self.alpha = self.phi / self.W
        self.beta = np.where(small, 0.5 - N / 6, (1 - self.phi) / n) / self.W
        dbeta = np.where(small, -1 / 6 + N / 12, (-dphi - (1 - self.phi) / n) / n) / self.W
        self.dN = (-self.E / self.W, dphi / self.W, dphi / self.W ** 2, dbeta / self.W)

    def pressures(self) -> np.ndarray:
        return self.c.inlet_pressure - np.concatenate([[0.0], np.cumsum(self.dp)])

    def march(self, y: np.ndarray, inlet: float) -> tuple[np.ndarray, np.ndarray]:
        """Bulk temperature at the stations' edges (n + 1,) and the mean one
        that each station's wall sees (n,)."""
        e = np.empty(self.n + 1)
        e[0] = inlet
        for i in range(self.n):
            e[i + 1] = self.E[i] * e[i] + self.alpha[i] * y[i]
        return e, self.phi * e[:-1] + self.beta * y

    def warnings(self, e: np.ndarray) -> list[str]:
        c, f, out = self.c, self.c.fluid, []
        if self.leak > 0.02 * self.wall.sum():
            out.append(f"coolant channel {c.name!r}: its region {c.region.name!r} also takes in space outside the "
                       f"channel: {self.leak:.3g} mm^2 of the region's edge lies in the open, beside a wall of "
                       f"{self.wall.sum():.3g} mm^2; its flow and film are wrong until the region ends inside "
                       "the wall")
        out += c.flow_warnings(self.area, self.perimeter)
        if f.valid is not None and (e.min() < f.valid[0] or e.max() > f.valid[1]):
            out.append(f"coolant channel {c.name!r}: bulk temperature {e.min():.0f} to {e.max():.0f} "
                       f"degC leaves the {f.valid[0]:g} to {f.valid[1]:g} degC its properties hold in")
        if c.inlet_pressure > 0 and self.dp.sum() > c.inlet_pressure:
            out.append(f"coolant channel {c.name!r}: the pressure drop, {self.dp.sum():.3g} MPa, is more "
                       f"than the inlet pressure, {c.inlet_pressure:g} MPa")
        return out


class Channel(ChannelFlow):
    """One channel on the grid: its stations, and the flow in them.

    A sub-cell belongs to the two stations its nearest point on the path lies
    between, in linear shares ``S`` (n, number of sub-cells), so a channel
    that runs across the grid has smooth areas."""

    def __init__(self, c: CoolantChannel, disc):
        self.c, self.disc = c, disc
        self.share = self._share()
        mask = region_mask(disc, c.region, one_side=self.share == 1.0)
        self.cells = np.flatnonzero(mask.ravel())
        s, ends = _along(np.array(c.path), disc.sub_points[self.cells])
        self.cells, s = self.cells[~ends], s[~ends]
        self.n, self.w = c.stations(disc.grid.h), disc.grid.h / disc.cells
        self.ds = c.length() / self.n
        x = np.clip(s / self.ds - 0.5, 0.0, self.n - 1.0)
        i = np.minimum(x.astype(int), self.n - 2)
        q = np.arange(len(s))
        self.S = csr_matrix((np.concatenate([1 - (x - i), x - i]),
                             (np.concatenate([i, i + 1]), np.concatenate([q, q]))), (self.n, len(s)))
        self.W = self.share * MW * c.mass_flow * c.fluid.specific_heat     # mW/K
        self.border = self._border(mask)

    def _border(self, mask) -> tuple[np.ndarray, np.ndarray]:
        """The pairs of neighbouring sub-cells (in, out) that the region's
        edge runs between, beside the channel (not past its ends)."""
        m = SurfaceMeasure(self.disc)
        number = m.to_grid(np.arange(mask.size)).astype(int)
        inside = np.zeros(mask.size, bool)
        inside[self.cells] = True
        pairs = []
        for a in range(3):
            lo, hi = (np.moveaxis(number, a, 0)[s].ravel() for s in (slice(None, -1), slice(1, None)))
            for i, o in ((lo, hi), (hi, lo)):
                at = inside[i] & ~mask.ravel()[o]
                pairs.append((i[at], o[at]))
        i, o = (np.concatenate(p) for p in zip(*pairs))
        beside = ~_along(np.array(self.c.path), self.disc.sub_points[o])[1]
        return i[beside], o[beside]

    def _share(self) -> float:
        """The part of the channel in the analysed half: 1/2 of one whose path
        lies in the symmetry plane."""
        a = self.disc.symmetry_axis
        if a is None:
            return 1.0
        off = np.array(self.c.path)[:, a] - self.disc.grid.origin[a]
        if np.abs(off).max() < 1e-6:
            return 0.5
        if off.min() <= 0:
            raise ModelError(f"CoolantChannel {self.c.name!r}: with a symmetry plane a channel's path "
                             "lies in the plane, or wholly on its upper side (its mirror image is then "
                             "a second channel)")
        return 1.0

    # -- geometry and correlations -------------------------------------------------
    def flow(self, fill: np.ndarray, area: np.ndarray) -> np.ndarray:
        """Reads the channel off the shape.  Returns each sub-cell's share of
        the film conductance times area, mW/K (Ne, Q)."""
        c = self.c
        self.A_q = area.ravel()[self.cells]
        open_ = self.w ** 3 * (1.0 - fill.ravel()[self.cells])
        i, o = self.border
        self.leak = self.w ** 2 * float(np.minimum(1.0 - fill.ravel()[i], 1.0 - fill.ravel()[o]).clip(0.0).sum())
        k = 1.0 / (self.ds * self.share)
        wall = self.S @ self.A_q
        A, P = k * (self.S @ open_), k * wall                                        # mm^2, mm
        if min(A.min(), P.min()) < self.w ** 2:
            at = int(np.argmin(np.minimum(A, P)))
            raise ModelError(f"CoolantChannel {c.name!r} is closed, or has no wall, "
                             f"{(at + 0.5) * self.ds:.3g} mm along its path; check its path and region")

        self.set_section(A, P, wall)
        out = np.zeros(fill.size)
        out[self.cells] = self.A_q * (self.S.T @ self.h)
        return out.reshape(fill.shape)

    def wall_sum(self, T_q: np.ndarray) -> np.ndarray:
        """``y`` (n,): (h A) T over each station's wall, from T at all sub-cells."""
        return self.h * (self.S @ (self.A_q * T_q.ravel()[self.cells]))

    def push(self, b: np.ndarray) -> np.ndarray:
        """(Ne * Q,): (h A) times the stations' ``b``, the transpose of ``wall_sum``."""
        out = np.zeros(self.disc.sub_points.shape[0])
        out[self.cells] = self.A_q * (self.S.T @ (self.h * b))
        return out

    # -- the march along the channel ------------------------------------------------
    def march_T(self, ebar: np.ndarray, bbar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(ybar, ecot)``: the transpose of ``march`` for y, and the
        cotangent of every edge, which ``march_vjp`` uses."""
        cot = ebar.copy()
        for i in range(self.n - 1, -1, -1):
            cot[i] += self.E[i] * cot[i + 1] + self.phi[i] * bbar[i]
        return self.alpha * cot[1:] + self.beta * bbar, cot

    def flow_vjp(self, y, e, b, T_q, lam_q, bbar, ebar) -> tuple[np.ndarray, np.ndarray]:
        """Partials with respect to the wall area per sub-cell and the film
        coefficients ``h``, of one case: theory (7.9c)."""
        ybar, cot = self.march_T(ebar, bbar)
        dE, dphi, dalpha, dbeta = self.dN
        gbar = (cot[1:] * (dE * e[:-1] + dalpha * y) + bbar * (dphi * e[:-1] + dbeta * y))
        T, lam = T_q.ravel()[self.cells], lam_q.ravel()[self.cells]
        h, S, A = self.h, self.S, self.A_q
        dA = (lam * (S.T @ (h * b)) + T * (S.T @ (h * ybar)) + S.T @ (h * gbar) - lam * T * (S.T @ h))
        dh = (b * (S @ (A * lam)) + ybar * (S @ (A * T)) + gbar * (S @ A) - S @ (A * lam * T))
        return dA, dh

    def geometry_vjp(self, dA_q, dh, ddp) -> tuple[np.ndarray, np.ndarray]:
        """Carry partials with respect to the wall area, ``h`` and the pressure
        drops back to ``(area, fill)``, each (Ne * Q,)."""
        k = 1.0 / (self.ds * self.share)
        dflow = dh * self.dh[0] + ddp * self.ddp[0]
        dper = dh * self.dh[1] + ddp * self.ddp[1]
        n = self.disc.sub_points.shape[0]
        darea, dfill = np.zeros(n), np.zeros(n)
        darea[self.cells] = dA_q + k * (self.S.T @ dper)
        dfill[self.cells] = -self.w ** 3 * k * (self.S.T @ dflow)
        return darea, dfill


def _along(path: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance along the polyline of the point of it nearest to each of
    ``pts``, and which lie past one of its ends."""
    best, s, past = np.full(len(pts), np.inf), np.zeros(len(pts)), np.zeros(len(pts), bool)
    start, last = 0.0, len(path) - 2
    for k, (a, b) in enumerate(zip(path[:-1], path[1:])):
        L = np.linalg.norm(b - a)
        t = (pts - a) @ (b - a) / L ** 2
        tc = np.clip(t, 0.0, 1.0)
        d = np.linalg.norm(pts - a - tc[:, None] * (b - a), axis=1)
        near = d < best
        best[near], s[near] = d[near], start + L * tc[near]
        past[near] = (((k == 0) & (t < -1e-9)) | ((k == last) & (t > 1 + 1e-9)))[near]
        start += L
    return s, past


class ConjugateSolver(HeatSolver):
    """Conduction in the wall and the coolant's march, as one system.

    With ``A`` the conduction matrix with every film on it, ``D`` (Nn, n) the
    film conductance between nodes and stations, and ``b`` the stations' bulk
    temperatures,

        A T - D b = f,        b = M D^T T + b_0,

    so only ``n`` extra unknowns: one solve with ``A`` for the columns of D
    and a dense system of size n (theory (3.14))."""

    def __init__(self, physics, disc):
        self.channels = [Channel(c, disc) for c in channels_of(disc.study)]
        super().__init__(physics, disc)
        ends = np.cumsum([0] + [ch.n for ch in self.channels])
        self.rows = [slice(a, b) for a, b in zip(ends, ends[1:])]
        self.edges = [slice(a + k, b + k + 1) for k, (a, b) in enumerate(zip(ends, ends[1:]))]
        self.n = int(ends[-1])

    def shapes(self):
        n = (len(self.disc.cases), self.n + len(self.channels))
        return super().shapes() | {"coolant_temperature": n, "coolant_pressure": n}

    def film_conditions(self, study):
        return [c for c in super().film_conditions(study) if not isinstance(c, CoolantChannel)]

    def _films(self, fill):
        g, gT = super()._films(fill)
        return g + sum(ch.flow(self.measure.solid(fill), self.area) for ch in self.channels), gT

    def _wall(self, T) -> np.ndarray:
        """``D^T T`` (n,) of one nodal field."""
        at = self.at_cells(T)
        return np.concatenate([ch.wall_sum(at) for ch in self.channels])

    def _push(self, b) -> np.ndarray:
        """``D b`` (Nn,)."""
        return self.to_nodes(sum(ch.push(b[r]) for ch, r in zip(self.channels, self.rows))
                             .reshape(self.disc.grid.n_elements, -1))

    def _march(self, y, inlet=True):
        got = [ch.march(y[r], ch.c.inlet_temperature if inlet else 0.0)
               for ch, r in zip(self.channels, self.rows)]
        return np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got])

    def _march_T(self, ebar, bbar):
        return np.concatenate([ch.march_T(ebar[e], bbar[r])[0]
                               for ch, r, e in zip(self.channels, self.rows, self.edges)])

    def solve(self, model, states):
        wall = super().solve(model, states)["temperature"]
        wall = wall[:1] if self.one else wall
        sys, I = self.systems[model.kind], np.eye(self.n)
        D = np.stack([self._push(i) for i in I])                              # (n, Nn)
        self.ZD = sys.solve_rhs(D)
        self.G = np.stack([self._wall(z) for z in self.ZD], 1)                # D^T A^-1 D
        self.M = np.stack([self._march(i, inlet=False)[1] for i in I], 1)     # (n, n)
        self.b, T, e = [], [], []
        for t in wall:
            b = np.linalg.solve(I - self.M @ self.G, self._march(self._wall(t))[1])
            t = t + b @ self.ZD
            T.append(t)
            e.append(self._march(self._wall(t))[0])
            self.b.append(b)
        p = np.concatenate([ch.pressures() for ch in self.channels])
        self.coolant = np.concatenate(e)
        shapes = self.shapes()
        return {k: np.broadcast_to(np.atleast_2d(v), shapes[k]).copy() for k, v in
                (("temperature", np.stack(T)), ("coolant_temperature", np.stack(e)),
                 ("coolant_pressure", p))}

    def vjp(self, model, states, grads):
        sys = self.systems[model.kind]
        gT, ge, gp = (grads[k] for k in ("temperature", "coolant_temperature", "coolant_pressure"))
        T, e = states["temperature"], states["coolant_temperature"]
        if self.one:
            gT, ge, T, e = gT.sum(1, keepdims=True), ge.sum(1, keepdims=True), T[:1], e[:1]
        w, dw = self.weights(model)
        fill = model.fill
        out = {"fill": np.zeros((len(gT),) + fill.shape)}
        added = [k for k in self.inputs if k in states]
        for k in added:
            out[k] = np.zeros((len(gT),) + states[k].shape)
        I = np.eye(self.n)
        for r in range(len(gT)):
            darea, dfill, lams, rows = np.zeros(fill.size), np.zeros(fill.size), [], []
            dA = [np.zeros(len(ch.cells)) for ch in self.channels]
            dh = [np.zeros(ch.n) for ch in self.channels]
            for c in range(len(T)):
                if not (gT[r, c].any() or ge[r, c].any()):
                    continue
                direct = gT[r, c] + self._push(self._march_T(ge[r, c], np.zeros(self.n)))
                lam = sys.solve_rhs(direct)
                mu = np.linalg.solve(I - self.G @ self.M.T, self._wall(lam))        # D^T lam in full
                lam = lam + (self.M.T @ mu) @ self.ZD
                lams.append(lam)
                rows.append(c)
                y, T_q, lam_q = self._wall(T[c]), self.at_cells(T[c]), self.at_cells(lam)
                for i, (ch, s, ed) in enumerate(zip(self.channels, self.rows, self.edges)):
                    a, h = ch.flow_vjp(y[s], e[c][ed], self.b[c][s], T_q, lam_q, mu[s], ge[r, c][ed])
                    dA[i] += a
                    dh[i] += h
            if lams:
                lam = np.stack(lams)
                con = sys.contract(lam, T[rows])
                Q = fill.shape[1]
                out["fill"][r] = -con[:, :Q] * dw
                if self.films:
                    a, f = self._films_vjp(fill, -con[:, Q:] / sys.E, self.at_cells(lam.sum(0)))
                    darea += a.ravel()
                    dfill += f.ravel()
                for k in added:
                    out[k][r, rows] = lam
            if lams or gp[r].any():
                for i, (ch, ed) in enumerate(zip(self.channels, self.edges)):
                    # p_j = p_in - the drops before it
                    ddp = -np.cumsum(gp[r].sum(0)[ed][::-1])[::-1][1:]
                    a, f = ch.geometry_vjp(dA[i], dh[i], ddp)
                    darea += a
                    dfill += f
                out["fill"][r] += dfill.reshape(fill.shape) + self.measure.area_vjp(
                    fill, darea.reshape(fill.shape))
        return out

    def warnings(self, states):
        e = np.asarray(states["coolant_temperature"])
        return super().warnings(states) + [w for ch, ed in zip(self.channels, self.edges)
                                           for w in ch.warnings(e[:, ed])]


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------

def channel_edges(study, name: str, h: float) -> slice:
    """Where channel ``name`` is in the coolant states on a grid of voxel ``h``."""
    start, known = 0, channels_of(study)
    for c in known:
        n = c.stations(h) + 1
        if c.name == name:
            return slice(start, start + n)
        start += n
    raise ModelError(f"no coolant channel is called {name!r}; the study has {[c.name for c in known]}")


@dataclass(eq=False)
class CoolantOutletTemperature(Response):
    """Bulk temperature (deg C) at which the coolant leaves ``channel``."""

    unit: ClassVar[str] = "degC"
    reads: ClassVar[tuple] = ("coolant_temperature",)
    one_case: ClassVar[bool] = True
    channel: str
    name: str = ""
    case: str = ""

    def __post_init__(self):
        self.name = self.name or f"coolant_outlet[{self.channel}]" + (f"[{self.case}]" if self.case else "")

    def evaluate(self, view):
        at = channel_edges(view.discretization.study, self.channel, view.discretization.grid.h)
        T, c = view.states["coolant_temperature"], view.cases(self)[0]
        grad = np.zeros_like(T)
        grad[c, at.stop - 1] = 1.0
        return T[c, at.stop - 1], {"coolant_temperature": grad}, None

    def check_body_fitted(self, mesh_model):
        at = channel_edges(mesh_model.study, self.channel, mesh_model.size)
        return mesh_model.states["coolant_temperature"][mesh_model.case_rows(self)[0], at.stop - 1]


@dataclass(eq=False)
class CoolantPressureDrop(Response):
    """Friction's pressure drop (MPa) along ``channel``."""

    unit: ClassVar[str] = "MPa"
    reads: ClassVar[tuple] = ("coolant_pressure",)
    channel: str
    name: str = ""

    def __post_init__(self):
        self.name = self.name or f"pressure_drop[{self.channel}]"

    def evaluate(self, view):
        at = channel_edges(view.discretization.study, self.channel, view.discretization.grid.h)
        p = view.states["coolant_pressure"]
        grad = np.zeros_like(p)
        grad[0, at.start], grad[0, at.stop - 1] = 1.0, -1.0
        return p[0, at.start] - p[0, at.stop - 1], {"coolant_pressure": grad}, None

    def check_body_fitted(self, mesh_model):
        at = channel_edges(mesh_model.study, self.channel, mesh_model.size)
        p = mesh_model.states["coolant_pressure"][0]
        return p[at.start] - p[at.stop - 1]
