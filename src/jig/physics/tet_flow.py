"""The flow models on the body-fitted mesh (theory manual §11.3).

Coolant channels and a nozzle's gas are one-dimensional here too, with the
equations of ``coolant.py`` and ``nozzle.py``.  What differs is everything
they read and act on:

* the size of a channel and of a bore comes from plane sections of the exact
  shape (``open_section``), not from how full voxels are;
* films and pressures act on the curved faces of the mesh.

With ``symmetry`` the whole part is meshed, so a channel beside the symmetry
plane has its mirror image here as a channel of its own.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, gmres

from ..body_fitted import MeshModel, TetHeat, solid
from ..errors import ModelError, SolverError
from .coolant import ChannelFlow, _along, channels_of
from .heat import MW
from .nozzle import Nozzle, Stations
from .tet import face_points

AXES = "xyz"
CELLS = 100        # sampling cells across a section
STATIONS = 200     # sections along a nozzle, at least


def open_section(shape, values: dict, inside, origin, e1, e2, lo, hi) -> tuple[float, float]:
    """The part of a plane section that is in a region and empty.

    The plane goes through ``origin`` along the unit vectors ``e1`` and
    ``e2``; the rectangle from ``lo`` to ``hi`` (2,) along them is looked at.
    ``inside(points)`` is the region, as a mask.  Returns the open area
    (mm^2) and the length of the region's edge that lies in the open (mm).

    Cells count by how much of them the shape's surface leaves open, taken
    as a straight line through them; the errors of the cells along a curve
    cancel, to about 1e-4 of the area of a circle."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    h = (hi - lo).max() / CELLS
    n = np.maximum(1, np.ceil((hi - lo) / h - 1e-9)).astype(int)
    step = (hi - lo) / n
    u, v = (lo[k] + (np.arange(n[k]) + 0.5) * step[k] for k in (0, 1))
    pts = origin + u[:, None, None] * e1 + v[None, :, None] * e2
    within = inside(pts.reshape(-1, 3)).reshape(n)
    if not within.any():
        return 0.0, 0.0
    # The cells of the region and those around it, to see where it ends in the open.
    padded = np.pad(within, 1)
    near = within | padded[2:, 1:-1] | padded[:-2, 1:-1] | padded[1:-1, 2:] | padded[1:-1, :-2]
    x = pts[near]
    d = shape.evaluate(x, values)
    empty = (d > 0).astype(float)
    cut = np.flatnonzero(np.abs(d) < 2 * step.max())
    if cut.size:
        eps = 1e-3 * step.min()
        slope = sum(s * np.abs(shape.evaluate(x[cut] + eps * e, values) - shape.evaluate(x[cut] - eps * e, values))
                    / (2 * eps) for e, s in ((e1, step[0]), (e2, step[1])))
        empty[cut] = np.clip(0.5 + d[cut] / np.maximum(slope, 1e-9), 0.0, 1.0)
    open_ = np.zeros(n)
    open_[near] = empty
    edge = 0.0
    for a, across in ((0, step[1]), (1, step[0])):
        i, o = (np.moveaxis(m, a, 0) for m in (within, open_))
        border = i[1:] != i[:-1]
        edge += across * float((np.minimum(o[1:], o[:-1]) * border).sum())
    return float((open_ * within).sum() * step.prod()), edge


class MeshNozzle(Stations):
    """A nozzle's stations on sections of the shape.  The sections are exact,
    so there are ``STATIONS`` of them along the domain however coarse the
    elements are: the throat falls between stations that are too far apart."""

    def __init__(self, nozzle: Nozzle, mm: MeshModel):
        self.nozzle, domain = nozzle, mm.study.domain
        self.axis = a = AXES.index(nozzle.axis[-1])
        if domain.symmetry == AXES[a]:
            raise ModelError("a symmetry plane cannot lie across a nozzle's axis")
        lo, hi = np.asarray(domain.lo, float), np.asarray(domain.hi, float)
        n = max(STATIONS, round((hi[a] - lo[a]) / (0.5 * mm.size)))
        self.w = (hi[a] - lo[a]) / n
        others = [k for k in range(3) if k != a]
        e = np.eye(3)
        shape, at, area = solid(mm.study), [], []

        def inside(x):
            return nozzle.region.selector.evaluate(x) <= 0
        for x in lo[a] + (np.arange(n) + 0.5) * self.w:
            window = _window(inside, x * e[a], e[others[0]], e[others[1]], lo[others], hi[others])
            if window is None:
                continue
            at.append(x)
            area.append(open_section(shape, mm.values, inside, x * e[a], e[others[0]], e[others[1]], *window)[0])
        if not at:
            raise ModelError(f"region {nozzle.region.name!r} holds no part of the domain; enlarge it")
        self.at = np.array(at)
        self.set_areas(np.array(area) / nozzle.sector)

    @staticmethod
    def of(mm: MeshModel, nozzle: Nozzle) -> "MeshNozzle":
        """The one of ``mm``, which the gas's heat, its pressure and the
        thrust share."""
        key = ("nozzle", id(nozzle))
        if key not in mm.cache:
            mm.cache[key] = MeshNozzle(nozzle, mm)
        return mm.cache[key]

    def at_points(self, per_station: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Values of the stations at points (n, 3), linear between stations."""
        return np.interp(x[:, self.axis], self.at, per_station)


def _window(inside, origin, e1, e2, lo, hi):
    """The rectangle within ``lo`` to ``hi`` that holds the region, from a
    coarse look; None if the plane misses it."""
    g = [np.linspace(lo[k], hi[k], CELLS + 1) for k in (0, 1)]
    pts = origin + g[0][:, None, None] * e1 + g[1][None, :, None] * e2
    i, j = np.nonzero(inside(pts.reshape(-1, 3)).reshape(CELLS + 1, CELLS + 1))
    if not len(i):
        return None
    pad = (hi - lo) / CELLS
    return (np.maximum(lo, [g[0][i.min()] - pad[0], g[1][j.min()] - pad[1]]),
            np.minimum(hi, [g[0][i.max()] + pad[0], g[1][j.max()] + pad[1]]))


class MeshChannel(ChannelFlow):
    """One channel: its wall is the boundary faces in its region, its area
    the open part of plane sections across its path.

    A point of the wall belongs to the two stations its nearest point on the
    path lies between, in linear shares ``S``, as on the grid.  ``mirror``:
    the axis to mirror the channel across, at ``plane``."""

    def __init__(self, c, mm: MeshModel, surface: np.ndarray, mirror: int | None = None, plane: float = 0.0):
        self.c, self.n = c, c.stations(mm.size)
        self.ds = c.length() / self.n
        self.W = MW * c.mass_flow * c.fluid.specific_heat

        def image(x):
            if mirror is None:
                return x
            x = np.array(x, float)
            x[..., mirror] = 2 * plane - x[..., mirror]
            return x
        path = np.array(c.path)
        select = c.region.selector

        # -- the wall
        nodes = mm.mesh.nodes
        centre = image(nodes[surface[:, :3]].mean(1))
        self.faces = surface[select.evaluate(centre) <= 0]
        if not len(self.faces):
            raise ModelError(f"CoolantChannel {c.name!r}: region {c.region.name!r} holds no surface of the part")
        N, x, dA = face_points(nodes, self.faces)
        s, past = _along(path, image(x.reshape(-1, 3)))
        dA = np.where(past, 0.0, dA.ravel())
        t = np.clip(s / self.ds - 0.5, 0.0, self.n - 1.0)
        i = np.minimum(t.astype(int), self.n - 2)
        q = np.arange(len(s))
        S = csr_matrix((np.concatenate([1 - (t - i), t - i]),
                        (np.concatenate([i, i + 1]), np.concatenate([q, q]))), (self.n, len(s)))
        wall = S @ dA

        # -- the sections
        off = np.linalg.norm(image(x.reshape(-1, 3)) - _point(path, s), axis=1)
        shape, area, edge = solid(mm.study), np.zeros(self.n), np.zeros(self.n)
        for k in range(self.n):
            at = (k + 0.5) * self.ds
            p, e1, e2 = _frame(path, at)
            reach = np.abs(s - at) < 1.5 * self.ds + mm.size
            if not reach.any():
                continue
            R = 1.1 * off[reach & ~past].max(initial=0.0) + 1e-3 * mm.size

            def inside(y):
                found = select.evaluate(y) <= 0
                # not another leg of a channel that bends back
                along, _ = _along(path, y)
                return found & (np.abs(along - at) <= 0.5 * np.linalg.norm(y - p, axis=1) + self.ds)
            area[k], edge[k] = open_section(_Mirrored(shape, image), mm.values, inside, p, e1, e2, (-R, -R), (R, R))
        self.leak = float(edge.sum() * self.ds)
        if min(area.min(), wall.min()) <= 1e-6 * mm.size ** 2:
            k = int(np.argmin(np.minimum(area, wall)))
            raise ModelError(f"CoolantChannel {c.name!r} is closed, or has no wall, "
                             f"{(k + 0.5) * self.ds:.3g} mm along its path; check its path and region")
        self.set_section(area, wall / self.ds, wall)

        #: (F, Q): the film coefficient at the wall's points, zero past the path's ends
        self.film = np.where(past, 0.0, S.T @ self.h).reshape(len(self.faces), -1)
        # D (N, n): int N_a S_i h_i dA, the conductance between nodes and stations (3.14)
        F, Q = len(self.faces), N.shape[0]
        rows = np.repeat(self.faces[:, None], Q, 1).ravel()                       # node of each (f, q, a)
        cols = np.repeat(np.arange(F * Q), 6)
        shares = csr_matrix(((dA[:, None] * np.tile(N, (F, 1))).ravel(), (rows, cols)), (mm.mesh.n_nodes, F * Q))
        self.D = (shares @ S.T).multiply(self.h[None]).tocsr()


class _Mirrored:
    """A shape read through a mirror."""

    def __init__(self, shape, image):
        self.shape, self.image = shape, image

    def evaluate(self, x, values):
        return self.shape.evaluate(self.image(x), values)


def _point(path: np.ndarray, s: np.ndarray) -> np.ndarray:
    """The points ``s`` mm along the polyline."""
    L = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    return np.stack([np.interp(s, L, path[:, i]) for i in range(3)], -1)


def _frame(path: np.ndarray, s: float):
    """The point ``s`` mm along the polyline and two unit vectors across it."""
    steps = np.diff(path, axis=0)
    L = np.linalg.norm(steps, axis=1)
    k = min(int(np.searchsorted(np.cumsum(L), s)), len(L) - 1)
    t = steps[k] / L[k]
    e1 = np.cross(t, np.eye(3)[np.argmin(np.abs(t))])
    e1 /= np.linalg.norm(e1)
    return _point(path, np.array([s]))[0], e1, np.cross(t, e1)


class TetConjugateHeat(TetHeat):
    """``ConjugateHeat`` on the mesh: the wall and the coolant's march as one
    linear system, theory (3.14).

    ``b``, the bulk temperatures the stations' walls see, solve
    ``(I - M G) b = M D^T T_0 + b_0`` with ``G = D^T A^-1 D``.  The grid's
    solver forms ``G``; here GMRES finds ``b`` with one solve of the wall per
    step, because the mesh has many more unknowns."""

    def coupled_films(self) -> list:
        mm, study = self.mm, self.mm.study
        listed = channels_of(study)
        surface = mm.regions.own_surface(study.domain)
        self.channels = [MeshChannel(c, mm, surface) for c in listed]
        sym = study.domain.symmetry
        if sym:
            a = AXES.index(sym)
            plane = 0.5 * (study.domain.lo[a] + study.domain.hi[a])
            self.channels += [MeshChannel(c, mm, surface, a, plane) for c in listed
                              if np.abs(np.array(c.path)[:, a] - plane).max() > 1e-6]
        self.listed = len(listed)
        return [(ch.faces, ch.film) for ch in self.channels]

    def solve(self, states: dict) -> dict:
        wall = super().solve(states)["temperature"]
        ends = np.cumsum([0] + [ch.n for ch in self.channels])
        rows = [slice(a, b) for a, b in zip(ends, ends[1:])]
        n, zero = int(ends[-1]), np.zeros(self.mm.mesh.n_nodes)

        def march(T, inlet=True):
            got = [ch.march(ch.D.T @ T, ch.c.inlet_temperature if inlet else 0.0) for ch in self.channels]
            return [g[0] for g in got], np.concatenate([g[1] for g in got])

        def warmed(b):
            """The wall's temperature from the coolant's alone."""
            return self.model.solve(sum(ch.D @ b[r] for ch, r in zip(self.channels, rows))[None], zero)[0]

        op = LinearOperator((n, n), matvec=lambda b: b - march(warmed(b.ravel()), inlet=False)[1], dtype=float)
        T, edges = [], []
        for t in wall:
            rhs = march(t)[1]
            b, failed = gmres(op, rhs, x0=rhs, rtol=1e-11, atol=0.0, restart=min(n, 100), maxiter=3)
            if failed:
                raise SolverError("the coupling of wall and coolant did not converge on the body-fitted mesh")
            t = t + warmed(b)
            T.append(t)
            edges.append(march(t)[0])
        self.edges = edges
        T = np.stack(T)
        self.mm.nodal["temperature"] = np.where(self.mm.in_part, T.max(0), np.nan)
        seen = self.channels[:self.listed]
        p = np.concatenate([ch.pressures() for ch in seen])
        return {"temperature": T,
                "coolant_temperature": np.stack([np.concatenate(e[:self.listed]) for e in edges]),
                "coolant_pressure": np.tile(p, (len(T), 1))}

    def warnings(self) -> list[str]:
        return super().warnings() + [w for i, ch in enumerate(self.channels[:self.listed])
                                     for w in ch.warnings(np.stack([e[i] for e in self.edges]))]
