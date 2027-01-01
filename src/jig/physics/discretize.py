"""Backend-independent discretization of a Study.

Everything here depends only on the analysis domain and the boundary-
condition regions, never on design-parameter values (``placing_params``
refuses a study where it would), so it is computed once per Study (in NumPy)
and shared by every analysis backend: the voxel grid, element centres,
element DOF map, fixed DOFs, the load vector, region node sets, and the
constant matrices of the two material models (see ``fem.py``):

* the **finite-cell** model for explicit shapes (``Analysis.run``): sub-cell
  stiffness basis ``K_sub``, sub-cell sample points and their ``D B``;
* the **density** model for topology optimization (``Analysis.run_density``):
  the element stiffness ``ke`` and the centre ``D B``.

``surface_stress`` recovers the peak of a stress measure on the surface of an
explicit shape; both backends report it as the true peak of a
``StressResponse``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..errors import ModelError
from .base import INPUTS, study_physics
from .fem import VON_MISES, StressMeasure, VoxelGrid, hex8_stiffness, shape_functions, stress_at, subcell_stiffness
from .slivers import Slivers

if TYPE_CHECKING:  # pragma: no cover
    from ..responses import Region
    from ..study import Study

AXES = {"x": 0, "y": 1, "z": 2}


def load_case_names(loads, conditions=()) -> list[str]:
    """The load cases of a list of loads, in order of first use.  Loads with
    no case name form the one case ``""``; mixing named and unnamed loads is
    refused rather than guessing which cases an unnamed one belongs to.

    ``conditions`` (``Study.conditions``) may name cases too.  One without a
    case holds in every case and so names none: a part in one steady heat
    flow under several loads needs no repetition."""
    loads = [*loads, *(c for c in conditions if getattr(c, "case", ""))]
    names = [ld.case for ld in loads]
    if not any(names):
        return [""]
    if not all(names):
        unnamed = [ld.region.name for ld in loads if not ld.case]
        raise ModelError(f"loads on {unnamed} have no load case, but others do "
                         f"({sorted(set(n for n in names if n))}); give every load case=...")
    return list(dict.fromkeys(names))


def refuse_with_bodies(study) -> None:
    """Heat and expansion are the part's alone: no contact conducts."""
    if study.bodies and any("temperature" in p.provides for p in study_physics(study)):
        raise ModelError("a study with other elastic bodies (jig.Body) cannot have a temperature yet: nothing "
                         "says how heat crosses the contact")


def placing_params(study: "Study") -> dict[str, tuple[float, list[str]]]:
    """The Params that place what the discretization evaluates once: support,
    load and response regions, ``within`` shapes, inclusions, and the
    conditions and settings of every physics (heat sources, films,
    pressures).  Name -> (the value they are placed with, the places that
    use it).

    Refuses a design variable there: the geometry would move and the region
    stay behind, silently.  Moving it along is no option either: a region
    picks whole grid nodes, so it would jump from layer to layer and have no
    gradient.  Params are matched by name, as everywhere (``Node.params``)."""
    where = [(f"support region {s.region.name!r}", s.region) for s in study.supports]
    where += [(f"load region {ld.region.name!r}", ld.region) for ld in study.loads]
    where += [(f"contact {c.name!r}", c) for c in study.contacts]
    where += [(f"response {r.label!r}", r) for r in study.responses()]
    where += [(f"inclusion {i.name!r}", i.shape) for i in study.inclusions]
    where += [(f"{c.kind} {region.name!r}" if (region := getattr(c, "region", None)) else c.kind, c)
              for c in study.conditions]
    where += [(f"physics {p.kind}", p) for p in study.physics]
    design = {p.name: p for p in study.design_params()}
    values = study.initial_values()
    used: dict[str, tuple[float, list[str]]] = {}
    moving, clashes = {}, []
    for place, node in where:
        for p in node.params():
            value, places = used.setdefault(p.name, (values.get(p.name, p.value), []))
            if place not in places:       # one region may carry several loads
                places.append(place)
            if p.bounds is not None or p.name in design:
                moving[p.name] = design.get(p.name, p)
            elif p.value != value:
                clashes.append(f"Param {p.name!r} ({value:g} and {p.value:g}, in {place})")
    if moving:
        lines = "; ".join(f"Param {n!r} (bounds {tuple(p.bounds)}) places {', '.join(used[n][1])}"
                          for n, p in moving.items())
        raise ModelError(f"{lines}.  Support, load and response regions, within shapes, inclusions "
                         "and conditions are fixed on the grid before the design moves, so they would "
                         "stay behind when a Param with bounds changes.  Place them with a plain "
                         "number or an unbounded Param of another name, where they suit every "
                         "value the bounds allow")
    if clashes:
        raise ModelError(f"two values for one name: {'; '.join(clashes)}.  Params are matched by "
                         "name: use one Param object, or give them different names")
    return used


def check_placed(placing: dict[str, tuple[float, list[str]]], values: dict) -> None:
    """Refuse ``values`` that change a Param of ``placing_params``: what it
    placed stays where it was when the analysis was prepared."""
    moved = [f"Param {n!r} to {float(values[n]):g}, but {', '.join(places)} was placed with {v:g}"
             for n, (v, places) in placing.items() if n in values and float(values[n]) != v]
    if moved:
        raise ModelError(f"the values set {'; '.join(moved)}.  Regions, within shapes, inclusions "
                         "and conditions are fixed on the grid when the analysis is prepared and "
                         "do not follow.  Build the study with the new value as the Param's "
                         "own (Param(name, value)), or place them with a plain number")


def remote_nodal_forces(pts: np.ndarray, point, force, moment) -> np.ndarray:
    """Nodal forces (n, 3) on nodes at ``pts`` (n, 3) that add up to ``force``
    and, about ``point``, to ``moment``: an even share of the force plus
    ``(Phi^-1 M_c) x r_i / n``, with ``r_i`` measured from the nodes'
    centroid, ``M_c`` the moment moved to the centroid and ``Phi`` the
    nodes' polar inertia tensor (theory manual (3.4a)).  Refuses a moment
    the nodes cannot carry (a component along a line of nodes)."""
    pts = np.asarray(pts, float)
    n = len(pts)
    F, M, p = (np.asarray(v, float) for v in (force, moment, point))
    c = pts.mean(0)
    r = pts - c
    Mc = M + np.cross(p - c, F)
    f = np.tile(F / n, (n, 1))
    # No moment beyond round-off of the moment arm: the even spread.
    size = np.linalg.norm(M) + np.linalg.norm(F) * (np.linalg.norm(p - c) + np.abs(r).max())
    if np.linalg.norm(Mc) <= 1e-12 * size:
        return f
    Phi = (np.einsum("ni,ni->", r, r) * np.eye(3) - r.T @ r) / n
    a = np.linalg.lstsq(Phi, Mc, rcond=1e-12)[0]
    if np.linalg.norm(Phi @ a - Mc) > 1e-8 * np.linalg.norm(Mc):
        raise ModelError(f"the nodes cannot carry a moment of {tuple(np.round(Mc, 6))} N*mm about "
                         "their centroid (they lie on a line along part of it); "
                         "use a wider region")
    return f + np.cross(a, r) / n


def _describe_motions(free: np.ndarray) -> str:
    """Name the rigid motions in the span of ``free`` (k, 6): orthonormal
    rows of (translation, rotation) components.  A slide along x is free if
    the pure translation is in the span; a turn about an axis along y is free
    if some motion in the span has rotation exactly about y (about whatever
    point)."""
    tol = 1e-6
    moves = []
    for i, ax in enumerate("xyz"):
        t = np.zeros(6)
        t[i] = 1.0
        if np.linalg.norm((free @ t) @ free - t) < tol:
            moves.append(f"slide along {ax}")
    for i, ax in enumerate("xyz"):
        target = np.eye(3)[i]
        c = np.linalg.lstsq(free[:, 3:].T, target, rcond=None)[0]
        if np.linalg.norm(c @ free[:, 3:] - target) < tol:
            moves.append(f"turn about an axis along {ax}")
    if not moves:
        return f"move as a rigid body ({len(free)} independent motions)"
    return ", ".join(moves[:-1]) + (" and " if len(moves) > 1 else "") + moves[-1]


def check_held(nodes: np.ndarray, fixed: np.ndarray, h: float, supports) -> None:
    """Refuse supports that leave the part free to move as a rigid body.

    A rigid motion (translation t, rotation w about the centroid c) moves
    node x by t + w x (x - c).  The supports stop it only if some held
    degree of freedom (``fixed``: dof ids 3 node + axis) moves, so they stop
    every rigid motion exactly when the matrix of rigid-motion components at
    the held dofs has rank 6.  Otherwise the stiffness matrix is singular:
    PARDISO fails, and SuperLU returns finite numbers that are wrong.  ``h``
    is the mesh size, a floor on the length that scales rotations."""
    node, comp = fixed // 3, fixed % 3
    x = nodes[node]
    r = x - x.mean(axis=0) if fixed.size else np.zeros((0, 3))
    L = max(float(np.abs(r).max()) if fixed.size else 0.0, h)    # rotations in length units
    rows = np.arange(fixed.size)
    R = np.zeros((max(fixed.size, 6), 6))           # padded: fewer rows than motions
    R[rows, comp] = 1.0
    for k in range(3):                              # rotation about axis k
        w = np.zeros(3)
        w[k] = 1.0 / L
        R[rows, 3 + k] = np.cross(w, r)[rows, comp]
    _, s, vt = np.linalg.svd(R, full_matrices=False)
    free = vt[s < 1e-9 * max(s[0], 1e-300)]          # basis of the unstopped motions
    if not len(free):
        return
    names = ", ".join(s.region.name for s in supports)
    raise ModelError(f"the supports ({names}) leave the part free to "
                     f"{_describe_motions(free)}, so it has no static solution.  Hold more "
                     "directions (dofs='xyz') or add a support away from the others")


def contact_points(disc):
    """Where one body may touch what it is against on the voxel grid: the
    centres of its sub-cells that lie against the obstacle's surface, taken to
    it (``physics/contact.Points``).  They stand where the obstacle is, and
    touch if there is material: ``points.area`` is the bare area, to be
    weighted by the fill of ``points.cell`` (their sub-cells) for a shape.
    That is -1 for points on another body than the part, whose fill does not
    change and is in the area.

    Nodes and elements are numbered through all bodies, the part's first, and
    of another body only the elements that hold some of it."""
    import scipy.sparse as sp
    from .contact import PENALTY, Points
    study, h, w = disc.study, disc.grid.h, disc.grid.h / disc.cells
    discs = {"": disc, **disc.mates}
    index = {n: i for i, n in enumerate(discs)}
    start = np.cumsum([0] + [d.grid.n_nodes for d in discs.values()])
    first = np.cumsum([0] + [disc.grid.n_elements] + [len(d.active) for d in disc.mates.values()])

    def on(name, e, xi):
        """Interpolation (P, all nodes) at ``xi`` of a body's elements ``e``,
        their global numbers and shape functions."""
        d, local, P = discs[name], shape_functions(xi), len(e)
        N = sp.csr_matrix((local.ravel(), (np.repeat(np.arange(P), 8), (start[index[name]] + d.element_nodes[e]).ravel())),
                          shape=(P, start[-1]))
        return N, first[index[name]] + (e if d is disc else np.searchsorted(d.active, e)), local
    rows = []
    for i, c in enumerate(study.contacts):
        name = c.of.name if c.of is not None else ""
        other = c.against.name if hasattr(c.against, "supports") else None
        me, a = discs[name], disc.symmetry_axis
        x, Q = me.sub_points, me.xi_sub.shape[0]
        gap = c.obstacle.evaluate(x)
        if a is not None:
            image = x.copy()
            image[:, a] = 2.0 * disc.grid.origin[a] - image[:, a]
            if np.abs(c.obstacle.evaluate(image) - gap)[np.abs(gap) < 2 * h].max(initial=0.0) > 1e-6 * h:
                raise ModelError(f"contact {c.name!r}: symmetry={study.domain.symmetry!r} analyses half the part, "
                                 "so the obstacle must be mirror-symmetric too")
        near = (gap >= 0) & (gap < w * (1 - 1e-9))
        if c.within is not None:
            near &= c.within.evaluate(x) <= 0
        if me is not disc:
            near &= me.body_fill.ravel() > 1e-6
        at = np.flatnonzero(near)
        if not at.size:
            raise ModelError(f"contact {c.name!r}: the obstacle's surface does not pass through the domain or along its "
                             "edge, where the part could touch it")
        gap, normal = c.gap(x[at], 1e-4 * h)
        # Past a sharp edge a sub-cell is nearest to the edge, and faces nothing:
        # going on inwards from there, the depth grows slower than the way.
        faces = c.obstacle.evaluate(x[at] - (gap + 0.5 * w)[:, None] * normal) < -0.45 * w
        at, gap, normal = at[faces], gap[faces], normal[faces]
        e, surface = at // Q, x[at] - gap[:, None] * normal
        mate, mate_local, facing = np.full(at.size, -1), np.zeros((at.size, 8)), None
        if other:
            # The element of the other body just under its surface, if it holds some of it.
            o = discs[other]
            cell = np.clip(np.floor((surface - 0.5 * w * normal - o.grid.origin) / h).astype(int), 0,
                           np.array(o.grid.shape) - 1)
            under = cell @ np.array([1, o.grid.shape[0], o.grid.shape[0] * o.grid.shape[1]])
            there = np.isin(under, o.active)
            at, e, surface, normal, under = at[there], e[there], surface[there], normal[there], under[there]
            if not at.size:
                raise ModelError(f"contact {c.name!r}: the body {other!r} has no material at the surface that faces "
                                 "the part; does its box (lo, hi) hold it?")
            facing, mate, mate_local = on(other, under, np.clip((surface - o.centers[under]) / (h / 2.0), -1.0, 1.0))
        N, element, local = on(name, e, np.clip((surface - me.centers[e]) / (h / 2.0), -1.0, 1.0))
        if facing is not None:
            N = N - facing
        else:
            mate, mate_local = mate[:at.size], mate_local[:at.size]
        soft = sum(h / (PENALTY * d.E0) for d in ([me, discs[other]] if other else [me]))
        soft += 1.0 / c.stiffness if c.stiffness else 0.0
        P = at.size
        rows.append((N, normal, np.full(P, 1.0 / soft), np.full(P, c.friction), np.full(P, i), element, local,
                     mate, mate_local, at if me is disc else np.full(P, -1),
                     w * w * (np.ones(P) if me is disc else me.body_fill.ravel()[at])))
    if not rows:
        rows = [(sp.csr_matrix((0, start[-1])), np.zeros((0, 3)), *[np.zeros(0)] * 3, np.zeros(0, int),
                 np.zeros((0, 8)), np.zeros(0, int), np.zeros((0, 8)), np.zeros(0, int), np.zeros(0))]
    normal, k, mu, which, element, local, mate, mate_local, cell, area = (
        np.concatenate([r[j] for r in rows]) for j in range(1, 11))
    points = Points(sp.vstack([r[0] for r in rows]).tocsr(), area, normal, np.zeros(len(k)), k, mu,
                    which, element, local, size=h, mate=mate, mate_local=mate_local)
    points.cell = cell
    return points


def past_domain(shape, values: dict, domain, spacing: float | None = None) -> list[str]:
    """Where ``shape`` reaches past the faces of ``domain``, one sentence in
    all or none: every analysis cuts the shape there.  Faces in
    ``domain.cuts`` are meant to, and are left out.

    The shape is sampled every ``spacing`` (default: a voxel) over each face,
    a twentieth of that outside it, so a shape flush with the face passes, and
    so does a piece narrower than ``spacing`` between the samples.  A ball of
    radius ``-phi`` around a sample inside the shape is inside it too, which
    gives the least distance the shape reaches."""
    lo, hi, h = np.array(domain.lo), np.array(domain.hi), spacing or domain.voxel
    gap = 0.05 * h
    axes = [np.linspace(a, b, int(np.ceil((b - a) / h)) + 1) for a, b in zip(lo, hi)]
    found = []
    for a, name in enumerate("xyz"):
        for end, x in (("lo", lo[a] - gap), ("hi", hi[a] + gap)):
            if f"{name} {end}" in domain.cuts:
                continue
            face = [np.array([x]) if i == a else axes[i] for i in range(3)]
            pts = np.stack(np.meshgrid(*face, indexing="ij"), -1).reshape(-1, 3)
            phi = shape.evaluate(pts, values)
            i = int(np.argmin(phi))
            if phi[i] < 0:
                at = ", ".join(f"{c:.4g}" for j, c in enumerate(pts[i]) if j != a)
                others = ", ".join(n for n in "xyz" if n != name)
                found.append(f"{name} {end} by at least {gap - phi[i]:.2g} mm (near {others} = {at})")
    if not found:
        return []
    return ["the shape reaches past the domain, where it is not analysed but an exported mesh can "
            f"keep part of it: {'; '.join(found)}.  Enlarge the Domain, crop the shape to it, or name the "
            "face in Domain(cuts=...) if the cut is meant"]


@dataclass
class Pieces:
    """What a shape falls into (``Discretization.pieces``).  ``held``: how
    many pieces of the whole part something holds; more than one is no single
    part.  ``lost``: loaded nodes on a piece that nothing holds.  ``others``:
    ``(volume mm^3, held, loaded, its sample points)`` of all but the largest."""
    held: int
    lost: int
    others: list

    @property
    def loose(self) -> list:
        """The volumes (mm^3) of the pieces that nothing holds."""
        return [v for v, held, _, _ in self.others if not held]


class Discretization:
    """``joined`` (load case names): another body's (``jig.Body``), solved
    together with the part; what holds it is checked there."""

    def __init__(self, study: "Study", joined: list | None = None):
        self.study, self.alone = study, joined is None
        refuse_with_bodies(study)
        self.placing_params = placing_params(study)    # refuses design variables
        self.material = study.material
        dom = study.domain
        lo, hi = np.array(dom.lo), np.array(dom.hi)
        self.sym_factor = 1.0
        if dom.symmetry:  # analyse the upper half only
            a = AXES[dom.symmetry]
            lo[a] = 0.5 * (lo[a] + hi[a])
            self.sym_factor = 2.0
        self.grid = VoxelGrid.covering(lo, hi, dom.voxel)
        self.nodes = self.grid.node_coords()
        self.centers = self.grid.element_centers()
        self.edof = self.grid.element_dofs()
        self.element_nodes = self.edof[:, ::3] // 3                            # (Ne, 8)
        # The physics of the study, in the order they run (physics/base.py).
        self.physics = study_physics(study)
        # state -> (source nodes, sink nodes) that material must connect, put
        # there by the physics that have them; see ``unsupported_loads``.
        self.load_paths: dict[str, tuple] = {}
        # Per node (Nn,), the size of what other physics put into heat
        # conduction and elasticity in the last run (``base.INPUTS``).
        self.inputs: dict[str, np.ndarray] = {}
        self.has_elasticity = any("displacement" in p.provides for p in self.physics)
        self.ndof = 3 * self.grid.n_nodes
        # D0 = E0 * D_hat in grid axes, from any ElasticMaterial.
        self.E0, D_hat = self.material.elasticity()
        self.ke, self.B0, self.D_hat = hex8_stiffness(self.grid.h, D_hat)
        self.D0 = self.E0 * self.D_hat
        s = study.settings
        self.penal, self.emin = s.penal, s.emin
        h = self.grid.h
        # Finite-cell model (explicit shapes).
        self.cells = int(s.cells)
        if self.cells < 1:
            raise ModelError("Settings.cells must be at least 1")
        self.K_sub, self.xi_sub, B_sub = subcell_stiffness(h, self.D_hat, self.cells)
        self.DB_sub = np.einsum("ab,qbi->qai", self.D0, B_sub)               # (Q, 6, 24)
        self.sub_points = (self.centers[:, None, :]
                           + self.xi_sub[None] * (h / 2.0)).reshape(-1, 3)    # (Ne*Q, 3)
        # Half-width of the inside/outside ramp at sub-cell points, mm (see
        # ``inside``): one sub-cell by default.
        self.projection_width = s.projection_width * h / self.cells
        # Density model (topology optimization).
        self.K_el = self.ke[None]                                              # (1, 24, 24)
        self.DB_el = (self.D0 @ self.B0)[None]                                 # (1, 6, 24)
        self.incl_fill, self.incl_scale, self.incl_fill_el, self.incl_scale_el = \
            self._inclusion_fields(study.inclusions)
        #: Supports and loads the grid could not place well, one sentence each.
        self.warnings: list[str] = []
        self._region_cache: dict[int, np.ndarray] = {}
        # Load cases: names in order of first use; F is one load vector per case.
        self.cases = joined or load_case_names(
            [*study.loads, *(ld for b in study.bodies for ld in b.loads)], study.conditions)
        #: The other elastic bodies, by name (``physics/joined.py``).
        self.mates = {b.name: self._body(b) for b in study.bodies}
        # springs: each DOF's spring stiffness (N/mm), None without Spring supports
        self.contact = contact_points(self) if study.nonlinear else None
        #: What stands in for the contacts: they carry a reaction as a spring does.
        base = self.contact.base() if self.contact is not None else np.zeros(self.ndof)
        self.contact_base, *theirs = np.split(base, np.cumsum([d.ndof for d in [self, *self.mates.values()]])[:-1])
        for d, b in zip(self.mates.values(), theirs):
            d.contact_base = b
        self.preload = np.zeros((len(self.cases), self.ndof))
        #: Bolts to other bodies, (axis, k, (nodes, shares), body, (nodes, shares)),
        #: and the DOFs they pull on, here and there.
        self.ties, self.tied = [], np.zeros(self.ndof, bool)
        if self.has_elasticity:
            self.fixed, self.F, self.springs = self._boundary_conditions()     # F: (C, ndof)
        else:
            self.fixed, self.F, self.springs = np.zeros(0, int), np.zeros((len(self.cases), self.ndof)), None
        for d in self.mates.values():
            d._check_held(np.union1d(d.fixed, np.flatnonzero(d.contact_base + d.tied + (
                0 if d.springs is None else d.springs))))
        mask = np.ones(self.ndof, bool)
        mask[self.fixed] = False
        self.free = np.flatnonzero(mask)
        from ..responses import StressResponse
        for r in study.responses():
            if hasattr(r, "case"):
                self.response_cases(r)   # refuse unknown cases up front
            if isinstance(r, StressResponse):
                self._check_reads(r)     # and stress responses with no sample

    def _body(self, body) -> "Discretization":
        """``body`` on a grid of its own, whose voxels continue the part's."""
        from ..study import Domain
        own = body.study(self.study).domain
        o, h, a = self.grid.origin, self.grid.h, self.symmetry_axis
        lo = o + h * np.floor((np.array(own.lo) - o) / h + 1e-6)
        hi = o + h * np.ceil((np.array(own.hi) - o) / h - 1e-6)
        if a is not None:
            lo[a] = 2 * o[a] - hi[a]
        d = Discretization(body.study(self.study, Domain(tuple(lo), tuple(hi), h, own.symmetry)), self.cases)
        phi = body.shape.evaluate(d.sub_points)
        d.body_fill = d.inside(phi)[0].reshape(d.grid.n_elements, -1)
        d.active = np.flatnonzero(d.body_fill.max(1) > 1e-6)
        if not d.active.size:
            raise ModelError(f"body {body.name!r}: its box (lo, hi) holds none of its shape")
        return d

    def response_cases(self, response) -> list[int]:
        """Indices of the load cases a response reads: its ``case``, or every
        case.  A response that reads one (``Response.one_case``, such as a
        ``Displacement``) must name it when there are several."""
        case = response.case
        if case:
            if case not in self.cases:
                raise ModelError(f"response {response.label!r} asks for load case {case!r}; the "
                                 f"study's cases are {self.cases}")
            return [self.cases.index(case)]
        if response.one_case and len(self.cases) > 1:
            raise ModelError(f"response {response.label!r}: the study has load cases {self.cases}; "
                             f"give case=... (one {response.kind} per case to limit all of them)")
        return list(range(len(self.cases)))

    def inside(self, phi: np.ndarray, shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """How much of a sub-cell is inside the shape, from the SDF ``phi`` at
        its centre, and the derivative.

        The fill is ``H(-phi / w)`` with ``w`` = ``projection_width`` (one
        sub-cell by default) and ``H`` the integral of the hat function on
        [-1, 1]: 0 below -1, 1 above 1, a C1 piecewise quadratic between.
        Hats one sample apart sum to exactly 1, so the fills of a column of
        samples add up to a function that is *linear* in the position of a
        face across them: volume follows the geometry exactly, and every
        response is C1 in the design parameters, even where a face lines up
        with the samples (which is where round-number designs sit).  A
        sub-cell half a sub-cell inside the surface is 7/8 full.

        ``shift`` moves the ramp out by ``shift * w``; stress samples use 1, so
        a point on the surface counts fully.

        This is adapted from the finite cell method, whose sharp 0/1
        indicator is not differentiable in the design parameters (theory
        (5.2), §13.4).  It assumes ``|grad phi| = 1`` near the surface; where
        it is less (polynomial blends in generated shapes; theory §13.2 item 13) the ramp
        is wider than ``w``: material reads partly empty and void near it
        partly full, which can bridge a thin gap.  Shapes that are not
        distances should divide by their slope, as ``BSplineField`` does."""
        w = self.projection_width
        u = np.clip(shift - phi / w, -1.0, 1.0)
        H = np.where(u < 0, 0.5 * (1 + u) ** 2, 1 - 0.5 * (1 - u) ** 2)
        return H, -(1.0 - np.abs(u)) / w

    def _inclusion_fields(self, inclusions):
        """Fill ``beta`` (Ne, Q) of the inclusions at the sub-cells and the
        stiffness weight ``m`` (Ne, Q) they put there, E_incl / E0 (theory
        (5.6)); and their element means for the density model, ``beta_e``
        and ``m_e`` (the fill-weighted mean modulus ratio).  Where
        inclusions overlap the stiffer one wins.  Without inclusions all
        four are None, and the models are unchanged."""
        if not inclusions:
            return None, None, None, None
        Ne, Q = self.grid.n_elements, self.xi_sub.shape[0]
        beta, m = np.zeros(Ne * Q), np.zeros(Ne * Q)
        names = set()
        # Which inclusion each sub-cell holds, for ``inclusion_property``.
        self._inclusions = sorted(inclusions, key=lambda i: i.modulus())
        self._incl_which = np.full(Ne * Q, -1)
        for k, inc in enumerate(self._inclusions):                    # stiffest last: it wins
            if inc.name in names:
                raise ModelError(f"two inclusions are both named {inc.name!r}")
            names.add(inc.name)
            # The part's smoothed fill (5.2), not a sharp inside test.  In an
            # insert's hole the two fills then add up to one across the wall,
            # so the bond has no soft layer; and a face through sub-cell
            # centres (a round-number tie) does not jump a whole sub-cell.
            b, _ = self.inside(inc.shape.evaluate(self.sub_points))
            ratio = inc.modulus() / self.E0
            m = np.where(b > 0, ratio, m)
            self._incl_which[b > 0] = k
            beta = np.maximum(beta, b)
        if not beta.any():
            names = ", ".join(sorted(names))
            raise ModelError(f"inclusions {names} lie outside the analysed domain")
        beta, m = beta.reshape(Ne, Q), m.reshape(Ne, Q)
        beta_e = beta.mean(1)
        m_e = np.where(beta_e > 0, (beta * m).sum(1) / np.maximum(beta.sum(1), 1e-300), 0.0)
        return beta, m, beta_e, m_e

    def inclusion_property(self, of_material) -> np.ndarray:
        """``of_material(material)`` (a number or an array) of the inclusion in
        each sub-cell, (Ne, Q, ...); zero where there is none."""
        vals = np.stack([np.asarray(of_material(i.material), float) for i in self._inclusions])
        out = np.zeros((self._incl_which.size,) + vals.shape[1:])
        inside = self._incl_which >= 0
        out[inside] = vals[self._incl_which[inside]]
        return out.reshape(self.incl_fill.shape + vals.shape[1:])

    def inclusion_weights(self, ratio):
        """``(m, m_e)`` for a property other than stiffness: the inclusions'
        over the part's at each sub-cell (Ne, Q), and its fill-weighted mean
        per element (Ne,), as ``incl_scale`` and ``incl_scale_el`` are for
        stiffness.  ``ratio(material)`` gives it; None without inclusions."""
        if self.incl_fill is None:
            return None
        m, beta = self.inclusion_property(ratio), self.incl_fill
        return m, np.where(self.incl_fill_el > 0,
                           (beta * m).sum(1) / np.maximum(beta.sum(1), 1e-300), 0.0)

    # -- regions ---------------------------------------------------------------
    def _select(self, region: "Region", mirrored: bool = False) -> np.ndarray:
        """Grid nodes inside the selector (with ``mirrored``: nodes whose mirror
        image is inside it).  Thin selectors (a face) can fall between node
        layers when the grid does not line up with them; then the nearest
        layer, within half a voxel, is taken instead.  With a symmetry plane
        that fallback looks at the whole model, both halves, so a region on
        the mirrored side is not snapped onto the plane."""
        key = ("distance", id(region))
        if key not in self._region_cache:
            d_h = region.selector.evaluate(self.nodes)
            d_m = (region.selector.evaluate(self._mirrored_nodes())
                   if self.symmetry_axis is not None else None)
            self._region_cache[key] = (d_h, d_m)
        d_h, d_m = self._region_cache[key]
        both = [d for d in (d_h, d_m) if d is not None]
        tol = 1e-6 + 0.01 * self.grid.h
        if not any(np.any(d <= tol) for d in both):
            nearest = min(float(d.min()) for d in both)
            if nearest <= 0.5 * self.grid.h:
                tol = nearest + 0.01 * self.grid.h
        return (d_m if mirrored else d_h) <= tol

    def _snap(self, region: "Region") -> float:
        """How far (mm) the nodes taken for ``region`` are from it: 0 unless
        it fell between node layers (``_select``)."""
        self._select(region)
        d = min(float(d.min()) for d in self._region_cache[("distance", id(region))] if d is not None)
        return d if d > 1e-6 + 0.01 * self.grid.h else 0.0

    def _one_layer(self, region: "Region") -> np.ndarray:
        """Which grid nodes (a mask) a support in ``region`` may hold.  A thin
        region midway between two node layers is as near to both, and holding
        both would stop the part from turning there: a pin would be a clamp.
        One layer is kept: the one deeper in the material the study starts
        from, else the one nearer the symmetry plane or the origin.  (Loads
        keep both, which puts them where the region is.)"""
        key = ("one_layer", id(region))
        if key not in self._region_cache:
            keep = np.ones(self.grid.n_nodes, bool)
            h, snap = self.grid.h, self._snap(region)
            on = np.flatnonzero(self._select(region) | (self._select(region, mirrored=True)
                                                        if self.symmetry_axis is not None else False))
            # Midway between layers a region less than h/4 thick is over 3h/8 from each.
            if snap > 0.375 * h and on.size:
                depth = self.study.geometry.evaluate(self.nodes[on], self.study.initial_values())
                for a in range(3):
                    at = self.nodes[:, a]
                    layers = np.unique(np.round((at[on] - self.grid.origin[a]) / h).astype(int))
                    if len(layers) != 2 or layers[1] - layers[0] != 1:
                        continue
                    n = np.round((at - self.grid.origin[a]) / h).astype(int)
                    first, second = (float(depth[n[on] == k].mean()) for k in layers)
                    drop = layers[0] if second < first - 1e-6 * h else layers[1]
                    keep &= n != drop
            self._region_cache[key] = keep
        return self._region_cache[key]

    def held_nodes(self, region: "Region") -> np.ndarray:
        """The grid nodes a ``Fixed`` support in ``region`` holds."""
        nodes = self.region_nodes(region, allow_mirrored=True)
        return nodes[self._one_layer(region)[nodes]]

    def _middle(self, region: "Region") -> np.ndarray:
        """The centroid of ``region`` within the whole part's domain: what an
        even share per node pulls through as the grid is refined.

        By quadrature on the grid's own lattice, 1/6 of a voxel apart, with
        the fill of (5.2), so a region and its mirror image get mirrored
        centroids to round-off.  Where the nodes of the region lie in one
        layer on it, that layer's position is kept: a face is a face."""
        m, h = 6, self.grid.h
        off = (np.arange(m) + 0.5) / m - 0.5
        sub = h * np.stack(np.meshgrid(off, off, off, indexing="ij"), -1).reshape(-1, 3)
        total, moment = 0.0, np.zeros(3)
        for flip in ((False, True) if self.symmetry_axis is not None else (False,)):
            def image(x):
                if flip:
                    x = x.copy()
                    x[..., self.symmetry_axis] = 2.0 * self.grid.origin[self.symmetry_axis] \
                        - x[..., self.symmetry_axis]
                return x
            near = self.centers[region.selector.evaluate(image(self.centers)) <= (0.87 + 1.0 / m) * h]
            if not len(near):
                continue
            x = image(near[:, None] + sub).reshape(-1, 3)
            u = np.clip(-region.selector.evaluate(x) * m / h, -1.0, 1.0)
            share = np.where(u < 0, 0.5 * (1 + u) ** 2, 1 - 0.5 * (1 - u) ** 2)
            total, moment = total + share.sum(), moment + share @ x
        pts = self._region_points(region)[2]
        if total <= 0:
            return pts.mean(0)
        return moment / total

    def _line_of_action(self, region: "Region", pts: np.ndarray, force) -> np.ndarray | None:
        """The point an even ``force`` on ``region`` pulls through, or None
        where an even share on its nodes ``pts`` does already (within 0.02
        voxels across the force)."""
        key = ("middle", id(region))
        if key not in self._region_cache:
            mid, own, h = self._middle(region), pts.mean(0), self.grid.h
            if self._snap(region) == 0.0:
                flat = np.ptp(pts, axis=0) < 1e-6 * h
                mid = np.where(flat, own, mid)
            self._region_cache[key] = np.where(np.abs(mid - own) < 1e-6 * h, own, mid)
        mid = self._region_cache[key]
        F = np.asarray(force, float)
        size = np.linalg.norm(F)
        if size == 0 or np.linalg.norm(np.cross(mid - pts.mean(0), F)) <= 0.02 * self.grid.h * size:
            return None
        return mid

    def region_nodes(self, region: "Region", allow_mirrored: bool = False) -> np.ndarray:
        """Grid nodes inside ``region``.  With a symmetry plane, a region that
        lies wholly on the mirrored side selects nothing here; that is allowed
        (its mirror image is the analysed one) only if ``allow_mirrored``."""
        key = id(region)
        if key not in self._region_cache:
            self._region_cache[key] = np.flatnonzero(self._select(region))
        nodes = self._region_cache[key]
        if nodes.size == 0:
            mirrored = self.symmetry_axis is not None and np.any(self._select(region, mirrored=True))
            if not (mirrored and allow_mirrored):
                where = " (it lies on the mirrored side of the symmetry plane)" if mirrored else ""
                raise ModelError(f"region {region.name!r} selects no grid nodes{where}; "
                                 "enlarge its selector or refine the voxel size")
        return nodes

    @property
    def symmetry_axis(self) -> int | None:
        sym = self.study.domain.symmetry
        return AXES[sym] if sym else None

    def _mirrored_nodes(self) -> np.ndarray:
        a = self.symmetry_axis
        m = self.nodes.copy()
        m[:, a] = 2.0 * self.grid.origin[a] - m[:, a]
        return m

    def region_weights(self, region: "Region") -> tuple[np.ndarray, np.ndarray]:
        """Nodes of ``region`` in the analysed model and the share of a load
        spread evenly over the *full* region that each one carries.  Without
        symmetry the shares are 1/n.  With it, n counts the mirrored nodes
        too and nodes on the plane carry half, so the analysed half takes
        exactly its part of the load wherever the region sits."""
        nodes = self.region_nodes(region, allow_mirrored=True)
        a = self.symmetry_axis
        if a is None:
            return nodes, np.full(nodes.size, 1.0 / nodes.size)
        on_plane = self._on_plane()
        mirror_sel = self._select(region, mirrored=True) & ~on_plane
        n_full = nodes.size + int(mirror_sel.sum())
        w = np.where(on_plane[nodes], 0.5, 1.0) / n_full
        return nodes, w

    def mean_weights(self, region: "Region") -> np.ndarray:
        """``w`` (Nn,) such that ``w @ x`` is the mean over ``region`` of a
        scalar nodal field ``x``, the region's mirror image included under
        symmetry (a scalar is the same on both sides)."""
        here, there, pts = self._region_points(region)
        w = np.zeros(self.grid.n_nodes)
        w[here] += 1.0 / len(pts)
        w[there] += 1.0 / len(pts)
        return w

    def stress_mask(self, margin: float, within=None) -> np.ndarray:
        """1.0 for elements counted in stress responses, 0.0 for those whose
        centre is within ``margin`` mm of a support or load node, or outside
        the shape ``within``."""
        key = ("stress_mask", float(margin), id(within))
        if key not in self._region_cache:
            keep = np.ones(self.grid.n_elements)
            if margin > 0:
                from scipy.spatial import cKDTree
                bc = [self.region_nodes(at, allow_mirrored=True) for s in self.study.supports
                      for at in (s.region, getattr(s, "sleeve", None)) if at is not None]
                bc += [self.region_nodes(ld.region, allow_mirrored=True) for ld in self.study.loads]
                bc += [np.flatnonzero(self.tied.reshape(-1, 3).any(1))]      # and bolts from another body
                bc = np.unique(np.concatenate(bc))
                if bc.size:
                    d, _ = cKDTree(self.nodes[bc]).query(self.centers)
                    keep[d <= margin] = 0.0
            if within is not None:
                keep[within.evaluate(self.centers) > 0] = 0.0
            self._region_cache[key] = keep
        return self._region_cache[key]

    def _check_reads(self, r) -> None:
        """Refuse a stress response whose mask leaves no element.  Its value
        would be the aggregate of no samples, 0/0."""
        if self.stress_mask(r.ignore_near_bcs, r.within).any():
            return
        head = f"stress response {r.label!r} reads no element: "
        near = f"within ignore_near_bcs = {r.ignore_near_bcs:g} mm of a support or load"
        if r.within is None:
            raise ModelError(f"{head}every element centre is {near}.  Lower ignore_near_bcs")
        if (r.within.evaluate(self.centers) <= 0).any():
            raise ModelError(f"{head}every element centre inside `within` is {near}.  "
                             "Lower ignore_near_bcs or enlarge `within`")
        if self.symmetry_axis is not None:
            a = self.symmetry_axis
            image = self.centers.copy()
            image[:, a] = 2.0 * self.grid.origin[a] - image[:, a]
            if (r.within.evaluate(image) <= 0).any():
                raise ModelError(f"{head}`within` lies on the mirrored side of the symmetry plane.  "
                                 "Move it to its mirror image, on the analysed side")
        raise ModelError(f"{head}`within` holds no element centre of the {self.grid.h:g} mm grid.  "
                         "Enlarge it, move it into the domain or refine the voxel size")

    def mean_displacement_vector(self, region: "Region", direction, point=None) -> np.ndarray:
        """``l`` such that ``l @ u`` is the mean displacement of ``region``
        along ``direction``.  With a symmetry plane the mean is over the
        *full* region: nodes of its mirror image count too (their
        displacement is the mirror of the analysed one), nodes on the plane
        once.

        With ``point``, ``l @ u`` is the displacement of that point tied to
        the region as an RBE3 reference point: ``l`` is the nodal force
        pattern of a unit force along ``direction`` at ``point``
        (``remote_nodal_forces``), by reciprocity (theory manual (7.3a))."""
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        if point is not None:
            here, there, pts = self._region_points(region)
            f = remote_nodal_forces(pts, point, d, (0.0, 0.0, 0.0))
            l = np.zeros(self.ndof)
            flip = np.ones(3)
            if self.symmetry_axis is not None:
                flip[self.symmetry_axis] = -1.0   # an image node moves as the mirror of its source
            for i in range(3):
                l[3 * here + i] += f[:here.size, i]
                l[3 * there + i] += flip[i] * f[here.size:, i]
            return l
        half = np.zeros(self.grid.n_nodes, bool)
        half[self.region_nodes(region, allow_mirrored=True)] = True
        l = np.zeros(self.ndof)
        a = self.symmetry_axis
        if a is None:
            for i in range(3):
                l[3 * np.flatnonzero(half) + i] = d[i] / half.sum()
            return l
        mirror = self._select(region, mirrored=True) & ~self._on_plane()
        n_full = int(half.sum() + mirror.sum())
        for i in range(3):
            sign = -1.0 if i == a else 1.0   # the mirror image moves the other way along the axis
            l[3 * np.arange(self.grid.n_nodes) + i] = d[i] * (half + sign * mirror) / n_full
        return l

    def reaction_vector(self, region: "Region", direction, about=None) -> np.ndarray:
        """``l`` such that ``l @ (F - K u)`` is the reaction the part puts on
        the supports in ``region``: the force along ``direction``, or with
        ``about`` the moment about the axis through it along ``direction``
        (theory manual (7.5)).  ``l`` is zero off the held DOFs.

        Each node's weight is the unit vector ``d`` for a force, and
        ``d x (x - about)`` for a moment, since d . ((x - about) x R) =
        R . (d x (x - about)).  With a symmetry plane the reaction at a
        node's mirror image is the mirror of its own, so an image at x'
        adds ``flip(w(x'))``.  A node on the plane is its own image: its
        in-plane reaction (half of it in the analysed model) counts twice,
        and its normal one is left out: by symmetry the full part's is zero,
        and the analysed half's belongs to the plane's constraint."""
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)

        def weights(x):
            if about is None:
                return np.broadcast_to(d, x.shape)
            return np.cross(d, x - np.asarray(about, float))

        l = np.zeros((self.grid.n_nodes, 3))
        here = self._select(region)
        l[here] += weights(self.nodes[here])
        a = self.symmetry_axis
        if a is not None:
            there = self._select(region, mirrored=True)
            flip = np.ones(3)
            flip[a] = -1.0
            l[there] += flip * weights(self._mirrored_nodes()[there])
            here = here | there
        held = np.zeros(self.ndof, bool)
        held[self.fixed] = True
        held |= (self.contact_base > 0) | self.tied
        if self.springs is not None:   # a spring's force is F - K u at its node too
            held |= self.springs > 0
        if a is not None:   # the plane's own normal constraint is not a support
            held[3 * np.flatnonzero(self._on_plane()) + a] = False
        if not held.reshape(-1, 3)[here].any():
            raise ModelError(f"region {region.name!r} holds no supported nodes, so it carries no "
                             "reaction; give it a support's region")
        return l.ravel() * held

    def _on_plane(self) -> np.ndarray:
        a = self.symmetry_axis
        return np.abs(self.nodes[:, a] - self.grid.origin[a]) < 1e-9

    def unsupported_loads(self, fill: np.ndarray, solid: float = 0.05) -> int:
        """How many loaded nodes reach no support through material: the
        load-path test of a shape check (theory §12.2).

        Material is the elements at least ``solid`` full, the threshold that
        anchors a stress reading (``surface_von_mises``).  Two elements are
        joined when they share a node.  A node counts as supported if a
        ``Fixed`` or ``Spring`` holds it; the symmetry plane's normal
        constraint does not count, and with symmetric supports the half
        model is connected exactly when the whole part is.  The voxel model
        cannot see a missing load path itself: its void stiffness and
        partly full elements still carry some load.

        The sources of other physics (``load_paths``) count the same way: a
        heat source that no material joins to a sink is as lost as a load."""
        lost = sum(self.unreached(fill, *path, solid) for path in self.load_paths.values())
        if "heat_input" in self.inputs:
            lost += self._lost_input(fill, "heat_input", self.load_paths["temperature"][1], solid)
        if not self.has_elasticity:
            return lost
        held, loaded = self._held_and_loaded()
        if "force_input" in self.inputs:
            lost += self._lost_input(fill, "force_input", held, solid)
        return lost + self.unreached(fill, loaded, held, solid)

    def _held_and_loaded(self) -> tuple[np.ndarray, np.ndarray]:
        """The nodes (n,) that something holds, other than the symmetry
        plane, and those that a load acts on."""
        n = self.grid.n_nodes
        held = np.zeros(self.ndof, bool)
        held[self.fixed] = True
        held |= (self.contact_base > 0) | self.tied
        if self.springs is not None:
            held |= self.springs > 0
        a = self.symmetry_axis
        if a is not None:
            held[3 * np.flatnonzero(self._on_plane()) + a] = False
        return held.reshape(-1, 3).any(1), np.abs(self.F).reshape(len(self.F), n, 3).max(axis=(0, 2)) > 0

    def _solid(self) -> tuple[np.ndarray, tuple]:
        """Which sub-cells of the shape last analysed hold material, as a box
        of them, and where in it each of ``sub_points`` is."""
        m, shape = self.cells, tuple(self.cells * int(k) for k in self.grid.shape)
        at = tuple(np.floor((self.sub_points - np.asarray(self.grid.origin)) * m / self.grid.h).astype(int).T)
        solid = np.zeros(shape, bool)
        solid[at] = self._sdf_memo[2] < 0
        return solid, at

    def necks(self, ends: dict, width: float) -> dict[str, float]:
        """Which of ``ends`` (name -> its solid) hang by a neck narrower than
        ``width`` mm, and how wide at most it is: no ball that large gets from
        there to any other end through the shape last analysed.  Read on the
        sub-cell samples, so to about one of them.  The ends' own solids are
        not judged: a ball that touches one has reached it."""
        if self._sdf_memo is None or len(ends) < 2:
            return {}
        from scipy import ndimage
        solid, at = self._solid()
        w = self.grid.h / self.cells
        most = max(int(np.ceil(0.5 * width / w + 0.5)), 1)           # layers from the middle to the surface
        box = np.pad(solid, most + 1)
        a = self.symmetry_axis
        if a is not None:                    # the modelled half starts at the plane
            box = np.moveaxis(box, a, 0)
            box[:most + 1] = box[most + 1:2 * most + 2][::-1]
            box = np.moveaxis(box, 0, a)
        depth = ndimage.distance_transform_edt(box)
        reach = {}
        for name, shape in ends.items():
            mine = np.zeros(box.shape, bool)
            mine[tuple(k + most + 1 for k in at)] = shape.evaluate(self.sub_points) < 0
            if mine.any():
                reach[name] = ndimage.distance_transform_edt(~mine)
        out = {}
        for k in range(1, most + 1):
            if 2 * (k - 1) * w >= width:
                break
            label, _ = ndimage.label(depth >= k)
            seen = {n: set(np.unique(label[d <= k])) - {0} for n, d in reach.items()}
            for n in seen:
                if n not in out and not any(seen[n] & seen[o] for o in seen if o != n):
                    out[n] = 2 * (k - 1) * w
        return out

    def pieces(self) -> "Pieces | None":
        """What the shape last analysed falls into, read on its sub-cell
        samples (theory §12.2): two sub-cells are joined when they share a
        face.  The voxel model joins what shares a node, so it carries force
        across any gap thinner than an element.  None without elasticity, or
        before a shape was analysed."""
        if self._sdf_memo is None or not self.has_elasticity:
            return None
        from scipy import ndimage
        m = self.cells
        solid, at = self._solid()
        label, count = ndimage.label(solid)
        # A node is on the pieces that its eight sub-cells belong to.
        i = np.rint((self.nodes - np.asarray(self.grid.origin)) * m / self.grid.h).astype(int)
        padded = np.pad(label, 1)
        round_node = np.stack([padded[tuple((i + 1 - np.array(o)).T)] for o in np.ndindex(2, 2, 2)], 1)   # (n, 8)
        held, loaded = self._held_and_loaded()
        holds, carries = np.zeros(count + 1, bool), np.zeros(count + 1, bool)
        holds[round_node[held].ravel()] = True
        carries[round_node[loaded].ravel()] = True
        holds[0] = carries[0] = False
        size = np.bincount(label.ravel(), minlength=count + 1) * (self.grid.h / m) ** 3
        twice = np.ones(count + 1, int)
        a = self.symmetry_axis
        if a is not None:                    # what does not reach the plane is there twice
            twice[1:] = 2
            twice[np.unique(np.take(label, 0, axis=a))] = 1
        order = np.argsort(-size[1:]) + 1
        lost = int((loaded & ~(holds[round_node].any(1)) & (round_node > 0).any(1)).sum())
        return Pieces(int(twice[holds].sum()), lost, [
            (float(size[k] * twice[k]), bool(holds[k]), bool(carries[k]),
             self.sub_points[label[at] == k]) for k in order[1:20]])

    def record_inputs(self, states: dict) -> None:
        """Keep what ``unsupported_loads`` needs of a run's ``INPUTS``."""
        n = self.grid.n_nodes
        self.inputs = {k: np.abs(np.asarray(states[k])).reshape(len(states[k]), n, -1).max(axis=(0, 2))
                       for k in INPUTS if k in states}

    def _lost_input(self, fill, name: str, held: np.ndarray, solid: float) -> int:
        """``unreached`` for the input of another physics.  It follows the
        shape, so some of it always lands on the empty side of the surface:
        nodes that touch no material count only if together they take more
        than 5% of it."""
        size = self.inputs[name]
        touches = np.zeros(self.grid.n_nodes, bool)
        touches[self.element_nodes[np.asarray(fill, float).ravel() >= solid]] = True
        lost = self.unreached(fill, (size > 1e-6 * size.max()) & touches, held, solid)
        outside = (size > 0) & ~touches
        if size[outside].sum() > 0.05 * size.sum():
            lost += int(outside.sum())
        return lost

    def unreached(self, fill: np.ndarray, loaded: np.ndarray, held: np.ndarray,
                  solid: float = 0.05) -> int:
        """How many of the ``loaded`` nodes (a mask) reach no ``held`` node
        through elements at least ``solid`` full.  Elasticity asks it of
        loads and supports, heat conduction of sources and sinks."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        n = self.grid.n_nodes
        el = self.element_nodes[np.asarray(fill, float).ravel() >= solid]          # (Nm, 8)
        rows = el.ravel()
        cols = np.repeat(el[:, 0], el.shape[1])
        _, label = connected_components(coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n)),
                                        directed=False)
        in_material = np.zeros(n, bool)
        in_material[rows] = True
        supported = np.unique(label[held & in_material])
        return int(np.count_nonzero(loaded & ~(in_material & np.isin(label, supported))))

    def stress_measure(self, response) -> StressMeasure:
        """A ``StressResponse``'s measure for this study's material."""
        return response.measure(self.material)

    def at_samples(self, kind: str, T: np.ndarray) -> np.ndarray:
        """A nodal field (C, Nn) at the stress samples, (C, Ne, S)."""
        return np.asarray(T)[:, self.element_nodes] @ self._sample_functions(kind).T

    def from_samples(self, kind: str, grad: np.ndarray) -> np.ndarray:
        """The transpose of ``at_samples``: (C, Ne, S) to (C, Nn)."""
        per = grad @ self._sample_functions(kind)
        return np.stack([np.bincount(self.element_nodes.ravel(), g.ravel(), minlength=self.grid.n_nodes)
                         for g in per])

    def _sample_functions(self, kind):
        return shape_functions(self.xi_sub if kind == "shape" else np.zeros((1, 3)))

    def surface_von_mises(self, shape, values: dict, u: np.ndarray, fill: np.ndarray,
                          thermal: tuple | None = None) -> np.ndarray:
        """``surface_stress`` of von Mises stress."""
        return self.surface_stress(shape, values, u, fill, VON_MISES, thermal)

    def surface_stress(self, shape, values: dict, u: np.ndarray, fill: np.ndarray,
                       measure: StressMeasure, thermal: tuple | None = None,
                       hot: tuple | None = None) -> np.ndarray:
        """Peak of a stress ``measure`` in each element (Ne,) for an explicit
        shape.

        Stress is sampled at the sub-cell centres inside the material.  Samples
        within one sub-cell of the surface are first moved onto the surface
        along the SDF gradient (staying inside their element), so the peak is
        read where it occurs rather than half a sub-cell below.

        Only elements whose eight nodes all touch some material (an element
        with ``fill`` >= 5%) are read.  A node held only by the void stiffness
        (1e-6) moves arbitrarily, so the strain of an element that reaches
        such a node means nothing (say, one past the end of a bolt boss,
        reaching into the head clearance); its neighbours cover the same
        surface.  5% fill already makes a node ~1e4 times stiffer than void.

        That is stiff enough to mean something, not to be accurate: an
        element under 25% full is read after ``Slivers`` has put its outer
        nodes where the well-filled elements under the surface carry them.

        No gradients: this is what responses *report*; their differentiable
        aggregates are recalibrated to it.

        ``u`` may hold one displacement per load case, (C, ndof); the result
        is then (C, Ne), and the geometry is evaluated once for all of them.
        ``thermal``: ``(rise, D_alpha)``, the temperature above stress-free at
        the elements' nodes (C, Ne, 8) and the stress per kelvin (6,), taken
        off the stress of the strain (``ThermalExpansion``).  ``hot``: the
        temperature itself (C, Nn) and the ``Thermal`` whose strength table
        the measure is divided by."""
        u = np.asarray(u)
        if u.ndim == 2:
            surf = self._surface_points(shape, values, fill)
            return np.stack([self._surface_measure(surf, uc, measure,
                                                   None if thermal is None else (thermal[0][c], thermal[1]),
                                                   None if hot is None else (hot[0][c], hot[1]))
                             for c, uc in enumerate(u)])
        return self._surface_measure(self._surface_points(shape, values, fill), u, measure)

    _surface_memo = _sdf_memo = _sliver_memo = None

    def remember_sdf(self, shape, values: dict, phi: np.ndarray) -> None:
        """Keep ``shape``'s SDF at ``sub_points``, which the stress at its
        surface needs again."""
        self._sdf_memo = shape, dict(values), phi

    def _sdf_at_samples(self, shape, values: dict) -> np.ndarray:
        if self._sdf_memo is not None:
            of, at, phi = self._sdf_memo
            if of is shape and at == values:
                return phi
        return shape.evaluate(self.sub_points, values)

    def _surface_points(self, shape, values, fill):
        """The geometry part of ``surface_stress``: which elements can be
        read, and where the samples near the surface move to.  The last answer
        is kept: each stress measure of one run asks for the same points."""
        values, fill = dict(values), np.array(fill)
        if self._surface_memo is not None:
            of, at, with_fill, points = self._surface_memo
            if of is shape and at == values and np.array_equal(with_fill, fill):
                return points
        h, Q = self.grid.h, self.xi_sub.shape[0]
        node_ids = self.edof[:, ::3] // 3                                    # (Ne, 8)
        anchored = np.zeros(self.grid.n_nodes, bool)
        anchored[node_ids[np.asarray(fill) >= 0.05].ravel()] = True
        readable = anchored[node_ids].all(axis=1)
        pts = self.sub_points
        phi = self._sdf_at_samples(shape, values)
        near = np.abs(phi) < h / self.cells
        idx = np.flatnonzero(near)
        el = xi = None
        if idx.size:
            p, eps = pts[idx], 1e-3 * h
            n = np.stack([(shape.evaluate(p + eps * e, values) - shape.evaluate(p - eps * e, values))
                          for e in np.eye(3)], 1) / (2 * eps)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            el = idx // Q
            xi = np.clip((p - phi[idx, None] * n - self.centers[el]) / (h / 2.0), -1.0, 1.0)
        counted = (phi <= 0) | near
        slivers = Slivers(self, fill, phi.reshape(-1, Q), readable & counted.reshape(-1, Q).any(axis=1),
                          lambda x: shape.evaluate(x, values))
        at = np.broadcast_to(self.xi_sub, (len(fill), Q, 3)).copy()
        if idx.size:
            at.reshape(-1, 3)[idx] = xi
        slivers.points = at[slivers.els]                        # where their samples are read
        points = readable, counted, idx, el, xi, slivers
        self._surface_memo = (shape, values, fill, points)
        return points

    def _corrected(self, slivers, u):
        """``slivers.correct(u)``, kept for the other stress measures of the
        run: they read the same load cases again."""
        if self._sliver_memo is None or self._sliver_memo[0] is not slivers:
            self._sliver_memo = slivers, []
        kept = self._sliver_memo[1]
        for of, answer in kept:
            if np.array_equal(of, u):
                return answer
        kept.append((u.copy(), slivers.correct(u)))
        return kept[-1][1]

    def _surface_measure(self, surf, u, measure, thermal=None, hot=None):
        readable, counted, idx, el, xi, slivers = surf
        Q = self.xi_sub.shape[0]
        u, quad = self._corrected(slivers, u)
        # Only the elements that are read, numbered among themselves.
        on = np.flatnonzero(readable & counted.reshape(-1, Q).any(axis=1))
        number = np.full(len(readable), -1)
        number[on] = np.arange(on.size)
        if idx.size:
            use = number[el] >= 0
            el, xi = number[el[use]], xi[use]
            idx = el * Q + idx[use] % Q
        ue = u[self.edof[on]]
        sig = np.tensordot(ue, self.DB_sub, ([1], [2])).reshape(-1, 6)
        if idx.size:
            sig[idx] = stress_at(ue[el], xi, self.grid.h, self.D0)
        if slivers.els.size:
            at = (number[slivers.els][:, None] * Q + np.arange(Q)).ravel()
            sig[at] += slivers.strain(quad, slivers.points).reshape(-1, 6) @ self.D0.T

        def at_points(nodal):                       # (Ne, 8) at the samples, moved as they are
            nodal = nodal[on]
            at = (nodal @ shape_functions(self.xi_sub).T).ravel()
            if idx.size:
                at[idx] = np.einsum("na,na->n", shape_functions(xi), nodal[el])
            return at
        if thermal is not None:
            sig -= at_points(thermal[0])[:, None] * thermal[1]
        vm = measure.value(sig, floor=0.0)
        if hot is not None:
            vm /= hot[1].strength_factor(at_points(np.asarray(hot[0])[self.element_nodes]))
        vm *= counted.reshape(-1, Q)[on].ravel()
        peak = np.zeros(len(readable))
        peak[on] = vm.reshape(-1, Q).max(axis=1, initial=0.0)
        return peak

    # -- supports and loads ------------------------------------------------------
    def _boundary_conditions(self):
        a = self.symmetry_axis
        if a is not None:
            self._check_symmetric()
        fixed = [np.zeros(0, int)]
        springs = np.zeros(self.ndof)
        for s in self.study.supports:
            if hasattr(s, "stiffness"):   # Spring: an even share of the stiffness per node
                nodes, w = self.region_weights(s.region)
                if s.anchor is not None:
                    self._tie(s, nodes, w)
                    continue
                for i, k in enumerate(s.stiffness):
                    springs[3 * nodes + i] += k * w
                    for c, case in enumerate(self.cases):
                        self.preload[c, 3 * nodes + i] += s.preload_in(case)[i] * w
                continue
            nodes = self.held_nodes(s.region)
            snap = self._snap(s.region)
            if snap > 0.1 * self.grid.h:
                self.warnings.append(
                    f"support {s.region.name!r} lies between the grid's nodes and is held on the "
                    f"nearest, {snap:.3g} mm from it; a voxel size that puts nodes on it is more exact")
            for ax in s.dofs:
                fixed.append(3 * nodes + AXES[ax])
        base = self.contact_base
        if self.alone and not any(f.size for f in fixed) and not springs.any() and not base.any() and not self.ties:
            raise ModelError("no supports: the structure is free to move")
        self.fixed_by_supports = np.unique(np.concatenate(fixed))
        if a is not None:  # mirror plane: no normal displacement
            fixed.append(3 * np.flatnonzero(self._on_plane()) + a)
        held = np.unique(np.concatenate(fixed))
        if self.alone:
            self._check_held(np.union1d(held, np.flatnonzero(springs + base)))
        on_plane = self._on_plane() if a is not None else None
        F = np.zeros((len(self.cases), self.ndof))
        for ld in self.study.loads:
            k = self.cases.index(ld.case)
            if hasattr(ld, "total") and self._line_of_action(
                    ld.region, self._region_points(ld.region)[2], ld.total) is None:
                # Force: an even share per node
                nodes, w = self.region_weights(ld.region)
                for i in range(3):
                    F[k, 3 * nodes + i] += ld.total[i] * w
                continue
            here, _, f_here, _ = self._full_part_forces(ld)
            if on_plane is not None:   # the mirror half carries the other half
                f_here = f_here * np.where(on_plane[here], 0.5, 1.0)[:, None]
            for i in range(3):
                F[k, 3 * here + i] += f_here[:, i]
        return held, F, (springs if springs.any() else None)

    def _tie(self, s, nodes, w) -> None:
        """A ``Spring`` whose other end is on another body."""
        if s.anchor_on.name not in self.mates:
            raise ModelError(f"spring {s.region.name!r} is anchored on the body {s.anchor_on.name!r}, which no "
                             "contact of the study names; only the part's own springs can be anchored on a body")
        mate = self.mates[s.anchor_on.name]
        there, wt = mate.region_weights(s.anchor)
        # Half a bolt on the symmetry plane; none here if it is all on the other side.
        if abs(w.sum() - wt.sum()) > 1e-9:
            raise ModelError(f"spring {s.region.name!r} and its anchor {s.anchor.name!r} do not lie the same way "
                             "about the symmetry plane")
        for i, k in enumerate(s.stiffness):
            if not (k and w.sum()):
                continue
            self.ties.append((i, k * w.sum(), (nodes, w / w.sum()), s.anchor_on.name, (there, wt / wt.sum())))
            self.tied[3 * nodes + i] = mate.tied[3 * there + i] = True
            for key in [k for k in mate._region_cache if isinstance(k, tuple) and k[0] == "stress_mask"]:
                del mate._region_cache[key]
            for c, case in enumerate(self.cases):
                self.preload[c, 3 * nodes + i] += s.preload_in(case)[i] * w
                mate.preload[c, 3 * there + i] -= s.preload_in(case)[i] * wt

    def _check_held(self, fixed: np.ndarray) -> None:
        check_held(self.nodes, fixed, self.grid.h, self.study.supports)

    def _region_points(self, region):
        """A region's nodes on the whole part: ``here``, analysed nodes in it;
        ``there``, analysed nodes whose mirror image (off the plane) is in it;
        and the positions of all of them, (here.size + there.size, 3), the
        images at their mirrored positions."""
        here = self.region_nodes(region, allow_mirrored=True)
        pts, there = self.nodes[here], np.zeros(0, int)
        if self.symmetry_axis is not None:
            there = np.flatnonzero(self._select(region, mirrored=True) & ~self._on_plane())
            pts = np.vstack([pts, self._mirrored_nodes()[there]])
        return here, there, pts

    def _full_part_forces(self, ld):
        """The nodal forces of a load on the whole part: ``(here, there,
        f_here, f_there)``, where ``here`` are analysed nodes in the region
        and ``there`` analysed nodes whose mirror image (off the plane) is in
        it, each with the force on it (or on its image) in the whole part."""
        here, there, pts = self._region_points(ld.region)
        if hasattr(ld, "total"):
            f = np.tile(np.asarray(ld.total) / len(pts), (len(pts), 1))
            mid = self._line_of_action(ld.region, pts, ld.total)
            if mid is not None:
                try:
                    f = remote_nodal_forces(pts, mid, ld.total, (0.0, 0.0, 0.0))
                except ModelError:      # nodes in a line, or one: they carry no moment
                    text = (f"force on {ld.region.name!r} pulls {np.linalg.norm(mid - pts.mean(0)):.3g} mm "
                            "off its region's middle: too few nodes in it; refine the voxel size")
                    if text not in self.warnings:
                        self.warnings.append(text)
        else:
            f = remote_nodal_forces(pts, ld.point, ld.force, ld.moment)
        return here, there, f[:here.size], f[here.size:]

    def _check_symmetric(self):
        """A symmetry plane analyses half the part and mirrors it, so it is
        only valid if the supports and every load case are mirror-symmetric
        as a whole.  A load on one side only, or a force across the plane,
        would be silently replaced by a symmetric pair: refuse instead."""
        a, sym = self.symmetry_axis, self.study.domain.symmetry
        on_plane = self._on_plane()
        hint = (f"symmetry={sym!r} analyses half the part and mirrors it, so loads and supports "
                f"must be mirror-symmetric about the plane {sym} = {self.grid.origin[a]:g}")
        flip = np.ones(3)
        flip[a] = -1.0                                     # a force seen from the other side
        for case in self.cases:
            loads = [ld for ld in self.study.loads if ld.case == case]
            here, there = np.zeros((self.grid.n_nodes, 3)), np.zeros((self.grid.n_nodes, 3))
            for ld in loads:
                if not (self._select(ld.region).any() or self._select(ld.region, mirrored=True).any()):
                    continue  # region_nodes reports this case
                h_ids, t_ids, f_h, f_t = self._full_part_forces(ld)
                here[h_ids] += f_h
                there[t_ids] += f_t * flip
                plane = on_plane[h_ids]
                there[h_ids[plane]] += f_h[plane] * flip   # its own mirror image
            scale = max(np.abs(here).max(), np.abs(there).max(), 1e-30)
            if np.abs(here - there).max() > 1e-9 * scale:
                names = ", ".join(ld.region.name for ld in loads)
                which = f"the loads of case {case!r}" if case else "the loads"
                raise ModelError(f"{hint}; {which} ({names}) are not.  Add the mirror image of "
                                 "each one-sided load, or analyse the full part (symmetry=None)")
        springs = [s for s in self.study.supports if hasattr(s, "stiffness")]
        here, there = np.zeros((self.grid.n_nodes, 3)), np.zeros((self.grid.n_nodes, 3))
        for s in springs:   # a node's stiffness against its image's (stiffness does not flip)
            h_ids, t_ids, pts = self._region_points(s.region)
            k = np.asarray(s.stiffness) / len(pts)
            here[h_ids] += k
            there[t_ids] += k
            there[h_ids[on_plane[h_ids]]] += k
        if np.abs(here - there).max(initial=0.0) > 1e-9 * max(np.abs(here).max(initial=0.0), 1e-30):
            names = ", ".join(s.region.name for s in springs)
            raise ModelError(f"{hint}; the springs ({names}) are not.  Add the mirror image of "
                             "each one-sided spring, or analyse the full part")
        for ax in "xyz":
            h_sel = np.zeros(self.grid.n_nodes, bool)
            m_sel = np.zeros(self.grid.n_nodes, bool)
            for s in self.study.supports:
                if ax in s.dofs and not hasattr(s, "stiffness"):
                    keep = self._one_layer(s.region)
                    h_sel |= self._select(s.region) & keep
                    m_sel |= self._select(s.region, mirrored=True) & keep
            if not np.array_equal(h_sel, m_sel):
                names = [s.region.name for s in self.study.supports]
                raise ModelError(f"{hint}; the supports ({', '.join(names)}) are not.  Add the "
                                 "mirror image of each one-sided support, or analyse the full part")
