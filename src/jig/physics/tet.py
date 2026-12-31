"""Linear elasticity on 10-node tetrahedra: the body-fitted model of ``validate``.

The element is the textbook quadratic tetrahedron (Zienkiewicz, Taylor &
Zhu 2013), as CalculiX's C3D10 and Ansys's SOLID187: isoparametric, so
edges may be curved, integrated with the 4-point Gauss rule.  Node order
is Abaqus's and CalculiX's: corners 0-3, then the midside nodes of edges
0-1, 1-2, 2-0, 0-3, 1-3, 2-3.  Voigt order is jig's, [xx, yy, zz, yz, xz,
xy] with engineering shear, as in ``fem.py``.

Stress is reported two ways (theory manual §11.3):

* at the Gauss points, where it is most accurate;
* averaged at the nodes: each element's Gauss values extrapolated to its
  corners by the linear field through them, midside nodes taking the mean
  of their two corners, then the plain mean over the elements sharing a
  node.  This is the "averaged nodal" stress Ansys and OptiStruct plot.

The stiffness is assembled into the free-DOF block and factored by
``sparse.py``'s factors (PARDISO's double/single/out-of-core ladder, or
SuperLU), the same as the voxel model's.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..errors import ModelError
from .sparse import make_factor, pardiso_start_mode, resolve_solver

# Midside node k (4..9) sits on the edge between corners EDGES[k - 4].
EDGES = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])

# 4-point Gauss rule, exact for quadratics: one point near each corner, at
# volume coordinates (a, b, b, b) and permutations; weight 1/24 each (the
# reference tetrahedron's volume is 1/6).
_A = (5 + 3 * np.sqrt(5)) / 20
_B = (5 - np.sqrt(5)) / 20
GAUSS_L = np.full((4, 4), _B) + np.eye(4) * (_A - _B)     # row g: volume coordinates of point g
GAUSS_XI = GAUSS_L[:, 1:]                                 # natural coordinates (xi, eta, zeta)
GAUSS_W = np.full(4, 1.0 / 24.0)

# Volume coordinates in terms of natural ones: L0 = 1 - xi - eta - zeta, L1..L3 = xi, eta, zeta.
_DL = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)   # dL_k / dxi_j


def volume_coordinates(xi: np.ndarray) -> np.ndarray:
    xi = np.asarray(xi, float)
    return np.concatenate([1.0 - xi.sum(-1, keepdims=True), xi], -1)


def shape_functions(xi: np.ndarray) -> np.ndarray:
    """N (..., 10) at natural points ``xi`` (..., 3)."""
    L = volume_coordinates(xi)
    corners = L * (2 * L - 1)
    mids = 4 * L[..., EDGES[:, 0]] * L[..., EDGES[:, 1]]
    return np.concatenate([corners, mids], -1)


def shape_derivatives(xi: np.ndarray) -> np.ndarray:
    """dN/dxi (..., 10, 3) at natural points ``xi`` (..., 3)."""
    L = volume_coordinates(xi)
    corners = (4 * L - 1)[..., :, None] * _DL                                 # (..., 4, 3)
    a, b = EDGES[:, 0], EDGES[:, 1]
    mids = 4 * (L[..., a, None] * _DL[b] + L[..., b, None] * _DL[a])          # (..., 6, 3)
    return np.concatenate([corners, mids], -2)


_DN_GAUSS = shape_derivatives(GAUSS_XI)          # (4, 10, 3)
_N_GAUSS = shape_functions(GAUSS_XI)             # (4, 10)


@dataclass(eq=False)
class TetMesh:
    """A mesh of 10-node tetrahedra: ``nodes`` (N, 3) in mm, ``tets`` (E, 10)."""

    nodes: np.ndarray
    tets: np.ndarray

    def __post_init__(self):
        self.nodes = np.asarray(self.nodes, float)
        self.tets = np.asarray(self.tets, np.int64)
        if self.tets.ndim != 2 or self.tets.shape[1] != 10:
            raise ModelError("tets must be (E, 10): 10-node tetrahedra")

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_elements(self) -> int:
        return len(self.tets)

    def element_dofs(self) -> np.ndarray:
        """(E, 30): three DOFs per node, ``3 * node + axis``, nodes in element order."""
        return (3 * self.tets[:, :, None] + np.arange(3)).reshape(-1, 30)

    def jacobians(self, xi: np.ndarray | None = None):
        """Jacobian determinants (E, G) and dN/dx (E, G, 10, 3) at natural
        points ``xi`` (G, 3), the Gauss points by default."""
        dN = _DN_GAUSS if xi is None else shape_derivatives(np.asarray(xi, float))
        X = self.nodes[self.tets]                                   # (E, 10, 3)
        J = np.einsum("eai,gaj->egij", X, dN)                        # dx_i / dxi_j
        det = np.linalg.det(J)
        dNdx = np.einsum("gaj,egji->egai", dN, np.linalg.inv(J))
        return det, dNdx

    def volumes(self) -> np.ndarray:
        """Each element's volume (E,), by the 4-point rule (exact for straight edges)."""
        det, _ = self.jacobians()
        return det @ GAUSS_W

    def reoriented(self) -> "TetMesh":
        """The same mesh with every element of negative corner volume
        mirrored (corners 1 and 2 swapped, with their midside nodes)."""
        tets = self.tets.copy()
        neg = self.corner_volumes() < 0
        tets[neg] = tets[neg][:, [0, 2, 1, 3, 6, 5, 4, 7, 9, 8]]
        return TetMesh(self.nodes, tets)

    def corner_volumes(self) -> np.ndarray:
        """Signed volumes of the straight tetrahedra through each element's corners."""
        X = self.nodes[self.tets[:, :4]]
        return np.einsum("ei,ei->e", X[:, 1] - X[:, 0],
                         np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0])) / 6.0


def tet10_from_tet4(nodes: np.ndarray, tets: np.ndarray) -> TetMesh:
    """Add a node at the middle of every edge of a 4-node mesh, shared
    between the elements that share the edge.  Elements with negative
    volume are reoriented."""
    nodes = np.asarray(nodes, float)
    tets = np.asarray(tets, np.int64).copy()
    X = nodes[tets]
    vol = np.einsum("ei,ei->e", X[:, 1] - X[:, 0], np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 0]))
    flip = vol < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    edges = np.sort(tets[:, EDGES], axis=-1).reshape(-1, 2)          # (6E, 2)
    uniq, inv = np.unique(edges, axis=0, return_inverse=True)
    mid = 0.5 * (nodes[uniq[:, 0]] + nodes[uniq[:, 1]])
    ids = len(nodes) + inv.reshape(-1, 6)
    return TetMesh(np.vstack([nodes, mid]), np.hstack([tets, ids]))


# Faces of the element: corners, then midside nodes in the order a-b, b-c,
# c-a, wound so that the normal points out of the element.
FACES = np.array([[0, 2, 1, 6, 5, 4],      # opposite corner 3
                  [0, 1, 3, 4, 8, 7],      # opposite corner 2
                  [0, 3, 2, 7, 9, 6],      # opposite corner 1
                  [1, 2, 3, 5, 9, 8]])     # opposite corner 0

# Degree-4 rule on the triangle (Dunavant 1985): area coordinates, weights
# summing to 1/2 (the reference triangle's area).
_D1, _D2 = 0.445948490915965, 0.091576213509771
TRI_L = np.array([[1 - 2 * _D1, _D1, _D1], [_D1, 1 - 2 * _D1, _D1], [_D1, _D1, 1 - 2 * _D1],
                  [1 - 2 * _D2, _D2, _D2], [_D2, 1 - 2 * _D2, _D2], [_D2, _D2, 1 - 2 * _D2]])
TRI_W = 0.5 * np.array([0.223381589678011] * 3 + [0.109951743655322] * 3)


def triangle_functions(L: np.ndarray):
    """6-node triangle: N (Q, 6) and dN/d(s, t) (Q, 6, 2) at area coordinates
    L (Q, 3), with s = L1, t = L2, L0 = 1 - s - t."""
    corners = L * (2 * L - 1)
    e = np.array([[0, 1], [1, 2], [2, 0]])
    N = np.concatenate([corners, 4 * L[:, e[:, 0]] * L[:, e[:, 1]]], 1)
    dL = np.array([[-1, -1], [1, 0], [0, 1]], float)
    dc = (4 * L - 1)[:, :, None] * dL
    dm = 4 * (L[:, e[:, 0], None] * dL[e[:, 1]] + L[:, e[:, 1], None] * dL[e[:, 0]])
    return N, np.concatenate([dc, dm], 1)


def boundary_faces(mesh: "TetMesh") -> tuple[np.ndarray, np.ndarray]:
    """Faces on the boundary of the mesh: node ids (F, 6) in ``FACES`` order,
    wound outward, and the element each belongs to (F,)."""
    local = mesh.tets[:, FACES]                                    # (E, 4, 6)
    key = np.sort(local[:, :, :3], axis=-1).reshape(-1, 3)
    _, inv, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    once = count[inv.ravel()] == 1
    return local.reshape(-1, 6)[once], np.repeat(np.arange(mesh.n_elements), 4)[once]


def face_loads(nodes: np.ndarray, faces: np.ndarray, traction) -> np.ndarray:
    """Consistent nodal forces (N * 3,) of a traction on 6-node faces:
    f_a = int N_a t dA, by the degree-4 rule.  ``traction(x, n)`` gives the
    traction (Q, 3) in MPa at points x (Q, 3) with outward unit normals n."""
    N, dN = triangle_functions(TRI_L)
    X = nodes[faces]                                               # (F, 6, 3)
    x = np.einsum("qa,fai->fqi", N, X)
    ds = np.einsum("qa,fai->fqi", dN[:, :, 0], X)
    dt = np.einsum("qa,fai->fqi", dN[:, :, 1], X)
    nA = np.cross(ds, dt)                                          # normal times area scale
    area = np.linalg.norm(nA, axis=-1)
    n = nA / area[..., None]
    t = np.asarray(traction(x.reshape(-1, 3), n.reshape(-1, 3)), float).reshape(x.shape)
    f = np.einsum("qa,fqi,fq,q->fai", N, t, area, TRI_W)
    out = np.zeros((len(nodes), 3))
    np.add.at(out, faces.ravel(), f.reshape(-1, 3))
    return out.ravel()


def face_points(nodes: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The degree-4 rule on 6-node faces: the shape functions (Q, 6), the
    points (F, Q, 3) and the area each stands for (F, Q), mm^2."""
    N, dN = triangle_functions(TRI_L)
    X = nodes[faces]
    nA = np.cross(np.einsum("qa,fai->fqi", dN[:, :, 0], X), np.einsum("qa,fai->fqi", dN[:, :, 1], X))
    return N, np.einsum("qa,fai->fqi", N, X), np.linalg.norm(nA, axis=-1) * TRI_W


def add_film(mesh: "TetMesh", ke: np.ndarray, faces: np.ndarray, h: float | np.ndarray) -> None:
    """Add a film of coefficient ``h``, mW/(mm^2 K), a number or one per
    point of ``face_points`` (F, Q), on the boundary ``faces`` to the element
    matrices ``ke`` (E, 10, 10): int h N_a N_b dA, consistent.  (Lumped, it
    read a cooled bore 5 K of 108 K off.)"""
    N, _, dA = face_points(mesh.nodes, faces)
    m = np.einsum("qa,qb,fq->fab", N, N, h * dA)
    every, owner = boundary_faces(mesh)
    at = {tuple(f): e for f, e in zip(every[:, :3].tolist(), owner)}
    el = np.array([at[tuple(f)] for f in faces[:, :3].tolist()])
    local = np.argmax(mesh.tets[el][:, None, :] == faces[:, :, None], axis=2)          # (F, 6)
    np.add.at(ke, (el[:, None, None], local[:, :, None], local[:, None, :]), m)


def face_areas(nodes: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area of each 6-node face (F,), curved faces included."""
    _, dN = triangle_functions(TRI_L)
    X = nodes[faces]
    nA = np.cross(np.einsum("qa,fai->fqi", dN[:, :, 0], X), np.einsum("qa,fai->fqi", dN[:, :, 1], X))
    return np.linalg.norm(nA, axis=-1) @ TRI_W


def box_tets(lo, hi, n) -> tuple[np.ndarray, np.ndarray]:
    """A 4-node mesh of the box [lo, hi] with n = (nx, ny, nz) cubes along
    each axis, each split into Kuhn's six tetrahedra about its main
    diagonal, so neighbouring cubes share their face triangulations."""
    lo, hi, n = np.asarray(lo, float), np.asarray(hi, float), np.asarray(n, int)
    axes = [np.linspace(lo[a], hi[a], n[a] + 1) for a in range(3)]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)

    def nid(i, j, k):
        return (i * (n[1] + 1) + j) * (n[2] + 1) + k

    i, j, k = (g.ravel() for g in np.meshgrid(*[np.arange(m) for m in n], indexing="ij"))
    tets = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        step = np.zeros(3, int)
        path = [nid(i, j, k)]
        for a in perm:
            step[a] = 1
            path.append(nid(i + step[0], j + step[1], k + step[2]))
        tets.append(np.stack(path, 1))
    return nodes, np.concatenate(tets)


def strain_matrices(dNdx: np.ndarray) -> np.ndarray:
    """B (..., 6, 30) from dN/dx (..., 10, 3), jig's Voigt order."""
    dx, dy, dz = dNdx[..., 0], dNdx[..., 1], dNdx[..., 2]
    z = np.zeros_like(dx)
    rows = [(dx, z, z), (z, dy, z), (z, z, dz), (z, dz, dy), (dz, z, dx), (dy, dx, z)]
    return np.stack([np.stack(r, -1).reshape(dx.shape[:-1] + (30,)) for r in rows], -2)


def element_stiffness(mesh: TetMesh, D: np.ndarray, elements: slice | np.ndarray = slice(None)):
    """Element stiffness matrices (E, 30, 30) for elasticity ``D`` (6, 6),
    MPa, or one per element (E, 6, 6)."""
    sub = TetMesh(mesh.nodes, mesh.tets[elements])
    det, dNdx = sub.jacobians()
    if np.any(det <= 0):
        raise ModelError(f"{int(np.sum(np.any(det <= 0, 1)))} tetrahedra are inverted "
                         "(Jacobian <= 0 at a Gauss point)")
    B = strain_matrices(dNdx)                                        # (E, 4, 6, 30)
    Dw = np.asarray(D, float)
    if Dw.ndim == 3:
        Dw = Dw[elements][:, None]
    # w D B first, then one product per element over all its Gauss points'
    # rows: some 30 times as fast as one einsum over the four factors.
    DB = (det * GAUSS_W)[..., None, None] * (Dw @ B)
    rows = (len(B), -1, B.shape[-1])                                 # (E, 24, 30)
    return B.reshape(rows).transpose(0, 2, 1) @ DB.reshape(rows)


# Extrapolation from the 4 Gauss points to the 4 corners: the linear field
# with those Gauss values, sigma = sum_k L_k c_k, evaluated at corner k is c_k.
_GAUSS_TO_CORNER = np.linalg.inv(GAUSS_L)


class TetField:
    """Forces and stresses of displacements on a ``TetMesh``.

    ``D``: elasticity (6, 6) in MPa, or one per element (E, 6, 6) (an
    inclusion of another material)."""

    CHUNK = 20_000      # elements per block when forming element matrices

    def __init__(self, mesh: TetMesh, D: np.ndarray):
        self.mesh, self.D = mesh, np.asarray(D, float)
        self.ndof, self.edof = 3 * mesh.n_nodes, mesh.element_dofs()

    def apply(self, u: np.ndarray) -> np.ndarray:
        """``K u`` (ndof,) of the elements alone (no springs), all DOFs; the
        element matrices are formed again block by block rather than kept."""
        out = np.zeros(self.ndof)
        for i in range(0, self.mesh.n_elements, self.CHUNK):
            s = slice(i, i + self.CHUNK)
            ke = element_stiffness(self.mesh, self.D, s)
            np.add.at(out, self.edof[s].ravel(),
                      np.einsum("eij,ej->ei", ke, u[self.edof[s]]).ravel())
        return out

    def gauss_stress(self, u: np.ndarray, thermal: np.ndarray | None = None) -> np.ndarray:
        """Stress (E, 4, 6) at the Gauss points, MPa.  ``thermal``: the
        thermal stress there, ``D alpha (T - T_0)``, taken off."""
        out = np.empty((self.mesh.n_elements, 4, 6))
        for i in range(0, self.mesh.n_elements, self.CHUNK):
            s = slice(i, i + self.CHUNK)
            _, dNdx = TetMesh(self.mesh.nodes, self.mesh.tets[s]).jacobians()
            eps = np.einsum("egiq,eq->egi", strain_matrices(dNdx), u[self.edof[s]])
            D = self.D[s] if self.D.ndim == 3 else self.D
            out[s] = np.einsum("...ij,egj->egi", D, eps) if self.D.ndim == 2 else \
                np.einsum("eij,egj->egi", D, eps)
        return out if thermal is None else out - thermal

    def nodal_stress(self, u: np.ndarray):
        """``nodal_average`` of the Gauss-point stress for displacements ``u``."""
        return nodal_average(self.mesh, self.gauss_stress(u))


class TetElastic(TetField):
    """Assemble, solve and recover stress on a ``TetMesh``.

    ``fixed``: held DOFs.  ``springs``: each DOF's stiffness to the ground
    (N/mm, (ndof,)) or None.  ``links``: pairs of elements that touch
    (``sparse.FreeBlockPattern``)."""

    def __init__(self, mesh: TetMesh, D: np.ndarray, fixed: np.ndarray,
                 springs: np.ndarray | None = None, solver: str | None = None, extra: tuple | None = None,
                 links: np.ndarray | None = None):
        super().__init__(mesh, D)
        self.fixed = np.unique(np.asarray(fixed, np.int64))
        free = np.ones(self.ndof, bool)
        free[self.fixed] = False
        self.free = np.flatnonzero(free)
        self.springs = None if springs is None else np.asarray(springs, float)
        if self.fixed.size == 0 and self.springs is None:
            raise ModelError("no supports: the structure is free to move")
        self.solver = resolve_solver(solver)
        self._factor = make_factor(self.solver, self.edof, self.free, self.ndof, None,
                                   pardiso_start_mode(), links)
        self.refactor(self.springs, extra)

    def refactor(self, springs: np.ndarray | None, extra: tuple | None = None) -> None:
        """Factor again with other ``springs``, and ``extra`` element matrices
        added (``sparse.FreeBlockPattern``)."""
        self.springs = springs
        self._factor.pattern.extra = extra
        entries = np.concatenate([
            element_stiffness(self.mesh, self.D, slice(i, i + self.CHUNK)).ravel()
            for i in range(0, self.mesh.n_elements, self.CHUNK)])
        self._factor.factor(entries, self.springs)

    def solve(self, F: np.ndarray) -> np.ndarray:
        """Displacements (ndof,) or (C, ndof) for loads ``F`` of the same
        shape; zero at the held DOFs."""
        F = np.asarray(F, float)
        rhs = np.atleast_2d(F)[:, self.free]
        u = np.zeros((rhs.shape[0], self.ndof))
        u[:, self.free] = self._factor.solve(rhs.T).T if rhs.shape[0] > 1 else \
            self._factor.solve(rhs[0])[None]
        return u[0] if F.ndim == 1 else u

    def solve_free(self, r: np.ndarray) -> np.ndarray:
        """``K^-1 r`` on the free DOFs, (free.size,), springs included."""
        return self._factor.solve(r)


def at_gauss(mesh: TetMesh, x: np.ndarray) -> np.ndarray:
    """A nodal field ``x`` (N,) at the Gauss points, (E, 4)."""
    return x[mesh.tets] @ _N_GAUSS.T


def thermal_load(mesh: TetMesh, stress: np.ndarray) -> np.ndarray:
    """The nodal loads (3 N,) of a thermal stress (E, 4, 6) at the Gauss
    points: the integral of ``B^T D alpha (T - T_0)``."""
    det, dNdx = mesh.jacobians()
    fe = np.einsum("egia,egi,eg->ea", strain_matrices(dNdx), stress, det * GAUSS_W)
    return np.bincount(mesh.element_dofs().ravel(), fe.ravel(), minlength=3 * mesh.n_nodes)


class TetConduction:
    """Steady heat conduction on a ``TetMesh``, one temperature per node,
    with the same quadratic element and 4-point rule (CalculiX's C3D10 in a
    ``*HEAT TRANSFER`` step).

    ``k`` (3,) or (E, 3): conductivity along the grid axes, mW/(mm K).
    ``fixed``: nodes held at a temperature.  ``film``: each node's
    conductance to the ambient, mW/K, (N,) or None.  ``surface_films``: pairs
    (boundary faces, coefficient) as ``add_film`` takes them."""

    def __init__(self, mesh: TetMesh, k: np.ndarray, fixed: np.ndarray,
                 film: np.ndarray | None = None, solver: str | None = None, surface_films: list = ()):
        self.mesh, self.n = mesh, mesh.n_nodes
        self.fixed = np.unique(np.asarray(fixed, np.int64))
        self.film = film
        det, dNdx = mesh.jacobians()
        if np.any(det <= 0):
            raise ModelError("a tetrahedron is inverted (Jacobian <= 0 at a Gauss point)")
        k = np.broadcast_to(np.asarray(k, float), (mesh.n_elements, 3))
        self.ke = np.einsum("egai,ei,egbi,eg->eab", dNdx, k, dNdx, det * GAUSS_W, optimize=True)
        for faces, h in surface_films:
            add_film(mesh, self.ke, faces, h)
        self.free = np.setdiff1d(np.arange(self.n), self.fixed)
        self.solver = resolve_solver(solver)
        self._factor = None
        if self.free.size:
            self._factor = make_factor(self.solver, mesh.tets, self.free, self.n, None,
                                       pardiso_start_mode())
            self._factor.factor(self.ke.ravel(), film)

    def apply(self, T: np.ndarray) -> np.ndarray:
        """``K T`` of the elements and their ``surface_films``, without ``film``, (N,)."""
        fe = np.einsum("eab,eb->ea", self.ke, T[self.mesh.tets])
        return np.bincount(self.mesh.tets.ravel(), fe.ravel(), minlength=self.n)

    def solve(self, q: np.ndarray, held: np.ndarray) -> np.ndarray:
        """Temperatures (C, N) for nodal powers ``q`` (C, N), mW, with the
        fixed nodes at ``held`` (N,)."""
        T = np.zeros((len(q), self.n))
        T[:, self.fixed] = held[self.fixed]
        if self._factor is not None:
            r = (q - self.apply(T[0]))[:, self.free]
            T[:, self.free] = np.stack([self._factor.solve(b) for b in r])
        return T


def nodal_average(mesh: TetMesh, gauss: np.ndarray):
    """Averaged nodal values (N, k) of Gauss-point values (E, 4, k), and each
    element's own nodal values (E, 10, k) before averaging: the Gauss values
    extrapolated to the corners by the linear field through them, midside
    nodes the mean of their two corners, then the plain mean over the
    elements sharing each node.  Nodes in no element get NaN."""
    corner = np.einsum("kg,egi->eki", _GAUSS_TO_CORNER, gauss)                # (E, 4, k)
    mid = 0.5 * (corner[:, EDGES[:, 0]] + corner[:, EDGES[:, 1]])
    per = np.concatenate([corner, mid], 1)                                     # (E, 10, k)
    idx = mesh.tets.ravel()
    total = np.zeros((mesh.n_nodes, gauss.shape[-1]))
    np.add.at(total, idx, per.reshape(-1, gauss.shape[-1]))
    count = np.bincount(idx, minlength=mesh.n_nodes)
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = total / count[:, None]
    return avg, per
