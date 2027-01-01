"""Linear-elastic finite elements on a regular voxel grid (immersed / fictitious domain).

The geometry is never meshed.  Each 8-node hexahedron's stiffness is a sum of
fixed basis matrices ``K_e = E * sum_q s_eq K_q`` with per-element weights
``s_eq``.  Two models use this:

* **Density** (topology optimization): one basis matrix, the full element
  stiffness, weighted by the SIMP interpolation ``emin + (1-emin) rho**p``.
* **Finite cell** (analysing an explicit shape): the element is split into
  ``c**3`` sub-cells; ``K_q`` integrates the stiffness over sub-cell ``q``
  and ``s_eq`` says whether that sub-cell is inside the material.  So a cell
  the surface cuts gets the stiffness of the material it actually holds,
  where it holds it, with no penalization.

Sensitivities use the adjoint method: one extra linear solve per response,
reusing the same factorization as the forward solve; the backends pass every
response's right-hand side to ``solve_rhs`` at once.  The sparse solver
(PARDISO when installed, otherwise SuperLU) is chosen in ``sparse.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..errors import ModelError
from .. import kernels
from .sparse import make_factor, pardiso_start_mode, resolve_solver

# Local node order (natural coordinates) for the hexahedron.
_NODES = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                   [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)


def elasticity_matrix(E: float, nu: float) -> np.ndarray:
    """6x6 isotropic D in Voigt order [xx, yy, zz, yz, xz, xy] (engineering shear)."""
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] = lam + 2 * mu
    D[np.arange(3, 6), np.arange(3, 6)] = mu
    return D


def shape_functions(xi: np.ndarray) -> np.ndarray:
    """The trilinear N_a at natural points ``xi`` (..., 3): (..., 8)."""
    return 0.125 * np.prod(1.0 + _NODES * np.asarray(xi, float)[..., None, :], axis=-1)


def shape_gradients(xi: np.ndarray, h: float) -> np.ndarray:
    """d(N_a)/dx at natural points ``xi`` (..., 3) of a cube of side h: (..., 8, 3)."""
    xi = np.asarray(xi, float)[..., None, :]          # (..., 1, 3)
    f = 1.0 + _NODES * xi                             # (..., 8, 3)
    dN = np.stack([_NODES[:, 0] * f[..., 1] * f[..., 2],
                   _NODES[:, 1] * f[..., 0] * f[..., 2],
                   _NODES[:, 2] * f[..., 0] * f[..., 1]], -1)
    return dN * (0.125 * 2.0 / h)                     # d(xi)/dx = 2/h


def strain_matrix(xi: np.ndarray, h: float) -> np.ndarray:
    """Strain-displacement matrices (..., 6, 24) at natural points ``xi`` (..., 3)."""
    dN = shape_gradients(xi, h)
    dx, dy, dz = dN[..., 0], dN[..., 1], dN[..., 2]    # (..., 8)
    z = np.zeros_like(dx)
    rows = [(dx, z, z), (z, dy, z), (z, z, dz), (z, dz, dy), (dz, z, dx), (dy, dx, z)]
    return np.stack([np.stack(r, -1).reshape(dx.shape[:-1] + (24,)) for r in rows], -2)


def stress_at(ue: np.ndarray, xi: np.ndarray, h: float, D: np.ndarray) -> np.ndarray:
    """Voigt stress (N, 6) at one natural point per row: element nodal
    displacements ``ue`` (N, 24), points ``xi`` (N, 3), elasticity ``D``."""
    dN = shape_gradients(xi, h)                                   # (N, 8, 3)
    g = np.einsum("nai,naj->nij", ue.reshape(-1, 8, 3), dN)       # du_i / dx_j
    eps = np.stack([g[:, 0, 0], g[:, 1, 1], g[:, 2, 2], g[:, 1, 2] + g[:, 2, 1],
                    g[:, 0, 2] + g[:, 2, 0], g[:, 0, 1] + g[:, 1, 0]], 1)
    return eps @ D.T


def _B(xi: np.ndarray, h: float) -> np.ndarray:
    """Strain-displacement matrix (6x24) of a cube of side h at natural point xi."""
    return strain_matrix(xi, h)


def unit_elasticity(elastic) -> np.ndarray:
    """Unit elasticity matrix (6x6) from a Poisson's ratio (isotropic) or a
    6x6 matrix (any anisotropy, already for unit reference modulus)."""
    D = np.asarray(elastic, float)
    if D.ndim == 0:
        return elasticity_matrix(1.0, float(D))
    if D.shape != (6, 6) or not np.allclose(D, D.T):
        raise ModelError("elastic must be a Poisson's ratio or a symmetric 6x6 matrix")
    return D


def hex8_stiffness(h: float, elastic) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit-modulus element stiffness (24x24), centre B (6x24) and unit D (6x6).
    ``elastic``: Poisson's ratio, or the unit elasticity matrix (``unit_elasticity``)."""
    D = unit_elasticity(elastic)
    g = 1.0 / np.sqrt(3.0)
    detJ = (h / 2.0) ** 3
    K = np.zeros((24, 24))
    for xi in _NODES * g:
        B = _B(xi, h)
        K += B.T @ D @ B * detJ
    return K, _B(np.zeros(3), h), D


def subcell_points(cells: int) -> np.ndarray:
    """Natural coordinates (cells**3, 3) of the sub-cell centres of an element."""
    o = (np.arange(cells) + 0.5) / cells * 2.0 - 1.0
    return np.stack(np.meshgrid(o, o, o, indexing="ij"), -1).reshape(-1, 3)


def subcell_stiffness(h: float, elastic, cells: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Finite-cell basis: unit-modulus stiffness of each sub-cell (Q, 24, 24),
    integrated with a 2x2x2 Gauss rule inside the sub-cell, plus the
    sub-cell centres (Q, 3) and their strain matrices (Q, 6, 24).  The
    basis matrices sum to the full element stiffness.  ``elastic`` as in
    ``hex8_stiffness``."""
    D = unit_elasticity(elastic)
    centres = subcell_points(cells)
    g = np.sign(subcell_points(2)) / (np.sqrt(3.0) * cells)   # Gauss points of one sub-cell
    B = strain_matrix(centres[:, None, :] + g[None], h)       # (Q, 8, 6, 24)
    w = (h / 2.0) ** 3 / cells ** 3                           # Jacobian x Gauss weight
    K = np.einsum("qgai,ab,qgbj->qij", B, D, B) * w
    return K, centres, strain_matrix(centres, h)


def scalar_stiffness(h: float, k_hat: np.ndarray, cells: int) -> np.ndarray:
    """Finite-cell basis (Q, 8, 8) of a scalar field equation
    ``-div(k grad T)`` for the unit property matrix ``k_hat`` (3, 3), one
    matrix per sub-cell, integrated as ``subcell_stiffness``; they sum to
    the full element's."""
    g = np.sign(subcell_points(2)) / (np.sqrt(3.0) * cells)
    dN = shape_gradients(subcell_points(cells)[:, None, :] + g[None], h)      # (Q, 8, 8, 3)
    w = (h / 2.0) ** 3 / cells ** 3
    return np.einsum("qgai,ij,qgbj->qab", dN, k_hat, dN) * w


# Most right-hand sides per solver call, in bytes: bounds the memory a large
# batch takes.
SOLVE_BATCH_BYTES = 256 * 2 ** 20

# Von Mises as a quadratic form on Voigt stress: vm^2 = s^T V s
VON_MISES_FORM = _V = np.array([[1, -.5, -.5, 0, 0, 0], [-.5, 1, -.5, 0, 0, 0], [-.5, -.5, 1, 0, 0, 0],
               [0, 0, 0, 3, 0, 0], [0, 0, 0, 0, 3, 0], [0, 0, 0, 0, 0, 3]], float)


@dataclass(frozen=True, eq=False)
class StressMeasure:
    """A stress measure with a quadratic form ``M`` (6x6) and an optional
    linear term ``m`` (6,), on Voigt stress ``s`` (theory manual (8.1b)):

        value = (m.s + sqrt((m.s)**2 + 4 s^T M s)) / 2

    With ``m`` None this is ``sqrt(s^T M s)`` (von Mises for ``M = V``),
    computed exactly as that, so results without a linear term do not change
    by a bit.  With ``m`` it is the inverse strength ratio of the criterion
    ``m.s + s^T M s = 1`` (Tsai-Wu): the factor the stress can be scaled down
    by to reach it.  Either way the value is >= 0 and homogeneous of degree
    one in ``s``.  ``floor`` keeps the square root away from zero."""

    M: np.ndarray
    m: np.ndarray | None = None

    def value(self, sig, floor: float = 1e-30):
        """Measure of stresses ``sig`` (..., 6)."""
        a = np.einsum("...a,ab,...b->...", sig, np.asarray(self.M), sig)
        if self.m is None:
            return np.sqrt(np.maximum(a, floor))
        b = sig @ np.asarray(self.m)
        return 0.5 * (b + np.sqrt(np.maximum(b * b + 4.0 * a, 4.0 * floor)))

    def gradient(self, sig, floor: float = 1e-30) -> np.ndarray:
        """d value / d sig, (..., 6) (NumPy)."""
        sM = sig @ self.M
        a = np.einsum("...a,...a->...", sM, sig)
        if self.m is None:
            return sM / np.sqrt(np.maximum(a, floor))[..., None]
        b = sig @ self.m
        r = np.sqrt(np.maximum(b * b + 4.0 * a, 4.0 * floor))[..., None]
        return 0.5 * (self.m + (b[..., None] * self.m + 4.0 * sM) / r)


VON_MISES = StressMeasure(VON_MISES_FORM)


@dataclass
class VoxelGrid:
    origin: np.ndarray   # (3,) min corner, mm
    h: float             # voxel edge, mm
    shape: tuple         # elements (nx, ny, nz)

    @classmethod
    def covering(cls, lo, hi, h):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        n = np.maximum(np.ceil((hi - lo) / h - 1e-9).astype(int), 1)
        return cls(lo, float(h), tuple(int(v) for v in n))

    @property
    def n_elements(self):
        return int(np.prod(self.shape))

    @property
    def node_shape(self):
        return tuple(s + 1 for s in self.shape)

    @property
    def n_nodes(self):
        return int(np.prod(self.node_shape))

    def node_coords(self) -> np.ndarray:
        nx, ny, _ = self.node_shape  # node id = i + nx*(j + ny*k)
        ids = np.arange(self.n_nodes)
        ii = ids % nx
        jj = (ids // nx) % ny
        kk = ids // (nx * ny)
        return self.origin + self.h * np.stack([ii, jj, kk], 1)

    def element_centers(self) -> np.ndarray:
        nx, ny, nz = self.shape
        ids = np.arange(self.n_elements)
        ii = ids % nx
        jj = (ids // nx) % ny
        kk = ids // (nx * ny)
        return self.origin + self.h * (np.stack([ii, jj, kk], 1) + 0.5)

    def element_dofs(self, per_node: int = 3) -> np.ndarray:
        """The unknowns of each element, (Ne, 8 * per_node): node ``n`` holds
        ``per_node * n`` up."""
        nx, ny, nz = self.shape
        NX, NY = nx + 1, ny + 1
        ids = np.arange(self.n_elements)
        ii = ids % nx
        jj = (ids // nx) % ny
        kk = ids // (nx * ny)
        off = ((_NODES + 1) / 2).astype(int)  # (8,3) in {0,1}
        nodes = (ii[:, None] + off[None, :, 0]) + NX * (
            (jj[:, None] + off[None, :, 1]) + NY * (kk[:, None] + off[None, :, 2]))
        return (per_node * nodes[:, :, None]
                + np.arange(per_node)[None, None, :]).reshape(-1, 8 * per_node)


#: Springs to the ground, over E h, on a piece that the void left out of a
#: system used to hold and nothing else does: it would make K singular, and a
#: Cholesky factorization (PARDISO's) stops there.
GROUND = 1e-9


def unheld(grid, edof: np.ndarray, active: np.ndarray, held: np.ndarray) -> np.ndarray:
    """The unknowns (ndof,), as a mask, of the pieces of ``active`` elements
    (Ne,) that ``held`` ones (ndof,) do not keep from moving.  Elements are in one piece when
    they share a face: one that hangs on by an edge or a node can turn there."""
    from scipy import ndimage
    loose = np.zeros(held.size, bool)
    label, count = ndimage.label(active.reshape(grid.shape, order="F"))
    if count < 2:                       # the supports were checked against the whole grid
        return loose
    label, per = label.ravel(order="F"), held.size // grid.n_nodes
    for k in range(1, count + 1):
        mine = np.unique(edof[label == k])
        h = mine[held[mine]]
        if per == 3 and h.size:         # do they stop all six motions of a rigid body?
            x = grid.node_coords()[h // 3]
            x = (x - x.mean(0)) / grid.h
            axis = np.eye(3)[h % 3]
            R = np.hstack([axis, np.cross(x, axis)])
            w = np.linalg.eigvalsh(R.T @ R)
            if w[0] > 1e-6 * w[-1]:
                continue
        elif h.size:
            continue
        loose[mine] = True
    return loose


class LinearVoxel:
    """Assemble / solve / adjoint of a linear, symmetric field equation on a
    voxel grid, ``K_e = E * sum_q scale[e, q] * basis[q]``, with ``E`` the
    reference value of its property and ``basis`` (Q, k, k) the element
    matrices of a unit one (k = 8 times the unknowns per node).  ``F`` is
    one load vector (ndof,) or one per load case (C, ndof); every case
    shares the supports, so one factorization serves them all."""

    def __init__(self, grid: VoxelGrid, E: float, basis: np.ndarray, solver: str | None = None):
        self.grid, self.E = grid, E
        # Sparse solver: "pardiso", "superlu", or None / "auto" for the default
        # (sparse.default_sparse_solver: PARDISO when installed).
        self.solver = resolve_solver(solver)
        # Where PARDISO's mode ladder starts: set by sparse.pardiso_start
        # around the code that builds this model (verify: "single").
        self.pardiso_start = pardiso_start_mode()
        # True if the basis itself ties the unknowns to the ground (surface
        # films), so that the system needs no held unknowns to be regular.
        self.grounded = False
        self._factor = None
        self.basis = np.asarray(basis)
        per_node = self.basis.shape[-1] // 8
        self.edof = grid.element_dofs(per_node)
        self.ndof = per_node * grid.n_nodes
        self.fixed = np.zeros(0, int)
        self.springs = None
        self.extra = None             # (elements, matrices) added to K, see sparse.FreeBlockPattern
        self.F = np.zeros(self.ndof)
        self.u = None

    # -- boundary conditions --------------------------------------------------
    def set_bcs(self, fixed_dofs: np.ndarray, F: np.ndarray, springs: np.ndarray | None = None):
        """Held DOFs, loads, and ``springs``: each DOF's stiffness to the
        ground (N/mm, (ndof,)), added to K's diagonal; None for none."""
        self.fixed = np.unique(np.asarray(fixed_dofs, int))
        self.F = np.asarray(F, float)
        self.springs = None if springs is None else np.asarray(springs, float)
        mask = np.ones(self.ndof, bool)
        mask[self.fixed] = False
        self.free = np.flatnonzero(mask)
        self._unheld = mask
        self.active = None   # the elements in the system
        self._factor = None  # the free block's pattern changed

    def _enter(self, active: np.ndarray) -> None:
        """Take the elements ``active`` (Ne,) into the system, and of the
        unknowns only theirs: what no material reaches is at rest."""
        if self.active is not None and np.array_equal(active, self.active):
            return
        self.active, self._factor = active, None
        touched = np.zeros(self.ndof, bool)
        touched[self.edof[active]] = True
        self.free = np.flatnonzero(touched & self._unheld)

    # -- forward ---------------------------------------------------------------
    def factorize(self, scale: np.ndarray) -> None:
        """Assemble K for per-element weights ``scale`` on the stiffness basis,
        shape (Ne,) or (Ne, Q), and factor its free block.  ``adjoint`` and
        ``solve_rhs`` reuse the factors.  Elements whose weights are all zero
        are left out, and so are the nodes that only they have.  The block's
        pattern (and PARDISO's symbolic analysis) is computed on the first
        call after ``set_bcs``, and when other elements are left out."""
        if self.fixed.size == 0 and self.springs is None and not self.grounded:
            raise ModelError("no supports: the structure is free to move")
        scale = np.asarray(scale, float).reshape(self.grid.n_elements, -1)
        self.scale = scale
        self._enter(scale.any(1))
        if not self.free.size:
            return
        on = slice(None) if self.active.all() else self.active
        if self._factor is None:
            nodes = tuple(int(n) + 1 for n in self.grid.shape)
            self._factor = make_factor(self.solver, self.edof[on], self.free, self.ndof, nodes,
                                       self.pardiso_start)
        self._factor.pattern.extra = self._entered(self.extra)
        self._factor.factor(self.E * self.basis, self.grounded_springs(), weights=scale[on])

    def grounded_springs(self) -> np.ndarray | None:
        """The springs, and ``GROUND`` of them on what nothing holds."""
        if self.active.all():
            return self.springs
        held = ~self._unheld if self.springs is None else ~self._unheld | (self.springs > 0)
        loose = unheld(self.grid, self.edof, self.active, held)
        if not loose.any():
            return self.springs
        return (0.0 if self.springs is None else self.springs) + GROUND * self.E * self.grid.h * loose

    def _entered(self, extra: tuple | None) -> tuple | None:
        """``extra`` with the elements numbered as they are in the system."""
        if extra is None or self.active.all():
            return extra
        els, ke = extra[:2]
        on = self.active[els]
        return (np.cumsum(self.active) - 1)[els[on]], ke[on], *extra[2:]

    def solve_rhs(self, rhs: np.ndarray) -> np.ndarray:
        """K x = rhs with x = 0 at fixed DOFs, using the current factors.
        ``rhs`` (ndof,), or (n, ndof) for several right-hand sides at once:
        one solver call per ``SOLVE_BATCH_BYTES`` of them, skipping rows of
        zeros.  A single row takes the one-vector path, so one load case
        gives bitwise the same answer as a plain vector."""
        rhs = np.asarray(rhs)
        if not self.free.size:      # every unknown is prescribed
            return np.zeros(rhs.shape)
        if rhs.ndim == 1:
            x = np.zeros(self.ndof)
            x[self.free] = self._factor.solve(rhs[self.free])
            return x
        x = np.zeros((rhs.shape[0], self.ndof))
        b = rhs[:, self.free]
        rows = np.flatnonzero(b.any(axis=1))
        step = max(1, SOLVE_BATCH_BYTES // (8 * self.ndof))
        for i in range(0, len(rows), step):
            r = rows[i:i + step]
            if len(r) == 1:
                x[r[0], self.free] = self._factor.solve(b[r[0]])
            else:
                x[np.ix_(r, self.free)] = self._factor.solve(b[r].T).T
        return x

    def apply(self, v: np.ndarray) -> np.ndarray:
        """K v with the full K of the last ``factorize``, supports (and
        springs) not applied: K u - F is then the reaction at the held DOFs,
        and at a spring's DOF the force on the spring, negated."""
        on = np.flatnonzero(self.scale.any(1))
        edof, (Q, k) = self.edof[on], self.basis.shape[:2]
        out = np.zeros(self.ndof)
        for i in range(0, len(on), 20_000):
            ed = edof[i:i + 20_000]
            # K_q v_e for all q in one product: the K_q are symmetric.
            each = (np.asarray(v)[ed] @ self.basis.transpose(1, 0, 2).reshape(k, Q * k)).reshape(-1, Q, k)
            fe = np.einsum("eq,eqi->ei", self.scale[on[i:i + 20_000]], each)
            out += np.bincount(ed.ravel(), fe.ravel(), minlength=self.ndof)
        return self.E * out

    def adjoint(self, rhs: np.ndarray) -> np.ndarray:
        """Solve K lam = rhs (K symmetric) with homogeneous BCs at fixed DOFs."""
        return self.solve_rhs(rhs)

    def contract(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """a^T (dK / d scale[e, q]) b for every element and basis matrix: (Ne, Q).
        With ``a`` and ``b`` (C, ndof), the sum over the C pairs of rows."""
        a, b = (np.ascontiguousarray(np.atleast_2d(v), dtype=float) for v in (a, b))
        if self.active is None or self.active.all():
            return kernels.contract(a, b, self.edof, self.basis) * self.E
        out = np.zeros((len(self.edof), len(self.basis)))          # the others are not in K
        out[self.active] = kernels.contract(a, b, self.edof[self.active], self.basis) * self.E
        return out


class LinearElastic(LinearVoxel):
    """Linear elasticity on a voxel grid: three displacements per node."""

    def __init__(self, grid: VoxelGrid, E: float, elastic, penal: float = 3.0,
                 emin: float = 1e-6, basis: np.ndarray | None = None, solver: str | None = None):
        """``E``: reference modulus (MPa).  ``elastic``: Poisson's ratio
        (isotropic) or the unit elasticity matrix, so that D = E * D_hat
        (``ElasticMaterial.elasticity`` gives both)."""
        self.penal, self.emin = penal, emin
        self.ke, self.B0, D1 = hex8_stiffness(grid.h, elastic)
        self.D0 = D1 * E
        super().__init__(grid, E, self.ke[None] if basis is None else basis, solver)

    def stiffness_scale(self, rho):
        s = self.emin + (1 - self.emin) * rho ** self.penal
        ds = (1 - self.emin) * self.penal * rho ** (self.penal - 1)
        return s, ds

    def solve(self, rho: np.ndarray) -> np.ndarray:
        self.rho = rho
        self.s, self.ds = self.stiffness_scale(rho)
        self.factorize(self.s)
        self.u = self.solve_rhs(self.F)
        return self.u

    def dK_contract(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Per-element a^T (dK/drho_e) b, for the density model (after ``solve``)."""
        return self.contract(a, b)[:, 0] * self.ds

    # -- stress ------------------------------------------------------------------
    def element_stress(self, u=None) -> np.ndarray:
        """Solid-material Voigt stress at each element centre, shape (Ne, 6)."""
        u = self.u if u is None else u
        return (u[self.edof] @ (self.D0 @ self.B0).T)

    def von_mises(self, u=None) -> np.ndarray:
        s = self.element_stress(u)
        return np.sqrt(np.maximum(np.einsum("ei,ij,ej->e", s, _V, s), 1e-30))
