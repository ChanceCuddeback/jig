"""Linear-elastic finite elements on a regular voxel grid (immersed / fictitious domain).

The geometry is never meshed.  Instead the SDF is projected to a per-element
density rho in (0, 1] and the stiffness of each 8-node hexahedron is scaled by
a SIMP-style interpolation ``E(rho) = E0 * (emin + (1 - emin) * rho**p)``.
Changing a design parameter moves the SDF, which changes rho smoothly, so the
whole chain parameter -> geometry -> stiffness -> response is differentiable.

Sensitivities use the adjoint method: one extra linear solve per response,
reusing the same LU factorization as the forward solve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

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


def _B(xi: np.ndarray, h: float) -> np.ndarray:
    """Strain-displacement matrix (6x24) of a cube of side h at natural point xi."""
    dN = np.empty((8, 3))
    for a, (sa, ta, ua) in enumerate(_NODES):
        dN[a, 0] = 0.125 * sa * (1 + ta * xi[1]) * (1 + ua * xi[2])
        dN[a, 1] = 0.125 * ta * (1 + sa * xi[0]) * (1 + ua * xi[2])
        dN[a, 2] = 0.125 * ua * (1 + sa * xi[0]) * (1 + ta * xi[1])
    dN *= 2.0 / h  # d(xi)/dx for an axis-aligned cube
    B = np.zeros((6, 24))
    for a in range(8):
        dx, dy, dz = dN[a]
        c = 3 * a
        B[0, c] = dx
        B[1, c + 1] = dy
        B[2, c + 2] = dz
        B[3, c + 1], B[3, c + 2] = dz, dy
        B[4, c], B[4, c + 2] = dz, dx
        B[5, c], B[5, c + 1] = dy, dx
    return B


def hex8_stiffness(h: float, nu: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit-modulus element stiffness (24x24), centre B (6x24) and unit D (6x6)."""
    D = elasticity_matrix(1.0, nu)
    g = 1.0 / np.sqrt(3.0)
    detJ = (h / 2.0) ** 3
    K = np.zeros((24, 24))
    for xi in _NODES * g:
        B = _B(xi, h)
        K += B.T @ D @ B * detJ
    return K, _B(np.zeros(3), h), D


# Von Mises as a quadratic form on Voigt stress: vm^2 = s^T V s
_V = np.array([[1, -.5, -.5, 0, 0, 0], [-.5, 1, -.5, 0, 0, 0], [-.5, -.5, 1, 0, 0, 0],
               [0, 0, 0, 3, 0, 0], [0, 0, 0, 0, 3, 0], [0, 0, 0, 0, 0, 3]], float)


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

    def element_dofs(self) -> np.ndarray:
        nx, ny, nz = self.shape
        NX, NY = nx + 1, ny + 1
        ids = np.arange(self.n_elements)
        ii = ids % nx
        jj = (ids // nx) % ny
        kk = ids // (nx * ny)
        off = ((_NODES + 1) / 2).astype(int)  # (8,3) in {0,1}
        nodes = (ii[:, None] + off[None, :, 0]) + NX * (
            (jj[:, None] + off[None, :, 1]) + NY * (kk[:, None] + off[None, :, 2]))
        return (3 * nodes[:, :, None] + np.arange(3)[None, None, :]).reshape(-1, 24)


class LinearElastic:
    """Assemble / solve / adjoint for one load case on a voxel grid."""

    def __init__(self, grid: VoxelGrid, E: float, nu: float, penal: float = 3.0,
                 emin: float = 1e-6):
        self.grid, self.E, self.nu, self.penal, self.emin = grid, E, nu, penal, emin
        self.ke, self.B0, D1 = hex8_stiffness(grid.h, nu)
        self.D0 = D1 * E
        self.edof = grid.element_dofs()
        self.ndof = 3 * grid.n_nodes
        self._iK = np.repeat(self.edof, 24, axis=1).ravel()
        self._jK = np.tile(self.edof, (1, 24)).ravel()
        self.fixed = np.zeros(0, int)
        self.F = np.zeros(self.ndof)
        self.u = None

    # -- boundary conditions --------------------------------------------------
    def set_bcs(self, fixed_dofs: np.ndarray, F: np.ndarray):
        self.fixed = np.unique(np.asarray(fixed_dofs, int))
        self.F = np.asarray(F, float)
        mask = np.ones(self.ndof, bool)
        mask[self.fixed] = False
        self.free = np.flatnonzero(mask)

    # -- forward ---------------------------------------------------------------
    def stiffness_scale(self, rho):
        s = self.emin + (1 - self.emin) * rho ** self.penal
        ds = (1 - self.emin) * self.penal * rho ** (self.penal - 1)
        return s, ds

    def factorize(self, scale: np.ndarray) -> None:
        """Assemble K for per-element stiffness ``scale`` (E_e / E) and LU-factor
        its free block.  ``adjoint`` and ``solve_rhs`` reuse the factors."""
        if self.fixed.size == 0:
            raise ValueError("no supports: the structure is free to move")
        sK = (self.ke.ravel()[None, :] * (self.E * np.asarray(scale))[:, None]).ravel()
        K = sp.coo_matrix((sK, (self._iK, self._jK)), shape=(self.ndof, self.ndof)).tocsc()
        Kff = K[self.free][:, self.free]
        self._lu = spla.splu(Kff.tocsc(), permc_spec="MMD_AT_PLUS_A")

    def solve(self, rho: np.ndarray) -> np.ndarray:
        self.rho = rho
        self.s, self.ds = self.stiffness_scale(rho)
        self.factorize(self.s)
        self.u = self.solve_rhs(self.F)
        return self.u

    def solve_rhs(self, rhs: np.ndarray) -> np.ndarray:
        """K x = rhs with x = 0 at fixed DOFs, using the current factors."""
        x = np.zeros(self.ndof)
        x[self.free] = self._lu.solve(np.asarray(rhs)[self.free])
        return x

    def adjoint(self, rhs: np.ndarray) -> np.ndarray:
        """Solve K lam = rhs (K symmetric) with homogeneous BCs at fixed DOFs."""
        return self.solve_rhs(rhs)

    def dK_contract(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Per-element a^T (dK/drho_e) b."""
        ae, be = a[self.edof], b[self.edof]
        return np.einsum("ei,ij,ej->e", ae, self.ke, be) * self.E * self.ds

    # -- stress ------------------------------------------------------------------
    def element_stress(self, u=None) -> np.ndarray:
        """Solid-material Voigt stress at each element centre, shape (Ne, 6)."""
        u = self.u if u is None else u
        return (u[self.edof] @ (self.D0 @ self.B0).T)

    def von_mises(self, u=None) -> np.ndarray:
        s = self.element_stress(u)
        return np.sqrt(np.maximum(np.einsum("ei,ij,ej->e", s, _V, s), 1e-30))
