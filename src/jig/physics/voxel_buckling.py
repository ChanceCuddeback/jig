"""Linear buckling on the voxel grid (theory manual §11.4).

The eigenproblem of ``buckling.py``, ``-K_g v = mu K v``, for a shape on cut
hexahedra: ``mu = 1 / lambda`` is the load over the load that buckles the
part.  Unlike the tetrahedra's it is a response with partials (``mu`` of a
simple eigenvalue is differentiable), so the shape stage can hold it.

A symmetric part is modelled by half, whose supports on the plane let only
symmetric modes through.  A part can as well leave its plane, and mostly does
that first, so the other half of the modes is looked for with the plane's
supports exchanged: free across it, held along it."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..errors import SolverError
from .buckling import _TENSOR, FACTOR_MAX, _largest
from .fem import LinearElastic, strain_matrix


#: Springs to the ground on every unknown, over E h.  An element that hangs on
#: by one node swings freely, which would make K singular; this holds it, and
#: is nothing to the part.
GROUND = 1e-9


class VoxelBuckling:
    """The buckling of one ``Discretization``'s shapes."""

    def __init__(self, disc):
        self.disc = d = disc
        B = strain_matrix(d.xi_sub, d.grid.h)                          # (Q, 6, 24)
        dN = np.stack([B[:, i, i::3] for i in range(3)], 1)            # (Q, 3, 8)
        unit = (np.eye(6)[:, _TENSOR])                                 # (6, 3, 3): a unit stress as a tensor
        #: K_g of one element per MPa of stress component v in sub-cell q, (Q, 6, 8, 8)
        self.per_stress = np.einsum("qia,vij,qjb->qvab", dN, unit, dN) * (d.grid.h / d.cells) ** 3
        self.nodes = d.edof[:, ::3] // 3
        plane, planes = np.zeros(d.grid.n_nodes, bool), []
        a = d.symmetry_axis
        if a is not None:
            plane = d._on_plane()
            planes = [3 * np.flatnonzero(plane) + i for i in range(3) if i != a]
        self.across = None if a is None else np.unique(np.concatenate([d.fixed_by_supports, *planes]))
        self._own = {}

    def _fem(self, which: str, fixed, like, springs):
        """A model of its own for this set of supports: the static solution's
        factor is still needed for the adjoints."""
        if which not in self._own:
            d = self.disc
            fem = LinearElastic(d.grid, d.E0, d.D_hat, 1.0, d.emin, basis=d.K_sub)
            fem.set_bcs(fixed, d.F, springs)
            self._own[which] = fem
        fem = self._own[which]
        k, extra = like if like is not None else (springs, None)
        fem.springs, fem.extra = (0.0 if k is None else k) + np.full(fem.ndof, GROUND * self.disc.E0 * self.disc.grid.h), extra
        return fem

    def solve(self, scale, sig, brace=None):
        """``(mu, mode, fem of the mode)`` of the largest ``mu`` for the
        stress ``sig`` (Ne, Q, 6) in the material of the sub-cells, whose share
        is ``scale`` (Ne, Q).
        ``brace``: ``(springs, extra)`` of what still touches, with contact.
        The mode is scaled to ``v K v = 1``; 0 and None if there is none."""
        d = self.disc
        on = np.flatnonzero(scale.any(1))
        p = (scale[on, :, None] * sig[on]).reshape(len(on), -1)
        Ge = p @ self.per_stress.reshape(p.shape[1], -1)
        n, nd = d.grid.n_nodes, self.nodes[on]
        G = sp.csr_matrix((-Ge.ravel(), (np.repeat(nd, 8, 1).ravel(), np.tile(nd, (1, 8)).ravel())), shape=(n, n))
        best = 0.0, None, None
        kinds = [("along", d.fixed)] + ([("across", self.across)] if self.across is not None else [])
        for which, fixed in kinds:
            f = self._fem(which, fixed, brace, d.springs)
            f.factorize(scale)
            free = f.free
            if not free.size:
                continue
            full = np.zeros(3 * n)

            def apply(v):
                full[:] = 0.0
                full[free] = v
                return (G @ full.reshape(-1, 3)).ravel()[free]

            def inverse(r):
                b = np.zeros(3 * n)
                b[free] = r
                return f.solve_rhs(b)[free]
            mu, v = _largest(apply, inverse, free.size, 1.0 / FACTOR_MAX, vector=True)
            if mu > best[0]:
                mode = np.zeros(3 * n)
                mode[free] = v
                best = mu, mode, f
        return best

    def partials(self, mu, mode, f, scale, sig):
        """d mu by ``scale`` (Ne, Q) and by the static displacements (ndof,):
        ``-v dK_g v - mu v dK v`` for ``v K v = 1``."""
        d = self.disc
        on = np.flatnonzero(scale.any(1))
        v = mode[d.edof[on]].reshape(len(on), 8, 3)
        vv = np.einsum("eai,ebi->eab", v, v).reshape(len(on), -1)       # (E, 64)
        per = (vv @ self.per_stress.reshape(-1, 64).T).reshape(len(on), -1, 6)      # v K_g v per MPa, (E, Q, 6)
        dscale = -mu * f.contract(mode[None], mode[None])
        dscale[on] -= np.einsum("eqv,eqv->eq", per, sig[on])
        ue = -np.einsum("eq,eqv,qvi->ei", scale[on], per, d.DB_sub, optimize=True)
        return dscale, np.bincount(d.edof[on].ravel(), ue.ravel(), minlength=d.ndof)


def factor_of(mu: float) -> float:
    return 1.0 / mu if mu > 0 else np.inf


__all__ = ["VoxelBuckling", "factor_of", "SolverError"]
