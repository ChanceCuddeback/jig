"""Displacement where the elements of an explicit shape hold little material.

A cut element 5 to 25% full (a *sliver*) hangs on outer nodes that only
slivers touch.  They follow the noise of the cut: the sub-cells of an oblique
face are a staircase, and what it leaves unbalanced moves a node that little
material holds.  Read from such nodes, uniform tension on a face 17 degrees
off the grid came out 21% high.

``Slivers`` puts those nodes where the displacement of the well-filled
elements under the surface, carried on past them, puts them: the extension of
the aggregated finite element method (Badia, Verdugo & Martin 2018), applied
after the solve instead of in it.  A trilinear element cannot be carried on
through a bent body, because it lacks the pure quadratic terms ``u_i,jj``
(Wilson's incompatible modes), so those are recovered from the strain at the
centres of the well-filled elements around, and are added to what the sliver
reads as well.  Any quadratic displacement is then read exactly (theory
manual §8.7).

A sliver is left as it is, and read from its own nodes, where no well-filled
element lies under its surface or the member is thin (``DEPTH``): a sheet or
rib thinner than an element holds nothing better, and the block it stands on
is beside it, not under it.
"""

from __future__ import annotations

import numpy as np

from .fem import _NODES, shape_functions, strain_matrix

#: An element at least this full is read from its own nodes, and holds them.
FULL = 0.25
#: Material touches a node if an element on it is at least this full.
TOUCHED = 0.05
#: Least cosine between the inward normal and the way to a neighbour under the surface.
UNDER = 0.5
#: Least depth of material under a sliver, in elements, along the way in from
#: the surface.  In a thinner member the elements under one face are cut by the
#: other, and know the stress no better than the sliver does.
DEPTH = 2.5

_AROUND = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)      # (27, 3)
_WAY = _AROUND / np.maximum(np.linalg.norm(_AROUND, axis=1, keepdims=True), 1.0)           # unit vectors
_SHEAR = {(0, 1): 5, (0, 2): 4, (1, 2): 3}                                                 # Voigt places


class Slivers:
    """The slivers of one shape on the grid of ``d`` (a ``Discretization``).

    ``fill`` (Ne,) is the part's share of each element, ``phi`` (Ne, Q) its
    SDF at the sub-cell centres, ``read`` (Ne,) the elements that are read and
    ``sdf`` the SDF at any points (n, 3).
    What depends on the shape alone is worked out here; ``correct`` applies
    it to a displacement."""

    def __init__(self, d, fill: np.ndarray, phi: np.ndarray, read: np.ndarray, sdf):
        self.d = d
        fill = np.asarray(fill, float)
        # An inclusion holds its nodes, but its strain is not the part's.
        solid = fill if d.incl_fill_el is None else fill + d.incl_fill_el
        poor = np.flatnonzero(read & (solid < FULL))
        near, mirrored = self._neighbours(poor)
        # The way in is down the SDF; one sample per element does not show it.
        inward = -phi[poor] @ d.xi_sub
        inward /= np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-300)
        under = (near >= 0) & (fill[near] >= FULL) & (inward @ _WAY.T >= UNDER)
        steps = np.arange(0.5, DEPTH + 0.25, 0.5) * d.grid.h
        ray = d.centers[poor][:, None] + (phi[poor].mean(1)[:, None] + steps)[..., None] * inward[:, None]
        ok = under.any(1)
        ok[ok] = (sdf(ray[ok].reshape(-1, 3)).reshape(-1, len(steps)) < 0).all(1)
        poor, near, mirrored, under, inward = (a[ok] for a in (poor, near, mirrored, under, inward))
        #: The elements read with the quadratic terms, (n,), and the nodes placed anew, (m,).
        self.els, self.nodes = poor, np.zeros(0, int)
        if not poor.size:
            return
        n, k = np.nonzero(under)
        # The elements under the slivers, each fitted once from those around it.
        self._base, at = np.unique(near[n, k], return_inverse=True)
        flip = np.ones((len(n), 3))                     # of the image across the symmetry plane
        if d.symmetry_axis is not None:
            flip[:, d.symmetry_axis] = np.where(mirrored[n, k], -1.0, 1.0)
        way = np.stack([np.bincount(at, inward[n, i] * flip[:, i], minlength=len(self._base)) for i in range(3)], 1)
        self._fit(fill, way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-300))
        share = fill[self._base[at]]
        self._from = n, at, share / np.bincount(n, share, minlength=len(poor))[n], flip
        self._pairs(n, k, flip, fill, solid)

    def _neighbours(self, els):
        """The 27 elements around each of ``els`` and itself, -1 off the grid,
        and which of them are images across the symmetry plane."""
        d, shape = self.d, np.array(self.d.grid.shape)
        # element id = i + nx (j + ny k), as in ``VoxelGrid``
        at = np.stack(np.unravel_index(els, tuple(shape), order="F"), 1)[:, None] + _AROUND
        mirrored = np.zeros(at.shape[:2], bool)
        a = d.symmetry_axis
        if a is not None:
            mirrored = at[..., a] < 0
            at[..., a] = np.where(mirrored, -1 - at[..., a], at[..., a])
        inside = ((at >= 0) & (at < shape)).all(-1)
        at = np.where(inside[..., None], at, 0)
        ids = at[..., 0] + shape[0] * (at[..., 1] + shape[1] * at[..., 2])
        return np.where(inside, ids, -1), mirrored

    def _fit(self, fill, way):
        """For each element of ``_base``, the weights that turn the strains at
        the centres of the well-filled elements around it into their gradient
        per unit natural coordinate, by weighted least squares; zero along a
        direction they do not span.  ``way`` (n, 3) is the way in from the
        surface, a unit vector."""
        near, mirrored = self._neighbours(self._base)
        # Not across a gap: what lies the other way is another member.
        around = (near >= 0) & (fill[near] >= FULL) & (way @ _WAY.T > -UNDER)
        weight = np.where(around, fill[near], 0.0)
        x = 2.0 * _AROUND                                                       # (27, 3)
        total = np.maximum(weight.sum(1, keepdims=True), 1e-300)
        dx = x - (np.einsum("nk,ki->ni", weight, x) / total)[:, None]           # (n, 27, 3)
        N = np.einsum("nk,nki,nkj->nij", weight, dx, dx)
        inverse = np.linalg.pinv(N, rcond=1e-9, hermitian=True)
        self._slope = np.einsum("nij,nkj,nk->nki", inverse, dx, weight)         # sums to 0 over k
        used, place = np.unique(np.where(around, near, self._base[:, None]), return_inverse=True)
        self._used, self._place = used, place.reshape(near.shape)
        self._flip = np.ones(near.shape + (6,))
        a = self.d.symmetry_axis
        if a is not None:
            shears = [k for pair, k in _SHEAR.items() if a in pair]
            self._flip[..., shears] = np.where(mirrored, -1.0, 1.0)[..., None]

    def _pairs(self, n, k, flip, fill, solid):
        """Which outer node is carried on from which elements under it.
        Sliver ``n[i]`` has the element ``k[i]`` of the 27 around it under it."""
        d, en = self.d, self.d.element_nodes
        def on(which):
            out = np.zeros(d.grid.n_nodes, bool)
            out[en[which].ravel()] = True
            return out
        own = solid < FULL                      # slivers read from their own nodes keep them
        own[self.els] = False
        moves = on(solid >= TOUCHED) & ~on(solid >= FULL) & ~on(own & (solid >= TOUCHED))
        xi = (_NODES[None] - 2.0 * _AROUND[k][:, None]).reshape(-1, 3)          # the nodes, seen from it
        node, far = en[self.els[n]].ravel(), (xi ** 2).sum(1)
        nearest = np.full(d.grid.n_nodes, np.inf)
        np.minimum.at(nearest, node, far)
        keep = np.flatnonzero(moves[node] & (far == nearest[node]))
        xi, node, pair = xi[keep], node[keep], keep // 8
        self._at, self._sign = self._from[1][pair], flip[pair]                  # an image moves mirrored
        self._bubble = 0.25 * d.grid.h * (xi ** 2 - 1.0)                        # of the quadratic terms
        self._N = shape_functions(xi * self._sign)
        self.nodes, self._to = np.unique(node, return_inverse=True)
        share = fill[self._base[self._at]]
        self._share = share / np.bincount(self._to, share, minlength=len(self.nodes))[self._to]
        held = np.zeros(d.ndof, bool)
        held[d.fixed] = True
        self._free = ~held.reshape(-1, 3)[self.nodes]

    def correct(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``u`` (ndof,) with the outer nodes placed anew, and the quadratic
        terms of each sliver, (n, 3, 3): ``h/2 u_i,jj``."""
        d = self.d
        if not self.els.size:
            return u, np.zeros((0, 3, 3))
        centre = np.einsum("ei,ai->ea", u[d.edof[self._used]], strain_matrix(np.zeros(3), d.grid.h))
        slope = np.einsum("nki,nka,nka->nia", self._slope, self._flip, centre[self._place])
        base = np.empty((len(self._base), 3, 3))
        for i in range(3):
            for j in range(3):      # u_i,jj is eps_ii,i or gamma_ij,j - eps_jj,i
                base[:, i, j] = slope[:, i, i] if i == j else (
                    slope[:, j, _SHEAR[min(i, j), max(i, j)]] - slope[:, i, j])
        U = u.reshape(-1, 3)
        source = U[d.element_nodes[self._base[self._at]]]
        moved = np.einsum("ma,mai->mi", self._N, source) + np.einsum("mij,mj->mi", base[self._at], self._bubble)
        moved *= self._sign
        new = np.stack([np.bincount(self._to, self._share * moved[:, i], minlength=len(self.nodes))
                        for i in range(3)], 1)
        out = U.copy()
        out[self.nodes] = np.where(self._free, new, U[self.nodes])
        n, at, share, flip = self._from
        quad = np.zeros((len(self.els), 3, 3))          # u_i,jj changes sign with u_i in an image
        np.add.at(quad, n, share[:, None, None] * flip[:, :, None] * base[at])
        return out.ravel(), quad

    @staticmethod
    def strain(quad: np.ndarray, xi: np.ndarray) -> np.ndarray:
        """Strain (n, q, 6) of the quadratic terms ``quad`` (n, 3, 3) at the
        natural points ``xi`` (n, q, 3)."""
        g = quad[:, None] * xi[:, :, None, :]                                   # u_i,j
        return np.stack([g[..., 0, 0], g[..., 1, 1], g[..., 2, 2], g[..., 1, 2] + g[..., 2, 1],
                         g[..., 0, 2] + g[..., 2, 0], g[..., 0, 1] + g[..., 1, 0]], -1)
