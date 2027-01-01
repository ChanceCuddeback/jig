"""The part and other elastic bodies in one matrix on the voxel grid (theory
manual §3.11).

Each body has its own grid and its own displacements, also where two of them
share a voxel.  Their voxels lie on one lattice, so the unknowns are ordered
together by nested dissection of it, and what ties them is only the contacts
(``contact.Points.links``).  The other bodies do not change with the design:
their stiffness is assembled once."""

from __future__ import annotations

import numpy as np

from .. import kernels
from .fem import GROUND, LinearElastic, unheld
from .sparse import make_factor, nested_dissection, pardiso_start_mode, resolve_solver


class Joined:
    """``discs``: the part's discretization, then the others'."""

    def __init__(self, disc):
        self.discs = [disc, *disc.mates.values()]
        self.ndofs = [d.ndof for d in self.discs]
        self.start = np.cumsum([0, *self.ndofs])
        self.ndof = int(self.start[-1])
        self.nodes = np.vstack([d.nodes for d in self.discs])
        self.bodies = [d.grid.n_nodes for d in self.discs]
        #: What the supports hold, and that with the nodes no material reaches.
        self.fixed = np.concatenate([d.fixed + s for d, s in zip(self.discs, self.start)])
        free = np.zeros(self.ndof, bool)
        free[:disc.ndof] = True
        self.fems = []
        for d, s in zip(self.discs[1:], self.start[1:]):
            free[s + d.edof[d.active].ravel()] = True
            fem = LinearElastic(d.grid, d.E0, d.D_hat, 1.0, d.emin, basis=d.K_sub)
            fem.scale = np.zeros(d.body_fill.shape)
            fem.scale[d.active] = d.emin + (1.0 - d.emin) * d.body_fill[d.active]
            self.fems.append(fem)
        free[self.fixed] = False
        self._unheld = free
        self.links, self._factor, self.active = disc.contact.links, None, None

    def _order(self) -> np.ndarray:
        """The free unknowns in nested-dissection order of the common lattice."""
        h = self.discs[0].grid.h
        at = np.round((self.nodes - self.nodes.min(0)) / h).astype(int)
        shape = tuple(int(n) for n in at.max(0) + 1)
        place = np.empty(int(np.prod(shape)), int)
        place[nested_dissection(shape)] = np.arange(place.size)
        lattice = at @ np.array([1, shape[0], shape[0] * shape[1]])
        return np.argsort(place[lattice[self.free // 3]], kind="stable")

    def factor(self, fem, scale: np.ndarray, springs: np.ndarray, extra: tuple):
        """Factor with the part's ``fem`` at ``scale``; the solve."""
        fem.scale = np.asarray(scale, float).reshape(fem.grid.n_elements, -1)
        active = fem.scale.any(1)
        if self.active is None or not np.array_equal(active, self.active):
            self.active, self._factor, fem.active = active, None, active
            touched = np.ones(self.ndof, bool)
            touched[:self.ndofs[0]] = False
            touched[self.discs[0].edof[active]] = True
            self.free = np.flatnonzero(self._unheld & touched)
        # Elements and pairs of them, numbered as they are in the system.
        number = np.concatenate([np.where(active, np.cumsum(active) - 1, -1),
                                 active.sum() + np.arange(sum(len(d.active) for d in self.discs[1:]))])
        links = number[self.links]
        linked = (links >= 0).all(1)
        if self._factor is None:
            edof = np.concatenate([self.discs[0].edof[active]] + [d.edof[d.active] + s for d, s in
                                                                  zip(self.discs[1:], self.start[1:])])
            solver = resolve_solver(fem.solver)
            order = self._order() if solver == "superlu" else None
            self._factor = make_factor(solver, edof, self.free, self.ndof, None, pardiso_start_mode(),
                                       links=links[linked], order=order)
            pattern = self._factor.pattern
            theirs = np.concatenate([f.E * np.einsum("eq,qij->eij", f.scale[d.active], f.basis).reshape(-1, 24, 24)
                                     for d, f in zip(self.discs[1:], self.fems)])
            pattern.constant = kernels.assemble(pattern.dest[active.sum():], theirs.ravel(), pattern.nnz)
        els, own = number[extra[0]], number[extra[0]] >= 0
        self._factor.pattern.extra = els[own], extra[1][own], *(e[linked] for e in extra[2:])
        if not active.all():
            n = self.ndofs[0]
            loose = unheld(fem.grid, fem.edof, active, ~self._unheld[:n] | (springs[:n] > 0))
            if loose.any():
                springs = springs.copy()
                springs[:n] += GROUND * fem.E * fem.grid.h * loose
        self._factor.factor(fem.E * fem.basis, springs, weights=fem.scale[active])
        return self.solve

    def solve(self, b: np.ndarray) -> np.ndarray:
        """``b`` (ndof,), or (n, ndof) for several right-hand sides."""
        x = np.zeros(b.shape)
        x[..., self.free] = self._factor.solve(b[..., self.free].T).T
        return x

    def split(self, x: np.ndarray) -> list[np.ndarray]:
        return np.split(x, self.start[1:-1], axis=-1)

    def apply(self, fem, u: np.ndarray) -> np.ndarray:
        """``K u`` of all the bodies, without springs."""
        return np.concatenate([f.apply(v) for f, v in zip([fem, *self.fems], self.split(u))])
