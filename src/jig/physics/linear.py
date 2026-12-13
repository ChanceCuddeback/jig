"""A ready-made solver for linear, symmetric physics on the voxel grid.

Subclassing ``LinearVoxelSolver`` is the short way to add a steady field
equation: heat conduction (``physics/heat.py``) is one, and electrical
conduction, diffusion and Darcy flow have the same form.  You give the
element matrices of a unit property, how the property follows the material,
and the conditions; the solve, the adjoint and both backends come with it.

The discrete problem, for each load case, is

    (K(s) + diag(g)) x = f,     K(s) = k0 sum_e sum_q s_eq K_q,

with prescribed values at the ``fixed`` unknowns (theory manual §3.8).
"""

from __future__ import annotations

import numpy as np

from .base import PhysicsSolver, interpolate
from .fem import LinearVoxel


class LinearVoxelSolver(PhysicsSolver):
    """One state, ``state``, with ``basis["shape"]`` (Q, k, k) and
    ``basis["density"]`` (1, k, k) the element matrices of a unit property
    (k = 8 times the unknowns per node).

    ``coefficient``: the property's reference value ``k0``; ``void_ratio``
    and ``penal``: how it follows the material (``interpolate``);
    ``inclusion``: ``Discretization.inclusion_weights`` of it, or None.
    Call ``set_conditions`` before the first solve."""

    def __init__(self, disc, state: str, coefficient: float, basis: dict, void_ratio: float,
                 penal: float, inclusion=None):
        self.disc, self.state = disc, state
        self.void_ratio, self.penal, self.inclusion = void_ratio, penal, inclusion
        self.systems = {k: LinearVoxel(disc.grid, coefficient, b) for k, b in basis.items()}
        self.ndof = next(iter(self.systems.values())).ndof

    def set_conditions(self, fixed: np.ndarray, values: np.ndarray, F: np.ndarray,
                       ground: np.ndarray | None = None) -> None:
        """``fixed``: ids of the unknowns held at ``values`` (same length);
        ``F`` (C, n): sources, one row per load case, or one row that every
        case shares; ``ground`` (n,): each unknown's conductance to the
        ground, on the diagonal."""
        self.held = np.zeros(self.ndof)
        self.held[fixed] = values
        self.F = np.atleast_2d(F)
        for s in self.systems.values():
            s.set_bcs(fixed, self.F, ground)

    def shapes(self):
        return {self.state: (len(self.disc.cases), self.ndof)}

    def weights(self, model):
        """``(s, ds/dfill)``, each (Ne, Q)."""
        return interpolate(self.disc, model.kind, model.fill, self.void_ratio, self.penal,
                           self.inclusion)

    def solve(self, model, states):
        sys = self.systems[model.kind]
        sys.factorize(self.weights(model)[0])
        rhs = self.F - sys.apply(self.held) if self.held.any() else self.F
        x = sys.solve_rhs(rhs) + self.held
        return {self.state: np.broadcast_to(x, self.shapes()[self.state]).copy()}

    def vjp(self, model, states, grads):
        sys, g, x = self.systems[model.kind], grads[self.state], states[self.state]
        if len(self.F) == 1:      # every case has the one solution
            g, x = g.sum(1, keepdims=True), x[:1]
        ds = self.weights(model)[1]
        out = np.zeros((len(g),) + ds.shape)
        r_of, c_of = np.nonzero(g.any(axis=2))
        if len(r_of):
            lam = sys.solve_rhs(g[r_of, c_of])
            for r in np.unique(r_of):
                rows = r_of == r
                out[r] = -sys.contract(lam[rows], x[c_of[rows]]) * ds
        return {"fill": out}
