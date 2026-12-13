"""A physics written once in JAX, without an adjoint.

Subclass ``AutodiffSolver`` and write ``trace``, the states as a JAX function
of the material fields.  JAX derives ``vjp``.  The solver then runs on the
NumPy backend too, which needs JAX installed but not used for anything else.
Fields that need a linear solve are better served by ``LinearVoxelSolver``:
differentiating through an iterative solver's loop is slow and inexact.
"""

from __future__ import annotations

import numpy as np

from .base import MATERIAL_FIELDS, PhysicsSolver


class AutodiffSolver(PhysicsSolver):
    def trace(self, kind: str, fields: dict, states: dict) -> dict:
        """The states this physics provides, from the material fields
        (``fill``, ``vol``, ``ws``, ``scale``) and the states it reads, with
        ``jax.numpy``.  ``kind`` is ``"shape"`` or ``"density"``."""
        raise NotImplementedError

    def _run(self, model, states):
        import jax
        jax.config.update("jax_enable_x64", True)
        fields = {k: jax.numpy.asarray(getattr(model, k)) for k in MATERIAL_FIELDS}
        taken = {k: jax.numpy.asarray(v) for k, v in states.items() if k not in self.shapes()}
        return jax.vjp(lambda f, s: self.trace(model.kind, f, s), fields, taken)

    def solve(self, model, states):
        out, self._vjp = self._run(model, states)
        return {k: np.asarray(v) for k, v in out.items()}

    def vjp(self, model, states, grads):
        import jax
        dfields, dstates = jax.vmap(self._vjp)({k: jax.numpy.asarray(g) for k, g in grads.items()})
        return {k: np.asarray(v) for k, v in {**dfields, **dstates}.items()}
