"""Array-operation namespaces that geometry and expressions are written against.

Geometry nodes never call NumPy or JAX directly.  They call ``ctx.ops.<fn>``,
where ``ctx.ops`` is chosen by the analysis backend:

* ``NumpyOps``: values are ``ad.Dual`` (NumPy + forward-mode gradients).
* ``JaxOps`` (in ``backends/jax_backend.py``): values are JAX arrays, and
  JAX's own transformations supply gradients.

Arithmetic (``+ - * / **``) works on both value types directly, so only the
functions below need an implementation.  Adding a backend means writing one
more ``Ops`` subclass; no geometry code changes.
"""

from __future__ import annotations

import numpy as np

from . import ad


class Ops:
    """The contract.  Every method is elementwise and broadcasts like NumPy."""

    name = "abstract"

    def const(self, x):
        """A parameter-independent value (scalar or array)."""
        raise NotImplementedError

    def param(self, value, slot: int | None, n_slots: int):
        """A parameter value.  ``slot`` is its index among the differentiated
        parameters (None if it is held fixed); backends that differentiate by
        tracing (JAX) can ignore both."""
        raise NotImplementedError

    #: The array module (``numpy`` or ``jax.numpy``), for what carries no gradient.
    xp = np

    def value(self, x):
        """``x`` as a plain array without its gradient: what decides a sign or
        picks a copy, never a distance."""
        raise NotImplementedError

    def pick(self, values, index):
        """``values[index]`` per point, with its gradient: ``values`` is a list
        of scalars, ``index`` a plain integer array."""
        raise NotImplementedError

    def sin(self, x): raise NotImplementedError
    def cos(self, x): raise NotImplementedError
    def sqrt(self, x): raise NotImplementedError
    def abs_(self, x): raise NotImplementedError
    def tanh(self, x): raise NotImplementedError
    def maximum(self, a, b): raise NotImplementedError
    def minimum(self, a, b): raise NotImplementedError
    def clip(self, x, lo, hi): raise NotImplementedError

    def interp_grid(self, values, origin, h, p):
        """Trilinear interpolation of a parameter-independent 3D grid of
        ``values`` (sample i at ``origin + h * i``) at points ``p``; clamps
        outside the grid."""
        raise NotImplementedError

    def interp_bspline(self, coefficients, origin, h, p):
        """Cubic B-spline with parameter-independent ``coefficients`` (node m
        at ``origin + h * m``) at points ``p``; see ``spline.py``."""
        raise NotImplementedError

    # -- derived operations: shared by every backend ---------------------------
    def length(self, *comps):
        s = comps[0] * comps[0]
        for c in comps[1:]:
            s = s + c * c
        return self.sqrt(s + 1e-12)

    def smin(self, a, b, k):
        """Polynomial smooth minimum (Inigo Quilez).  k is a blend radius;
        k <= 0 gives the sharp minimum."""
        raise NotImplementedError

    def smax(self, a, b, k):
        return -self.smin(-a, -b, k)


class NumpyOps(Ops):
    """Forward-mode dual numbers on NumPy (see ``ad.py``)."""

    name = "numpy"

    def const(self, x):
        return ad.Dual(x)

    def param(self, value, slot, n_slots):
        if slot is None:
            return ad.Dual(value)
        g = np.zeros(n_slots)
        g[slot] = 1.0
        return ad.Dual(value, g)

    def value(self, x): return np.asarray(ad.lift(x).v)
    def pick(self, values, index): return ad.pick(values, index)
    def sin(self, x): return ad.sin(x)
    def cos(self, x): return ad.cos(x)
    def sqrt(self, x): return ad.sqrt(x)
    def abs_(self, x): return ad.abs_(x)
    def tanh(self, x): return ad.tanh(x)
    def maximum(self, a, b): return ad.maximum(a, b)
    def minimum(self, a, b): return ad.minimum(a, b)
    def clip(self, x, lo, hi): return ad.clip(x, lo, hi)
    def length(self, *comps): return ad.length(*comps)
    def smin(self, a, b, k): return ad.smin(a, b, k)

    def interp_grid(self, values, origin, h, p):
        from scipy.ndimage import map_coordinates
        coords = np.stack([(np.asarray(ad.lift(p[i]).v) - origin[i]) / h for i in range(3)])
        shape = coords.shape[1:]
        out = map_coordinates(np.asarray(values), coords.reshape(3, -1), order=1, mode="nearest")
        return ad.Dual(out.reshape(shape))

    def interp_bspline(self, coefficients, origin, h, p):
        # SciPy's cubic interpolation without prefilter is spline.evaluate
        # (the same clamping outside the grid), in C.
        from scipy.ndimage import map_coordinates
        coords = np.stack([(np.asarray(ad.lift(p[i]).v) - origin[i]) / h for i in range(3)])
        shape = coords.shape[1:]
        out = map_coordinates(np.asarray(coefficients), coords.reshape(3, -1), order=3,
                              prefilter=False, mode="nearest")
        return ad.Dual(out.reshape(shape))


NUMPY_OPS = NumpyOps()
