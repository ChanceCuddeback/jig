"""Minimal forward-mode automatic differentiation on NumPy arrays.

A ``Dual`` carries a value array ``v`` and its gradient ``g`` with respect to the
design-parameter vector theta, stored with shape ``(P,) + v.shape``.  ``g`` is
``None`` for quantities that do not depend on design parameters, which keeps
high-resolution, gradient-free evaluation (e.g. for export) cheap.

Forward mode suits this problem: a CAD design has few parameters (P ~ 1-100)
but the SDF is evaluated at many points (N ~ 1e4-1e6), and the cost is O(P*N).

The interface is deliberately small so a JAX backend can replace it later:
geometry nodes only use the functions in this module, never NumPy directly.
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-12


class Dual:
    __slots__ = ("v", "g")

    def __init__(self, v, g=None):
        self.v = np.asarray(v, dtype=float)
        self.g = g

    # -- helpers -----------------------------------------------------------
    @property
    def shape(self):
        return self.v.shape

    def _grad_as(self, shape):
        """Gradient broadcast to ``(P,) + shape`` (or None)."""
        if self.g is None:
            return None
        g = self.g
        extra = len(shape) - (g.ndim - 1)
        if extra > 0:
            g = g.reshape((g.shape[0],) + (1,) * extra + g.shape[1:])
        return np.broadcast_to(g, (g.shape[0],) + tuple(shape))

    # -- arithmetic ----------------------------------------------------------
    def __add__(self, o):
        o = lift(o)
        v = self.v + o.v
        return Dual(v, _gsum(self._grad_as(v.shape), o._grad_as(v.shape)))

    __radd__ = __add__

    def __neg__(self):
        return Dual(-self.v, None if self.g is None else -self.g)

    def __sub__(self, o):
        return self + (-lift(o))

    def __rsub__(self, o):
        return lift(o) + (-self)

    def __mul__(self, o):
        o = lift(o)
        v = self.v * o.v
        ga, gb = self._grad_as(v.shape), o._grad_as(v.shape)
        return Dual(v, _gsum(None if ga is None else ga * o.v,
                             None if gb is None else gb * self.v))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = lift(o)
        v = self.v / o.v
        ga, gb = self._grad_as(v.shape), o._grad_as(v.shape)
        return Dual(v, _gsum(None if ga is None else ga / o.v,
                             None if gb is None else -gb * self.v / (o.v * o.v)))

    def __rtruediv__(self, o):
        return lift(o) / self

    def __pow__(self, n: float):
        v = self.v ** n
        g = None if self.g is None else self.g * (n * self.v ** (n - 1))
        return Dual(v, g)

    def __repr__(self):
        return f"Dual(v={self.v!r}, has_grad={self.g is not None})"


def lift(x) -> Dual:
    return x if isinstance(x, Dual) else Dual(x, None)


def _gsum(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return a + b


def _chain(x: Dual, v, dv):
    """Result of an elementwise function with value v and local derivative dv."""
    return Dual(v, None if x.g is None else x.g * dv)


# -- elementwise functions ---------------------------------------------------

def sqrt(x):
    x = lift(x)
    v = np.sqrt(np.maximum(x.v, 0.0))
    return _chain(x, v, 0.5 / np.maximum(v, 1e-9))


def abs_(x):
    x = lift(x)
    return _chain(x, np.abs(x.v), np.sign(x.v))


def tanh(x):
    x = lift(x)
    t = np.tanh(x.v)
    return _chain(x, t, 1.0 - t * t)


def sin(x):
    x = lift(x)
    return _chain(x, np.sin(x.v), np.cos(x.v))


def cos(x):
    x = lift(x)
    return _chain(x, np.cos(x.v), -np.sin(x.v))


def where(cond, a, b):
    a, b = lift(a), lift(b)
    v = np.where(cond, a.v, b.v)
    ga, gb = a._grad_as(v.shape), b._grad_as(v.shape)
    if ga is None and gb is None:
        return Dual(v)
    P = (ga if ga is not None else gb).shape[0]
    z = np.zeros((P,) + v.shape)
    return Dual(v, np.where(cond, z if ga is None else ga, z if gb is None else gb))


def pick(values, index):
    """``values[index]`` per point, from a list of scalars."""
    values = [lift(x) for x in values]
    v = np.array([float(x.v) for x in values])[index]
    grads = [x.g for x in values if x.g is not None]
    if not grads:
        return Dual(v)
    zero = np.zeros(len(grads[0]))
    g = np.stack([zero if x.g is None else x.g.reshape(len(zero)) for x in values], axis=1)
    return Dual(v, g[:, index])


def maximum(a, b):
    a, b = lift(a), lift(b)
    return where(a.v >= b.v, a, b)


def minimum(a, b):
    a, b = lift(a), lift(b)
    return where(a.v <= b.v, a, b)


def clip(x, lo, hi):
    x = lift(x)
    v = np.clip(x.v, lo, hi)
    return _chain(x, v, ((x.v > lo) & (x.v < hi)).astype(float))


def smin(a, b, k):
    """Polynomial smooth minimum (Inigo Quilez). k is a blend radius; k<=0 -> min."""
    a, b, k = lift(a), lift(b), lift(k)
    if np.all(k.v <= 0):
        return minimum(a, b)
    h = clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def smax(a, b, k):
    return -smin(-lift(a), -lift(b), k)


def length(*comps):
    s = comps[0] * comps[0]
    for c in comps[1:]:
        s = s + c * c
    return sqrt(s + _EPS)


def stack_grad(d: Dual, P: int):
    """Dense gradient (P,)+shape, zeros if the value is parameter-independent."""
    if d.g is None:
        return np.zeros((P,) + d.v.shape)
    return np.ascontiguousarray(d._grad_as(d.v.shape))
