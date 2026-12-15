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

# Two faces more than 170 degrees apart (a thin gap) are filleted as if at
# 170: the exact expression is singular at 180.
FILLET_MIN_COS = float(np.cos(np.radians(170.0)))
# Faces within 0.08 degrees of parallel are flush: one face, no edge to fillet.
FLUSH_COS = 1.0 - 1e-6
# Steps of the search for the ball's centre.  Where the faces are flat the
# first is exact; on the parametric bracket (r = 8 mm) 16 leave 2e-5 mm.
BALL_STEPS = 16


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
    def where(self, cond, a, b): raise NotImplementedError

    def only_where(self, mask, fn, p, default):
        """``fn(p)`` at the points where ``mask`` holds, ``default``
        elsewhere.  A backend may skip the other points or evaluate them all."""
        raise NotImplementedError

    def stop(self, x):
        """``x`` without its derivatives."""
        raise NotImplementedError

    def gradient(self, field, p):
        """``field(p)`` and its three derivatives with respect to ``p``, for
        a field without other derivatives."""
        raise NotImplementedError

    def repeat(self, step, x, y, n, tol, where):
        """``y <- step(x, y)`` at most ``n`` times, on points without
        derivatives.  A backend may stop where y moves less than ``tol``,
        and skip the points outside ``where``, whose result is not used."""
        raise NotImplementedError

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

    def rolling_ball(self, fields, still, p, r):
        """Union of the solids with distance functions ``fields`` (each maps
        points to values), its concave edges filleted with radius ``r``.

        This is the filleting (S grown by r) shrunk by r of Rossignac &
        Requicha 1986: ``r - |y - p|``, with y the nearest point to p where
        the centre of a ball of radius r clears every solid (theory (4.2)).
        ``still`` are the same functions without derivatives, for the search
        for y.  r <= 0 gives the sharp union."""
        values = [f(p) for f in fields]
        sharp = values[0]
        for v in values[1:]:
            sharp = self.minimum(sharp, v)
        r0 = self.value(r)
        # A point no deeper than r whose ball touches two solids is within 3r
        # of both (2r on the fillet itself).  Deeper points keep the sharp value.
        close = sum((self.value(v) < 3.0 * r0).astype(int) for v in values) >= 2
        close = close & (self.value(sharp) > -r0)

        # Where a ball moved off the nearest solid clears the others too, the
        # nearest point is that one and phi is the sharp value: no search.
        def blocked(q):
            q, r0 = tuple(self.stop(x) for x in q), self.const(self.value(self.stop(r)))
            start = self._starts(still, q, r0)[0]
            return self.const(self.value(self._clearance(still, start)) < self.value(r0) - 1e-6)
        stuck = self.only_where(close, blocked, p, self.const(0.0 * self.value(sharp)))
        return self.only_where(close & (self.value(stuck) > 0),
                               lambda q: self._rolling_ball(fields, still, q, r), p, sharp)

    def _rolling_ball(self, fields, still, p, r):
        r0 = self.const(self.value(self.stop(r)))
        x = tuple(self.stop(q) for q in p)
        # The places a ball fits are not a convex set, so the search can end
        # at a way out that is not the shortest: try one off each solid.
        # A solid 3r away touches no ball that matters, and is no way out.
        best = None
        for f, start in zip(still, self._starts(still, x, r0)[1:]):
            y = self.repeat(lambda x, y: self._ball_centre(still, x, y, r0)[0], x, start,
                            BALL_STEPS, 1e-7, self.value(f(x)) < 3.0 * self.value(r0))
            y, size, weights = self._ball_centre(still, x, y, r0)
            fits = ((self.value(self._clearance(still, y)) > self.value(r0) - 1e-3)
                    & (self.value(f(x)) < 3.0 * self.value(r0)))
            found = [self.where(fits, size, size + 1e3 * r0), size, *y, *weights]
            if best is None:
                best = found
            else:
                shorter = self.value(found[0]) < self.value(best[0])
                best = [self.where(shorter, a, b) for a, b in zip(found, best)]
        size, y, weights = best[1], best[2:5], best[5:]
        sharp = fields[0](p)
        for f in fields[1:]:
            sharp = self.minimum(sharp, f(p))
        # y solves a constrained minimization, so to first order |y - x|
        # follows the constraints alone (envelope theorem): y stays put.
        for f, w in zip(fields, weights):
            gap = r - f(y)
            size = size + w * (gap - self.stop(gap))
        for q, a, b in zip(p, x, y):
            size = size - (b - a) / self.stop(size) * (q - a)
        return self.minimum(sharp, r - size)

    def _clearance(self, still, y):
        out = still[0](y)
        for f in still[1:]:
            out = self.minimum(out, f(y))
        return out

    def _starts(self, still, x, r):
        """Where the search starts: ``x`` moved off one solid alone until it
        clears it by ``r``.  The first is for the nearest (or deepest) solid,
        then one for each.  From there on the normals are read outside the
        solids, away from the kinks in their middles.  At a point midway
        between two faces either is nearest; reading it 1e-6 mm aside makes
        that choice the same on every backend, where rounding would make it
        at random."""
        aside = tuple(q + d for q, d in zip(x, (1.0e-6, 0.7e-6, 0.4e-6)))
        starts, value, nearest = [], None, None
        for f in still:
            v, n = self._normal(f, aside)
            start = tuple(a + (r - v) * m for a, m in zip(x, n))
            starts.append(start)
            if value is None:
                value, nearest = v, start
            else:
                nearer = self.value(v) < self.value(value)
                value = self.where(nearer, v, value)
                nearest = tuple(self.where(nearer, a, b) for a, b in zip(start, nearest))
        return [nearest, *starts]

    def _ball_centre(self, still, x, y, r):
        """One step of the search: the nearest point to ``x`` that clears
        every solid by ``r``, the solids' distances linearized at ``y``.
        Returns it, its distance from x, and that distance's derivative with
        respect to each solid's clearance.  For convex solids each step is
        feasible and no farther than the last (the concave-convex procedure,
        Yuille & Rangarajan 2003)."""
        n = len(still)
        values, normals = zip(*(self._normal(f, y) for f in still))
        u = [r - v + sum(m * (b - a) for m, a, b in zip(nm, x, y))
             for v, nm in zip(values, normals)]
        zero = 0.0 * u[0]
        best, lam = zero, [zero] * n            # best = |step|^2, lam its multipliers

        # The dual's maximum sits on one set of touched solids, at most three
        # in space, where every multiplier is positive: try them all.
        def offer(best, lam, members, values, ok):
            for v in values:
                ok = ok & (self.value(v) > 0)
            size2 = sum(v * u[m] for v, m in zip(values, members))
            ok = ok & (self.value(size2) > self.value(best))
            new = dict(zip(members, values))
            return (self.where(ok, size2, best),
                    [self.where(ok, new.get(m, zero), lam[m]) for m in range(n)])

        for i in range(n):
            best, lam = offer(best, lam, (i,), (u[i],), True)
        c = {(i, j): self.clip(sum(a * b for a, b in zip(normals[i], normals[j])),
                               FILLET_MIN_COS, FLUSH_COS)
             for i in range(n) for j in range(i + 1, n)}
        for (i, j), a in c.items():
            s = 1.0 - a * a
            best, lam = offer(best, lam, (i, j), ((u[i] - a * u[j]) / s, (u[j] - a * u[i]) / s),
                              self.value(a) < FLUSH_COS)
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    a, b, d = c[i, j], c[i, k], c[j, k]
                    det = 1.0 + 2.0 * a * b * d - a * a - b * b - d * d
                    ok = self.value(det) > 1e-6
                    det = self.where(ok, det, 1.0)
                    best, lam = offer(best, lam, (i, j, k), (
                        ((1.0 - d * d) * u[i] + (b * d - a) * u[j] + (a * d - b) * u[k]) / det,
                        ((b * d - a) * u[i] + (1.0 - b * b) * u[j] + (a * b - d) * u[k]) / det,
                        ((a * d - b) * u[i] + (a * b - d) * u[j] + (1.0 - a * a) * u[k]) / det), ok)
        centre = tuple(x[a] + sum(l * nm[a] for l, nm in zip(lam, normals)) for a in range(3))
        size = self.sqrt(self.where(self.value(best) > 0, best, 1.0))
        return centre, size, [l / size for l in lam]

    def _normal(self, field, p):
        """``field`` and its unit gradient at ``p``."""
        v, g = self.gradient(field, p)
        size = self.length(*g)
        return v, [x / size for x in g]


def _interpolate(sample, origin, h, p):
    """``sample`` at points ``p`` in grid units; where ``p`` carries
    derivatives, so does the result, by central differences of 1e-4 h."""
    p = [ad.lift(q) for q in p]
    coords = np.stack([(np.asarray(p[i].v) - origin[i]) / h for i in range(3)])
    shape = coords.shape[1:]
    flat = coords.reshape(3, -1)
    v, g, step = sample(flat).reshape(shape), None, 1e-4
    for i in range(3):
        if p[i].g is not None:
            d = np.zeros((3, 1))
            d[i] = step
            slope = ((sample(flat + d) - sample(flat - d)) / (2.0 * step * h)).reshape(shape)
            g = p[i]._grad_as(shape) * slope + (0.0 if g is None else g)
    return ad.Dual(v, g)


# Points per block: small enough that a block's arrays stay in the cache and
# are not fetched from the system anew for every operation.  On a generated
# bracket of a million points it is 4 times as fast as all of them at once,
# and 1.4 times as fast as blocks of 32768.  Threads on top gained little.
_BLOCK = 8192


def in_blocks(fn, points):
    """``fn`` of the coordinates ``points`` (three (N,) arrays), evaluated
    block by block.  Points do not interact, so the blocks change nothing."""
    n = len(points[0])
    parts = []
    for i in range(0, n, _BLOCK):
        q = tuple(ad.Dual(x[i:i + _BLOCK]) for x in points)
        out = ad.lift(fn(q))
        parts.append((np.broadcast_to(out.v, q[0].shape), out._grad_as(q[0].shape)))
    v = np.concatenate([a for a, _ in parts])
    P = next((g.shape[0] for _, g in parts if g is not None), None)
    if P is None:
        return ad.Dual(v)
    return ad.Dual(v, np.concatenate([np.zeros((P, a.shape[0])) if g is None else g
                                      for a, g in parts], axis=1))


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
    def where(self, cond, a, b): return ad.where(cond, a, b)

    def only_where(self, mask, fn, p, default):
        default = ad.lift(default)
        mask = np.broadcast_to(mask, default.shape)
        if not mask.any():
            return default
        q = [np.broadcast_to(ad.lift(x).v, mask.shape)[mask] for x in p]
        out = in_blocks(fn, q)
        v = default.v.copy()
        v[mask] = out.v
        if default.g is None and out.g is None:
            return ad.Dual(v)
        P = (default if default.g is not None else out).g.shape[0]
        g = np.zeros((P,) + v.shape) if default.g is None else np.array(default._grad_as(v.shape))
        g[:, mask] = 0.0 if out.g is None else out._grad_as(out.shape)
        return ad.Dual(v, g)

    def stop(self, x): return ad.Dual(ad.lift(x).v)

    def gradient(self, field, p):
        shape = np.shape(p[0].v)
        seeds = np.eye(3).reshape((3, 3) + (1,) * len(shape))
        out = field(tuple(ad.Dual(q.v, np.broadcast_to(seeds[:, i], (3,) + shape))
                          for i, q in enumerate(p)))
        g = np.zeros((3,) + shape) if out.g is None else out._grad_as(shape)
        return ad.Dual(out.v), [ad.Dual(c) for c in g]

    def repeat(self, step, x, y, n, tol, where):
        x, y = (np.stack([ad.lift(c).v for c in a]) for a in (x, y))
        live = np.flatnonzero(where)
        for _ in range(n):
            new = step(*(tuple(ad.Dual(c) for c in a[:, live]) for a in (x, y)))
            new = np.stack([c.v for c in new])
            moved = np.abs(new - y[:, live]).max(0) > tol
            y[:, live] = new
            live = live[moved]
            if not len(live):
                break
        return tuple(ad.Dual(c) for c in y)

    def length(self, *comps): return ad.length(*comps)
    def smin(self, a, b, k): return ad.smin(a, b, k)

    def interp_grid(self, values, origin, h, p):
        from scipy.ndimage import map_coordinates
        return _interpolate(lambda c: map_coordinates(np.asarray(values), c, order=1, mode="nearest"),
                            origin, h, p)

    def interp_bspline(self, coefficients, origin, h, p):
        # SciPy's cubic interpolation without prefilter is spline.evaluate
        # (the same clamping outside the grid), in C.
        from scipy.ndimage import map_coordinates
        return _interpolate(lambda c: map_coordinates(np.asarray(coefficients), c, order=3,
                                                      prefilter=False, mode="nearest"), origin, h, p)


NUMPY_OPS = NumpyOps()
