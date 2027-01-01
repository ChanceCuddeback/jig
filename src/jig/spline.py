"""Cubic B-spline fields: the design representation of the shape stage.

A field is a grid of coefficients ``c`` (node ``m`` at ``origin + h * m``)
and its value at a point is

    phi(x) = sum_m c_m N((x - x0)/h - m1) N((y - y0)/h - m2) N((z - z0)/h - m3)

with ``N`` the cubic B-spline (theory manual §11.2).  ``phi`` is C2, each
point depends on the 4 x 4 x 4 coefficients around it, and ``phi`` is linear
in ``c``.  Outside the grid the index is clamped to the nearest node, so
coefficient grids carry a border of ``PAD`` nodes beyond the region they
describe (``coefficient_grid``).

Two evaluators share the weights below:

* ``evaluate`` at arbitrary points;
* ``LatticeBasis`` at points that form a regular lattice (the analysis'
  sub-cell samples), where the basis is a product of three sparse 1D
  matrices: ``B c`` and ``B^T g`` cost almost nothing.
"""

from __future__ import annotations

import itertools

import numpy as np
from scipy import ndimage, sparse

PAD = 2     # coefficient nodes beyond the described region, on each side
_OFFSETS = (-1, 0, 1, 2)
SLOPE_FLOOR = 1e-3      # keeps ``distance`` finite where |grad phi| = 0; a distance has slope 1


def weights(u):
    """The four cubic B-spline weights of nodes ``i0 - 1 .. i0 + 2`` at
    fractional position ``u`` in [0, 1) past node ``i0``.  They sum to 1."""
    u2, u3 = u * u, u * u * u
    return [(1.0 - u) ** 3 / 6.0,
            (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0,
            (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0,
            u3 / 6.0]


def dweights(u):
    """Derivatives of ``weights`` with respect to ``u``."""
    u2 = u * u
    return [-0.5 * (1.0 - u) ** 2,
            1.5 * u2 - 2.0 * u,
            -1.5 * u2 + u + 0.5,
            0.5 * u2]


def _locate(t, n):
    """Node indices (clamped to [0, n-1]) and local coordinate of ``t``."""
    i0 = np.floor(t)
    u = t - i0
    i0 = i0.astype(int)
    return [np.clip(i0 + k, 0, n - 1) for k in _OFFSETS], u


def evaluate(c, origin, h, p, deriv: int | None = None):
    """``phi`` (or ``d phi / d x_deriv``) at points ``p = (x, y, z)``, each
    an array of any shape."""
    idx, w = [], []
    for a in range(3):
        i, u = _locate((p[a] - origin[a]) / h, c.shape[a])
        idx.append(i)
        w.append([wk / h for wk in dweights(u)] if a == deriv else weights(u))
    out = 0.0
    for i in range(4):
        for j in range(4):
            wij = w[0][i] * w[1][j]
            for k in range(4):
                out = out + wij * w[2][k] * c[idx[0][i], idx[1][j], idx[2][k]]
    return out


def gradient(c, origin, h, points: np.ndarray) -> np.ndarray:
    """Spatial gradient of ``phi`` at ``points`` (N, 3), (N, 3)."""
    p = tuple(points[:, a] for a in range(3))
    return np.stack([evaluate(c, origin, h, p, deriv=a) for a in range(3)], axis=1)


def slope_size(g):
    """``|grad phi|`` from its three components, never below SLOPE_FLOOR."""
    return np.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2] + SLOPE_FLOOR ** 2)


def distance(c, origin, h, p):
    """The distance to the zero level set of ``phi``, right to first order at
    the surface: ``phi / |grad phi|`` at points ``p``.

    ``phi``'s own slope means nothing: any multiple of it has the same
    surface.  What reads a shape reads a distance, though (the fill's ramp,
    theory (5.2), and the interfaces' blends), and an optimizer that moves
    the coefficients finds that out: a flat ``phi`` spreads partial material
    past the surface, which carries load in the model only."""
    idx, w, dw = [], [], []
    for a in range(3):
        i, u = _locate((p[a] - origin[a]) / h, c.shape[a])
        idx.append(i)
        w.append(weights(u))
        dw.append([wk / h for wk in dweights(u)])
    phi, gx, gy, gz = 0.0, 0.0, 0.0, 0.0
    for i in range(4):
        for j in range(4):
            # Along z first: its value and derivative, for this (i, j).
            q, dq = 0.0, 0.0
            for k in range(4):
                ck = c[idx[0][i], idx[1][j], idx[2][k]]
                q, dq = q + w[2][k] * ck, dq + dw[2][k] * ck
            wij = w[0][i] * w[1][j]
            phi, gz = phi + wij * q, gz + wij * dq
            gx, gy = gx + dw[0][i] * w[1][j] * q, gy + w[0][i] * dw[1][j] * q
    return phi / slope_size((gx, gy, gz))


def _axis_matrix(t: np.ndarray, n: int, deriv: bool = False) -> sparse.csr_matrix:
    """(len(t), n): the 1D weights of each position ``t`` (in node units)."""
    idx, u = _locate(t, n)
    w = dweights(u) if deriv else weights(u)
    rows = np.repeat(np.arange(len(t)), 4)
    cols = np.stack(idx, 1).ravel()
    vals = np.stack(w, 1).ravel()
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(t), n))   # clamped duplicates add


def _along(M, t: np.ndarray, a: int) -> np.ndarray:
    """Apply the matrix ``M`` along axis ``a`` of ``t``."""
    t = np.moveaxis(t, a, 0)
    out = (M @ t.reshape(t.shape[0], -1)).reshape((M.shape[0],) + t.shape[1:])
    return np.moveaxis(out, 0, a)


class LatticeBasis:
    """The basis at fixed ``points`` (N, 3) whose coordinates form a lattice:
    each axis takes few distinct values (the analysis' sub-cell centres do).

    ``basis(c)`` is ``phi`` at the points, (N,); ``basis.T(g)`` is the
    transpose, ``sum_n g_n N_m(x_n)`` on the coefficient grid.  ``deriv``
    gives the derivative along that axis instead."""

    def __init__(self, origin, h: float, shape: tuple, points: np.ndarray, deriv: int | None = None):
        self.shape = tuple(int(n) for n in shape)
        pts = np.asarray(points, float)
        tol = 1e-7 * h
        self.mats, inv = [], []
        for a in range(3):
            key, first, i = np.unique(np.round(pts[:, a] / tol), return_index=True, return_inverse=True)
            t = (pts[first, a] - origin[a]) / h
            M = _axis_matrix(t, self.shape[a], deriv == a)
            self.mats.append(M / h if deriv == a else M)
            inv.append(i.ravel())
        self.lattice = tuple(M.shape[0] for M in self.mats)
        self.flat = np.ravel_multi_index(tuple(inv), self.lattice)

    def __call__(self, c: np.ndarray) -> np.ndarray:
        t = np.asarray(c, float).reshape(self.shape)
        for a, M in enumerate(self.mats):
            t = _along(M, t, a)
        return t.ravel()[self.flat]

    def T(self, g: np.ndarray) -> np.ndarray:
        g = np.asarray(g, float)
        lead = g.shape[:-1]                       # several rows at once: (R, N)
        g = g.reshape(-1, g.shape[-1])
        out = []
        for row in g:
            t = np.bincount(self.flat, row, minlength=int(np.prod(self.lattice))).reshape(self.lattice)
            for a, M in enumerate(self.mats):
                t = _along(M.T.tocsr(), t, a)
            out.append(t)
        return np.stack(out).reshape(lead + self.shape)


def scattered(shape: tuple, origin, h: float, points: np.ndarray) -> list:
    """The basis at any ``points`` (N, 3), as sparse (N, coefficients)
    matrices: its values, then its derivatives along x, y and z."""
    n = len(points)
    idx, w, dw = [], [], []
    for a in range(3):
        i, u = _locate((points[:, a] - origin[a]) / h, shape[a])
        idx.append(np.stack(i))
        w.append(np.stack(weights(u)))
        dw.append(np.stack(dweights(u)) / h)
    cols = np.ravel_multi_index((idx[0][:, None, None], idx[1][None, :, None], idx[2][None, None]),
                                shape).reshape(64, n)
    rows = np.broadcast_to(np.arange(n), (64, n))
    out = []
    for deriv in (None, 0, 1, 2):
        v = [dw[a] if a == deriv else w[a] for a in range(3)]
        vals = v[0][:, None, None] * v[1][None, :, None] * v[2][None, None]
        out.append(sparse.csr_matrix((vals.reshape(-1), (rows.ravel(), cols.ravel())),
                                     shape=(n, int(np.prod(shape)))))
    return out


def fit(values: np.ndarray) -> np.ndarray:
    """Coefficients whose spline passes through ``values`` at the nodes
    (cubic B-spline interpolation, ``scipy.ndimage.spline_filter``).

    The samples are first continued past each face by odd reflection,
    which extends a linear field exactly, so a plane stays a plane right to
    the border; the filter's own boundary condition then acts ``_EXTEND``
    nodes away, where its effect has decayed by 0.27 per node."""
    v = np.pad(np.asarray(values, float), _EXTEND, mode="reflect", reflect_type="odd")
    c = ndimage.spline_filter(v, order=3, mode="mirror")
    return c[(slice(_EXTEND, -_EXTEND),) * 3]


_EXTEND = 8


def node_points(origin, h: float, shape: tuple) -> np.ndarray:
    """Coordinates of every node of a grid, (*shape, 3)."""
    axes = [origin[a] + h * np.arange(shape[a]) for a in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1)


def signed_distance(inside: np.ndarray, h: float) -> np.ndarray:
    """Signed distance (negative inside) to the boundary of a region sampled
    at spacing ``h``, by exact Euclidean distance transforms.  The boundary
    is taken half a sample past the last sample on each side, so the
    distance is right to about ``h / 2``."""
    d = (ndimage.distance_transform_edt(~inside) - ndimage.distance_transform_edt(inside)) * h
    return d + np.where(inside, 0.5 * h, -0.5 * h)


def redistance_samples(phi: np.ndarray, h: float) -> np.ndarray:
    """The signed distance to the zero level set of a field sampled at
    spacing ``h`` (a ``SampledField``'s values), at the same samples: the
    reinitialization of a generated shape (theory §11.2).

    Samples next to the surface (a sample of the other sign among their 26
    neighbours) take the first-order estimate ``phi / |grad phi|`` (central
    differences), capped at the nearest crossing interpolated linearly
    towards those neighbours, ``min theta |o| h``: a point of the surface
    is about that close.
    The cap matters on the ridge of a thin member, where the gradient
    vanishes; uncapped, a member 0.6 mm thick came out 3.5 mm thick.  The
    crossings along grid lines are the usual initialization of fast
    marching (Sethian 1999).  The rest take the exact Euclidean distance
    transform of the inside region (``signed_distance``), right to about
    ``h / 2``."""
    phi = np.asarray(phi, float)
    inside = phi <= 0
    d = signed_distance(inside, h)
    nearest = np.full(phi.shape, np.inf)          # distance to the nearest crossing
    n = phi.ndim
    for off in itertools.product((-1, 0, 1), repeat=n):
        if not any(off):
            continue
        other = np.roll(phi, [-o for o in off], axis=range(n))
        valid = np.ones(phi.shape, bool)          # no wrap-around at the ends
        for a, o in enumerate(off):
            edge = [slice(None)] * n
            edge[a] = slice(-1, None) if o == 1 else slice(0, 1) if o == -1 else slice(0, 0)
            valid[tuple(edge)] = False
        cross = valid & ((other <= 0) != inside)
        with np.errstate(divide="ignore", invalid="ignore"):
            theta = phi / (phi - other)
        length = h * np.sqrt(sum(o * o for o in off))
        nearest = np.where(cross, np.minimum(nearest, theta * length), nearest)
    near = np.isfinite(nearest)
    hi = nearest[near]                            # a point of the surface is this close
    g = np.linalg.norm(np.stack(np.gradient(phi, h)), axis=0)[near]
    with np.errstate(divide="ignore", invalid="ignore"):
        est = np.abs(phi[near]) / g               # first order, exact for a linear field
    est = np.where(np.isfinite(est), est, hi)
    d[near] = np.sign(phi[near]) * np.minimum(est, hi)
    d[near & (phi == 0)] = 0.0
    return d


def thicken(inside: np.ndarray, h: float, t: float) -> np.ndarray:
    """The voxel region ``inside`` (voxels of ``h`` mm) with what is thinner than
    ``t`` mm made that thick, about its own middle.

    Thin is what no ball of diameter ``t`` within the region covers (its
    opening, Serra 1982, leaves it out)."""
    r = 0.5 * t
    depth = h * ndimage.distance_transform_edt(np.pad(inside, 1))[1:-1, 1:-1, 1:-1]
    core = depth > r
    thin = inside & (h * ndimage.distance_transform_edt(~core) > r) if core.any() else inside
    middle = thin & (depth >= ndimage.maximum_filter(depth, size=3) - 0.51 * h)
    return inside | (h * ndimage.distance_transform_edt(~middle) <= r) if middle.any() else inside


def fit_region(sdf, origin, h: float, shape: tuple, sigma: float = 0.0, fine: int = 4,
               least: float = 0.0) -> np.ndarray:
    """Coefficients of a smooth signed distance to the region where
    ``sdf(points (N, 3)) <= 0``.

    The region is sampled ``fine`` times finer than the coefficients, its
    signed distance taken (``signed_distance``), blurred by a Gaussian of
    standard deviation ``sigma`` (mm), and interpolated at the nodes.  Only
    the sign of ``sdf`` is used, so it need not be a distance.  What is thinner
    than ``least`` mm is made that thick first (``thicken``): neither the blur
    nor nodes ``h`` apart keep a thin neck whole."""
    hf = h / fine
    nf = tuple((n - 1) * fine + 1 for n in shape)
    inside = (sdf(node_points(origin, hf, nf).reshape(-1, 3)) <= 0).reshape(nf)
    if least > 0:
        inside = thicken(inside, hf, least)
    d = signed_distance(inside, hf)
    if sigma > 0:
        d = ndimage.gaussian_filter(d, sigma / hf, mode="nearest")
    return fit(d[::fine, ::fine, ::fine])


def redistance(c: np.ndarray, origin, h: float, band: float = 2.5, fine: int = 4) -> np.ndarray:
    """Coefficients of the signed distance to the zero level set of the
    spline ``c``: the reinitialization of the shape stage.

    Within ``band * h`` of the surface the distance is measured to the
    surface point found by Newton projection (``project``), so the surface
    stays where it is; farther out it is a distance transform at spacing
    ``h / fine``."""
    shape = c.shape
    hf = h / fine
    nf = tuple((n - 1) * fine + 1 for n in shape)
    fine_pts = node_points(origin, hf, nf)
    phi_f = evaluate(c, origin, h, tuple(fine_pts[..., a] for a in range(3)))
    d = signed_distance(phi_f <= 0, hf)[::fine, ::fine, ::fine].ravel()
    pts = node_points(origin, h, shape).reshape(-1, 3)
    phi = evaluate(c, origin, h, tuple(pts[:, a] for a in range(3)))
    g = np.linalg.norm(gradient(c, origin, h, pts), axis=1)
    near = np.flatnonzero((g > 0.1) & (np.abs(phi) < band * h * np.maximum(g, 0.1)))
    if near.size:
        foot, ok = project(c, origin, h, pts[near])
        dist = np.sign(phi[near]) * np.linalg.norm(pts[near] - foot, axis=1)
        near, dist = near[ok], dist[ok]
        d[near] = dist
    return fit(d.reshape(shape))


def project(c, origin, h: float, points: np.ndarray, iters: int = 6, tol: float = 1e-6):
    """Points on the zero level set of the spline near ``points`` (N, 3), by
    Newton steps ``x <- x - phi grad phi / |grad phi|^2``, each capped at
    ``h / 2``.  Returns them and whether each converged."""
    x = np.array(points, float)
    for _ in range(iters):
        phi = evaluate(c, origin, h, tuple(x.T))
        g = gradient(c, origin, h, x)
        g2 = np.einsum("ij,ij->i", g, g)
        step = (phi / np.maximum(g2, 1e-12))[:, None] * g
        n = np.linalg.norm(step, axis=1, keepdims=True)
        x -= step * np.minimum(1.0, 0.5 * h / np.maximum(n, 1e-300))
    return x, np.abs(evaluate(c, origin, h, tuple(x.T))) < tol * h


def coefficient_grid(lo, hi, h: float, symmetry: int | None = None, pad: int = PAD):
    """``(origin, shape)`` of a coefficient grid of spacing ``h`` covering the
    box ``[lo, hi]`` with ``pad`` nodes to spare on each side, centred on it.
    Along the ``symmetry`` axis the node count is even, so nodes come in
    mirror pairs about the box's mid-plane and none lies on it."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / h - 1e-9).astype(int) + 1 + 2 * pad
    if symmetry is not None and n[symmetry] % 2:
        n[symmetry] += 1
    origin = 0.5 * (lo + hi) - 0.5 * (n - 1) * h
    return tuple(float(v) for v in origin), tuple(int(v) for v in n)


def mirror(z: np.ndarray, axis: int) -> np.ndarray:
    """Full coefficients from the upper half along ``axis``."""
    return np.concatenate([np.flip(z, axis), z], axis=axis)


def fold(g: np.ndarray, axis: int) -> np.ndarray:
    """Transpose of ``mirror``: the gradient on the upper half.  ``g`` may
    have leading axes; ``axis`` counts from the end, as in (nx, ny, nz)."""
    ax = g.ndim - 3 + axis
    n = g.shape[ax] // 2
    lower, upper = np.split(g, [n], axis=ax)
    return upper + np.flip(lower, ax)
