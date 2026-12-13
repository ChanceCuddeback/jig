"""Surface extraction: from a sampled SDF to a triangle mesh.

``realize(..., method=...)`` chooses one of these (theory manual §11.1):

``mc``               marching cubes with Lewiner's tables (scikit-image).  The
                     default: one vertex per crossed grid edge, so sharp edges
                     are cut off at about the grid spacing.
``mc-lorensen``      marching cubes with the original 1987 tables.
``mc-project``       ``mc``, then each vertex moved onto the zero level set
                     with Newton steps along the SDF gradient.
``dual-contouring``  one vertex per cell, at the point nearest the tangent
                     planes at its exact edge crossings (Ju et al. 2002),
                     which keeps sharp edges and corners.  Closed, but not
                     always a 2-manifold: good for analysis (fTetWild takes
                     it), not always for printing (theory manual §11.1).

Every method reads the same sampled field, so they differ only in where the
vertices go and how they are connected.  ``mc-project`` and
``dual-contouring`` also query the shape near the surface.
"""

from __future__ import annotations

import numpy as np

from ..errors import ModelError

METHODS = ("mc", "mc-lorensen", "mc-project", "dual-contouring")

# Ju et al. (2002) §2.3: singular values of the normals' matrix below 0.1
# are truncated; the eigenvalues of A = sum n n^T are their squares.
QEF_TRUNCATION = 0.1


def sdf_gradient(shape, values: dict, points: np.ndarray, step: float) -> np.ndarray:
    """Gradient of the SDF at ``points`` (N, 3) by central differences.

    Differences rather than dual numbers: a ``SampledField`` (every generated
    design) has no derivative with respect to the point, so dual numbers would
    silently drop its part of a blended shape."""
    pts = np.asarray(points, float)
    grad = np.empty_like(pts)
    for i in range(3):
        d = np.zeros(3)
        d[i] = step
        grad[:, i] = (shape.evaluate(pts + d, values) - shape.evaluate(pts - d, values)) / (2 * step)
    return grad


def project_to_surface(shape, values: dict, points: np.ndarray, h: float,
                       iters: int = 2) -> np.ndarray:
    """Move ``points`` onto the zero level set with Newton steps
    ``x <- x - phi grad(phi) / |grad(phi)|^2``, each step capped at ``h/2`` so a
    point near a kink cannot jump to another part of the surface."""
    x = np.array(points, float)
    for _ in range(iters):
        phi = shape.evaluate(x, values)
        g = sdf_gradient(shape, values, x, 1e-3 * h)
        g2 = np.einsum("ij,ij->i", g, g)
        step = np.where(g2 > 1e-12, phi / np.maximum(g2, 1e-12), 0.0)[:, None] * g
        n = np.linalg.norm(step, axis=1, keepdims=True)
        x -= step * np.minimum(1.0, 0.5 * h / np.maximum(n, 1e-300))
    return x


def marching_cubes(field: np.ndarray, h: float, method: str = "lewiner"):
    """Vertices (in grid units times ``h``, from the field's first sample) and faces."""
    from skimage.measure import marching_cubes as mc
    verts, faces, _, _ = mc(field, level=0.0, spacing=(h,) * 3, method=method)
    return verts, faces.astype(np.int64)


# The four cells around a grid edge along axis a, as offsets (in the two other
# axes, taken in right-handed order) of the cell from the edge's lower node.
# Listed counter-clockwise seen from +a, so the quad's normal points along +a.
_RING = ((-1, -1), (0, -1), (0, 0), (-1, 0))


def edge_roots(g, f0: np.ndarray, f1: np.ndarray, tol: float, iters: int = 16) -> np.ndarray:
    """Roots ``t`` in [0, 1] of ``g(t)`` (vectorized over edges), given
    ``g(0) = f0`` and ``g(1) = f1`` of opposite signs: the Illinois variant of
    regula falsi (Dowell & Jarratt 1971), which keeps the root bracketed and
    converges superlinearly where false position alone stalls.  The first
    step is the linear interpolation (11.4); edges stop once
    ``|g(t)| <= tol``, all of them after ``iters`` evaluations."""
    a, b = np.zeros_like(f0), np.ones_like(f0)
    fa, fb = np.array(f0, float), np.array(f1, float)
    side = np.zeros(len(f0), int)          # which end moved last: -1 b, +1 a
    t = fa / (fa - fb)
    todo = np.ones(len(f0), bool)
    for _ in range(iters):
        if not todo.any():
            break
        k = np.flatnonzero(todo)
        t[k] = (a[k] * fb[k] - b[k] * fa[k]) / (fb[k] - fa[k])
        ft = g(k, t[k])
        same_b = ft * fb[k] > 0
        same_a = ft * fa[k] > 0
        kb, ka = k[same_b], k[same_a & ~same_b]
        b[kb], fb[kb] = t[kb], ft[same_b]
        fa[kb[side[kb] == -1]] *= 0.5
        side[kb] = -1
        a[ka], fa[ka] = t[ka], ft[same_a & ~same_b]
        fb[ka[side[ka] == 1]] *= 0.5
        side[ka] = 1
        todo[k[np.abs(ft) <= tol]] = False
    return t


def dual_contour(field: np.ndarray, h: float, shape, values: dict | None = None,
                 origin=(0.0, 0.0, 0.0)):
    """Dual contouring (Ju et al. 2002) of the zero level set of ``field``,
    the samples of ``shape`` ``h`` apart from ``origin``.

    Every cell that the surface crosses gets one vertex, at the least-squares
    point of the tangent planes at its edge crossings (``_qef_vertices``);
    every crossed grid edge becomes a quad joining the vertices of its four
    cells, split into two triangles along the shorter diagonal.  The
    crossings are exact: roots of ``shape`` along each crossed edge
    (``edge_roots``), as Ju et al. take them.  An edge to a sample on the
    border of ``field``, which must be outside (positive) and may have been
    set there to close the part, keeps the linear crossing (11.4).

    Returns ``(vertices, faces)`` with vertices in the same frame as
    ``marching_cubes`` (``origin`` added), faces wound outward.
    """
    if shape is None:
        raise ModelError("dual contouring needs the shape, for its crossings and normals")
    values = values or {}
    origin = np.asarray(origin, float)
    f = np.asarray(field, float)
    n = np.array(f.shape)
    inside = f < 0
    cell_shape = tuple(n - 1)
    count = np.zeros(cell_shape)
    total = np.zeros(cell_shape + (3,))
    crossings = []                  # per axis: lower node indices, point, sign
    for a in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[a], hi[a] = slice(0, -1), slice(1, None)
        f0, f1 = f[tuple(lo)], f[tuple(hi)]
        idx = np.argwhere(inside[tuple(lo)] != inside[tuple(hi)])
        a0, a1 = f0[tuple(idx.T)], f1[tuple(idx.T)]
        t = a0 / (a0 - a1)
        interior = np.all(idx > 0, axis=1) & np.all(idx < n - 1, axis=1) & (idx[:, a] < n[a] - 2)
        if interior.any():
            x0 = idx[interior] * h + origin

            def g(k, tk, x0=x0, a=a):
                x = x0[k].copy()
                x[:, a] += tk * h
                return shape.evaluate(x, values)

            t[interior] = edge_roots(g, a0[interior], a1[interior], 1e-9 * h)
        p = idx.astype(float)
        p[:, a] += t
        crossings.append((idx, p, a0 < 0))
        # each crossing belongs to the four cells around its edge
        b, c = (a + 1) % 3, (a + 2) % 3
        for db, dc in _RING:
            cell = idx.copy()
            cell[:, b] += db
            cell[:, c] += dc
            ok = np.all((cell >= 0) & (cell < n - 1), axis=1)
            np.add.at(count, tuple(cell[ok].T), 1)
            np.add.at(total, tuple(cell[ok].T), p[ok])

    active = count > 0
    vid = np.full(cell_shape, -1, dtype=np.int64)
    vid[active] = np.arange(int(active.sum()))
    mass = total[active] / count[active][:, None]            # grid units
    verts = _qef_vertices(crossings, vid, active, mass, n, h, shape, values, origin)
    verts = verts * h + origin

    tris = []
    for a, (idx, _, lower_inside) in enumerate(crossings):
        b, c = (a + 1) % 3, (a + 2) % 3
        ring = []
        for db, dc in _RING:
            cell = idx.copy()
            cell[:, b] += db
            cell[:, c] += dc
            ring.append(cell)
        ok = np.all([np.all((r >= 0) & (r < n - 1), axis=1) for r in ring], axis=0)
        q = np.stack([vid[tuple(r[ok].T)] for r in ring], axis=1)       # (K, 4)
        # outward is +a when the lower node is inside, so flip the others
        flip = ~lower_inside[ok]
        q[flip] = q[flip][:, ::-1]
        # split along the shorter diagonal
        d02 = np.linalg.norm(verts[q[:, 0]] - verts[q[:, 2]], axis=1)
        d13 = np.linalg.norm(verts[q[:, 1]] - verts[q[:, 3]], axis=1)
        short02 = d02 <= d13
        tris.append(np.concatenate([
            q[short02][:, [0, 1, 2]], q[short02][:, [0, 2, 3]],
            q[~short02][:, [0, 1, 3]], q[~short02][:, [1, 2, 3]]]))
    faces = np.concatenate(tris) if tris else np.zeros((0, 3), np.int64)
    return verts, faces


def _qef_vertices(crossings, vid, active, mean, n, h, shape, values, origin):
    """Per cell, minimize sum_i (n_i . (x - p_i))^2 over the cell's crossings.

    Solved as x = c + A^+ (b - A c) about the mass point c (the centroid of
    the crossings), with A's eigenvalues below ``QEF_TRUNCATION**2`` dropped:
    Ju et al. (2002, §2.3) truncate the singular values below 0.1 of the
    matrix whose rows are the unit normals, and A's eigenvalues are their
    squares.  Along a flat face the vertex stays at the mass point; along an
    edge it moves onto the edge; at a corner onto the corner.  The result is
    clamped to the cell, which Ju et al. do not do."""
    m = len(mean)
    A = np.zeros((m, 3, 3))
    rhs = np.zeros((m, 3))
    for a, (idx, p, _) in enumerate(crossings):
        nrm = sdf_gradient(shape, values, p * h + origin, 1e-3 * h)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        nn = nrm[:, :, None] * nrm[:, None, :]
        nb = nrm * np.einsum("ij,ij->i", nrm, p)[:, None]
        b, c = (a + 1) % 3, (a + 2) % 3
        for db, dc in _RING:
            cell = idx.copy()
            cell[:, b] += db
            cell[:, c] += dc
            ok = np.all((cell >= 0) & (cell < n - 1), axis=1)
            k = vid[tuple(cell[ok].T)]
            np.add.at(A, k, nn[ok])
            np.add.at(rhs, k, nb[ok])
    w, V = np.linalg.eigh(A)
    keep = w >= QEF_TRUNCATION**2
    winv = np.where(keep, 1.0 / np.where(keep, w, 1.0), 0.0)
    r = rhs - np.einsum("kij,kj->ki", A, mean)
    x = mean + np.einsum("kij,kj->ki", V, winv * np.einsum("kji,kj->ki", V, r))
    lo = np.argwhere(active).astype(float)
    return np.clip(x, lo, lo + 1)
