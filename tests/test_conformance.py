"""Conformance: jig's standard pieces against the papers and reference codes they come from.

Each test names its source and checks jig against that source's published
numbers or formulas, restated here independently of jig's code.  The
other test files check behaviour (convergence, gradients, symmetry); these
check that the method *is* the published one.  docs/theory.md §13.4 lists
what is standard, what is adapted and what is jig's own, and points here.

Reference codes are not copied: top3d (Liu & Tovar 2014) is released for
educational use and mmapy (Deetman's port of Svanberg's MATLAB MMA) is
GPL-3.0.  The tests restate their published formulas and constants instead.
"""

import numpy as np
import pytest
from scipy import ndimage
from scipy.optimize import brentq

from jig.backends.contour import dual_contour
from jig.backends.mesh import sample_sdf
from jig.geometry import Sphere, box_between
from jig.mma import GCMMA, MMA
from jig.optimizers import ConstraintInfo, OCOptimizer, Problem
from jig.physics.discretize import remote_nodal_forces
from jig.physics.fem import LinearElastic, VoxelGrid, hex8_stiffness, subcell_stiffness
from jig.spline import evaluate, fit
from jig.topology import density_filter, project

# ---------------------------------------------------------------------------
# Element: the 8-node hexahedron of top3d (Liu & Tovar 2014)
# ---------------------------------------------------------------------------

# top3d's lk_H8(nu): every entry of the unit-cube, unit-modulus element
# stiffness is one of 14 coefficients k_i = (A[0, i] + A[1, i] nu) / 144,
# times 1 / ((1 + nu)(1 - 2 nu)).
TOP3D_A = np.array([[32, 6, -8, 6, -6, 4, 3, -6, -10, 3, -3, -3, -4, -8],
                    [-48, 0, 0, -24, 24, 0, 0, 0, 12, -12, 0, 12, 12, 12]], float)
# How many of the 576 entries take each k_i in top3d's matrix.
TOP3D_COUNTS = [24, 48, 24, 48, 48, 48, 48, 48, 48, 48, 48, 48, 24, 24]


def test_element_stiffness_is_top3ds_lk_H8():
    """Every entry is the top3d coefficient it should be, at three Poisson's
    ratios at once, and each coefficient appears as often as in top3d.
    (On 2026-12-10 the whole matrix was also compared with top3d.m's
    lk_H8: equal to 1e-16 in the same node and DOF order.)"""
    nus = (0.2, 0.3, 0.45)
    K = np.stack([hex8_stiffness(1.0, nu)[0] * (1 + nu) * (1 - 2 * nu) * 144 for nu in nus], -1)
    k = np.stack([TOP3D_A[0] + TOP3D_A[1] * nu for nu in nus], -1)          # (14, 3)
    which = np.argmin(np.abs(K[:, :, None] - k[None, None]).sum(-1), -1)    # (24, 24)
    np.testing.assert_allclose(K, k[which], atol=1e-12)
    assert np.bincount(which.ravel(), minlength=14).tolist() == TOP3D_COUNTS


def test_element_stiffness_scales_with_the_voxel_edge():
    """In 3D, K_e is proportional to h (B ~ 1/h, det J ~ h^3)."""
    np.testing.assert_allclose(hex8_stiffness(2.5, 0.3)[0], 2.5 * hex8_stiffness(1.0, 0.3)[0],
                               rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("cells", [1, 2, 3, 4])
def test_finite_cell_basis_sums_to_the_element(cells):
    """Parvizian et al. (2007): a fully solid cell is the standard element.
    Theory manual (5.1): 2x2x2 Gauss per sub-cell is exact for this integrand."""
    K, _, _ = subcell_stiffness(1.7, 0.3, cells)
    np.testing.assert_allclose(K.sum(0), hex8_stiffness(1.7, 0.3)[0], rtol=1e-12, atol=1e-13)


def test_density_interpolation_is_modified_simp():
    """Sigmund (2007): E(rho) = Emin + rho^p (E0 - Emin), here relative to E0."""
    m = LinearElastic(VoxelGrid.covering((0, 0, 0), (1, 1, 1), 1.0), 1.0, 0.3, penal=3.0, emin=1e-6)
    rho = np.array([0.0, 0.25, 0.5, 1.0])
    s, ds = m.stiffness_scale(rho)
    np.testing.assert_allclose(s, 1e-6 + (1 - 1e-6) * rho ** 3, rtol=1e-14)
    np.testing.assert_allclose(ds, 3 * (1 - 1e-6) * rho ** 2, rtol=1e-14)


# ---------------------------------------------------------------------------
# Filter, projection and optimality criteria: top88 (Andreassen et al. 2011)
# and Wang, Lazarov & Sigmund (2011)
# ---------------------------------------------------------------------------

def top88_filter(nelx, nely, rmin):
    """top88's filter (Andreassen et al. 2011), restated: weights
    max(0, rmin - distance) to the elements within ceil(rmin) - 1 in each
    direction, in element units, rows divided by their sums.  Element
    (i, j) here is column i, row j."""
    n = nelx * nely
    H = np.zeros((n, n))
    reach = int(np.ceil(rmin)) - 1
    for i1 in range(nelx):
        for j1 in range(nely):
            for i2 in range(max(i1 - reach, 0), min(i1 + reach, nelx - 1) + 1):
                for j2 in range(max(j1 - reach, 0), min(j1 + reach, nely - 1) + 1):
                    H[i1 + nelx * j1, i2 + nelx * j2] = max(0.0, rmin - np.hypot(i1 - i2, j1 - j2))
    return H / H.sum(1, keepdims=True)


@pytest.mark.parametrize("rmin", [1.5, 2.0, 2.5, 3.2])
@pytest.mark.parametrize("h", [1.0, 0.5])
def test_density_filter_is_top88s(rmin, h):
    """A one-layer grid is top88's 2D grid; jig's radius is in mm, top88's in elements."""
    nelx, nely = 9, 5
    grid = VoxelGrid((0.0, 0.0, 0.0), h, (nelx, nely, 1))
    np.testing.assert_allclose(density_filter(grid, rmin * h).toarray(),
                               top88_filter(nelx, nely, rmin), atol=1e-14)


def top88_oc(x, dc, dv, H, volfrac, move=0.2):
    """top88's optimality-criteria update with the density filter (ft = 2),
    restated: bisect on lambda until the filtered design's volume meets
    the limit.  ``dc``, ``dv`` are already filtered, as in top88.  The
    bisection runs to 1e-13 here rather than top88's 1e-3 so that the
    two codes can be compared closely."""
    l1, l2 = 0.0, 1e9
    while (l2 - l1) / (l1 + l2) > 1e-13:
        lmid = 0.5 * (l1 + l2)
        xnew = np.maximum(0.0, np.maximum(x - move, np.minimum(1.0, np.minimum(
            x + move, x * np.sqrt(-dc / dv / lmid)))))
        if (H @ xnew).sum() > volfrac * len(x):
            l1 = lmid
        else:
            l2 = lmid
    return xnew


def test_oc_step_is_top88s_update():
    """With no projection, the volume limit is linear in the design, and
    jig's OC step is top88's: the same move limit, the same damping 1/2,
    the same multiplier.  jig differs only where top88 would stall: it
    lets a variable at 0 grow again (``max(z, 1e-3)``), and it leaves a
    variable whose sensitivity has the wrong sign to the move limit."""
    rng = np.random.default_rng(0)
    nelx, nely = 12, 6
    H = density_filter(VoxelGrid((0.0, 0.0, 0.0), 1.0, (nelx, nely, 1)), 1.5).toarray()
    n, volfrac = nelx * nely, 0.4
    x = rng.uniform(0.05, 0.95, n)
    dc = -rng.uniform(0.1, 5.0, n)                          # compliance falls with material
    dc_f, dv_f = H.T @ dc, H.T @ np.ones(n)                 # top88's filtered sensitivities

    oc = OCOptimizer()
    oc.setup(Problem(n=n, lo=0.0, hi=1.0, objective="compliance", objective_kind="Compliance",
                     maximize=False, constraints=(ConstraintInfo("volume", "Volume", "<=", 0),)))
    g = np.array([(H @ x).sum() / (volfrac * n) - 1.0])     # jig's form: value / limit - 1
    dg = (dv_f / (volfrac * n))[None]
    ours = oc.step(x, 1.0, dc_f, g, dg)
    np.testing.assert_allclose(ours, top88_oc(x, dc_f, dv_f, H, volfrac), atol=1e-8)
    assert (H @ ours).sum() <= volfrac * n * (1 + 1e-9)


def test_projection_is_wang_lazarov_sigmund():
    """Wang et al. (2011), eq. (9.3): 0 and 1 are kept, beta -> 0 gives the
    identity and beta -> inf the step at eta, and at eta = 1/2 the
    threshold is a fixed point.  The derivative matches finite
    differences."""
    x = np.linspace(0.0, 1.0, 41)
    for eta in (0.3, 0.5, 0.7):
        for beta in (1.0, 8.0, 64.0):
            p, dp = project(x, beta, eta)
            assert project(np.array([0.0, 1.0]), beta, eta)[0] == pytest.approx([0.0, 1.0], abs=1e-14)
            if eta == 0.5:
                assert project(np.array([0.5]), beta, eta)[0] == pytest.approx([0.5], abs=1e-14)
            e = 1e-6
            np.testing.assert_allclose(dp, (project(x + e, beta, eta)[0] - project(x - e, beta, eta)[0])
                                       / (2 * e), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(project(x, 1e-4, eta)[0], x, atol=1e-6)
        far = np.abs(x - eta) > 0.05
        np.testing.assert_allclose(project(x, 1e3, eta)[0][far], (x > eta)[far], atol=1e-12)


# ---------------------------------------------------------------------------
# MMA and GCMMA: Svanberg (1987, 2007)
# ---------------------------------------------------------------------------

# mmasub's constants (Svanberg's MATLAB, as ported by Deetman's mmapy):
# asyinit 0.5, asyincr 1.2, asydecr 0.7, asymin 0.01, asymax 10,
# raa0 1e-5, albefa 0.1, move 0.5.
SVANBERG = dict(asyinit=0.5, asyincr=1.2, asydecr=0.7, albefa=0.1, raa0=1e-5, move=0.5)


class Mmasub:
    """The asymptotes, bounds and approximation of Svanberg's mmasub, restated."""

    def __init__(self, xmin, xmax):
        self.xmin, self.xmax = xmin, xmax
        self.hist = []

    def bounds(self, x):
        span = self.xmax - self.xmin
        if len(self.hist) < 2:                         # iterations 1 and 2
            self.low, self.upp = x - 0.5 * span, x + 0.5 * span
        else:
            x1, x2 = self.hist[-1], self.hist[-2]
            zzz = (x - x1) * (x1 - x2)
            factor = np.where(zzz > 0, 1.2, np.where(zzz < 0, 0.7, 1.0))
            low = x - factor * (x1 - self.low)
            upp = x + factor * (self.upp - x1)
            self.low = np.minimum(np.maximum(low, x - 10 * span), x - 0.01 * span)
            self.upp = np.maximum(np.minimum(upp, x + 10 * span), x + 0.01 * span)
        self.hist.append(x.copy())
        alfa = np.maximum(np.maximum(self.low + 0.1 * (x - self.low), x - 0.5 * span), self.xmin)
        beta = np.minimum(np.minimum(self.upp - 0.1 * (self.upp - x), x + 0.5 * span), self.xmax)
        return self.low, self.upp, alfa, beta

    def approximation(self, x, df0, f, df):
        """p0, q0, P, Q, b of the convex separable subproblem."""
        inv_span = 1.0 / np.maximum(self.xmax - self.xmin, 1e-5)
        ux2, xl2 = (self.upp - x) ** 2, (x - self.low) ** 2

        def pq(d):
            p, q = np.maximum(d, 0), np.maximum(-d, 0)
            r = 0.001 * (p + q) + 1e-5 * inv_span
            return (p + r) * ux2, (q + r) * xl2
        p0, q0 = pq(df0)
        P, Q = pq(df)
        b = P @ (1 / (self.upp - x)) + Q @ (1 / (x - self.low)) - f
        return p0, q0, P, Q, b


def solve_subproblem(low, upp, alfa, beta, p0, q0, P, Q, b):
    """The MMA subproblem with one constraint, solved through its dual
    (Svanberg 1987), independently of jig's interior-point solver:
    minimize sum(p0/(U-x) + q0/(x-L)) subject to P/(U-x) + Q/(x-L) <= b and
    alfa <= x <= beta.  For a multiplier lam, each x_j is the closed-form
    minimum of p/(U-x) + q/(x-L) with p = p0 + lam P, q = q0 + lam Q, clipped
    to its bounds; the constraint then falls as lam grows, so the optimum is
    one root.  This is Svanberg's subproblem with a0 = 1, a = 0, c = 1000,
    d = 1 when lam <= c, since then the artificial variables y and z are 0 at
    its optimum.  (SciPy's SLSQP served here before.  On a few percent of
    solves, as rounding had it, it stopped with "Positive directional
    derivative for linesearch", which failed CI at random.)"""
    (P,), (Q,), (b,) = P, Q, b

    def design(lam):
        p, q = np.sqrt(p0 + lam * P), np.sqrt(q0 + lam * Q)
        return np.clip((p * low + q * upp) / (p + q), alfa, beta)

    def excess(lam):
        x = design(lam)
        return P @ (1 / (upp - x)) + Q @ (1 / (x - low)) - b

    if excess(0.0) <= 0:
        return design(0.0)
    assert excess(1000.0) < 0                      # feasible, and lam <= c
    return design(brentq(excess, 0.0, 1000.0, xtol=1e-13, rtol=1e-14))


def beam(x):
    """Svanberg (1987), §6: a cantilever of five hollow square segments.
    Minimize the weight 0.0624 sum(x) subject to
    61/x1^3 + 37/x2^3 + 19/x3^3 + 7/x4^3 + 1/x5^3 <= 1, 1 <= x <= 10."""
    C = np.array([61.0, 37.0, 19.0, 7.0, 1.0])
    return (0.0624 * x.sum(), np.array([C @ x ** -3.0 - 1.0]),
            np.full(5, 0.0624), (-3.0 * C * x ** -4.0)[None])


def test_mma_asymptotes_and_bounds_are_mmasubs():
    """Over iterates that move steadily, oscillate and stall, variable by
    variable, with unequal bounds."""
    xmin, xmax = np.array([0.0, 0.0, -1.0, 1.0]), np.array([1.0, 2.0, 1.0, 5.0])
    ours, ref = MMA(4, 1, xmin, xmax, **SVANBERG), Mmasub(xmin, xmax)
    path = [[0.5, 1.0, 0.0, 3.0], [0.6, 0.8, 0.0, 3.5], [0.7, 1.1, 0.2, 3.5],
            [0.8, 0.9, -0.4, 3.0], [0.81, 1.3, 0.6, 2.0], [0.82, 1.0, 0.6, 4.9], [0.83, 0.2, 0.7, 4.95]]
    for x in map(np.array, path):
        _, low, upp, alfa, beta = ours._bounds(x)
        for a, b in zip((low, upp, alfa, beta), ref.bounds(x)):
            np.testing.assert_allclose(a, b, rtol=1e-14, atol=1e-14)


def test_mma_step_solves_mmasubs_subproblem():
    """Each step's design is the optimum of mmasub's approximation: on
    Svanberg's beam, the first five steps against the same
    subproblem's dual."""
    lo, hi = np.full(5, 1.0), np.full(5, 10.0)
    ours, ref = MMA(5, 1, lo, hi, **SVANBERG), Mmasub(lo, hi)
    x = np.full(5, 5.0)
    for _ in range(5):
        f0, f, df0, df = beam(x)
        low, upp, alfa, beta = ref.bounds(x)
        expected = solve_subproblem(low, upp, alfa, beta, *ref.approximation(x, df0, f, df))
        x = ours.step(x, f0, df0, f, df)
        np.testing.assert_allclose(x, expected, atol=1e-7)


@pytest.mark.parametrize("method", ["mma", "gcmma"])
def test_mma_reaches_svanbergs_beam_optimum(method):
    """Svanberg (1987) reports x = (6.016, 5.309, 4.494, 3.502, 2.153) and
    weight 1.340."""
    lo, hi = 1.0, 10.0
    opt = MMA(5, 1, lo, hi, **SVANBERG) if method == "mma" else GCMMA(5, 1, lo, hi, **SVANBERG)
    x = np.full(5, 5.0)
    for _ in range(40):
        f0, f, df0, df = beam(x)
        x = (opt.step(x, f0, df0, f, df) if method == "mma"
             else opt.step(x, f0, df0, f, df, lambda y: beam(y)[:2]))
    np.testing.assert_allclose(x, [6.016, 5.309, 4.494, 3.502, 2.153], atol=6e-4)
    assert beam(x)[0] == pytest.approx(1.340, abs=5e-4)
    assert beam(x)[1][0] <= 1e-6


# ---------------------------------------------------------------------------
# Remote load: the RBE3 interpolation element (MSC Nastran)
# ---------------------------------------------------------------------------

def rbe3_forces(pts, point, force, moment):
    """Nastran's RBE3 with equal weights on the translations of the
    independent nodes: the reference point moves as the weighted
    least-squares rigid fit of the nodes, u_ref = (G^T W G)^-1 G^T W u,
    with G_i = [I, -[r_i]x] and r_i = x_i - x_ref, so by virtual work the
    nodes carry f = W G (G^T W G)^-1 [F; M]."""
    r = pts - np.asarray(point, float)
    G = np.zeros((3 * len(pts), 6))
    for i, (rx, ry, rz) in enumerate(r):
        G[3 * i:3 * i + 3, :3] = np.eye(3)
        G[3 * i:3 * i + 3, 3:] = -np.array([[0, -rz, ry], [rz, 0, -rx], [-ry, rx, 0]])
    W = np.eye(3 * len(pts)) / len(pts)
    return (W @ G @ np.linalg.solve(G.T @ W @ G, np.concatenate([force, moment]))).reshape(-1, 3)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_remote_load_is_nastrans_rbe3(seed):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-5, 5, (int(rng.integers(4, 30)), 3))
    point, F, M = rng.uniform(-20, 20, 3), rng.normal(0, 100, 3), rng.normal(0, 1000, 3)
    np.testing.assert_allclose(remote_nodal_forces(pts, point, F, M), rbe3_forces(pts, point, F, M),
                               rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# Cubic B-splines: SciPy's reference implementation (Unser 1999)
# ---------------------------------------------------------------------------

def test_spline_field_is_scipys_cubic_b_spline():
    """``spline.evaluate`` is the tensor cubic B-spline that
    ``scipy.ndimage.map_coordinates(order=3, prefilter=False)`` evaluates,
    and ``fit`` is the interpolating prefilter: the spline passes through
    the samples."""
    rng = np.random.default_rng(3)
    c = rng.normal(size=(8, 9, 10))
    origin, h = np.array([1.0, -2.0, 0.5]), 0.7
    t = rng.uniform(1.0, np.array(c.shape) - 3.0, (200, 3))      # away from the clamped border
    p = tuple((origin + h * t).T)
    np.testing.assert_allclose(evaluate(c, origin, h, p),
                               ndimage.map_coordinates(c, t.T, order=3, prefilter=False), atol=1e-12)
    e = 1e-5
    for a in range(3):
        dt = np.zeros(3)
        dt[a] = e
        fd = (ndimage.map_coordinates(c, (t + dt).T, order=3, prefilter=False)
              - ndimage.map_coordinates(c, (t - dt).T, order=3, prefilter=False)) / (2 * e * h)
        np.testing.assert_allclose(evaluate(c, origin, h, p, deriv=a), fd, rtol=1e-6, atol=1e-6)
    v = rng.normal(size=(12, 12, 12))
    nodes = np.argwhere(np.ones(v.shape, bool))
    nodes = nodes[np.all((nodes >= 1) & (nodes <= 10), axis=1)]
    at = evaluate(fit(v), np.zeros(3), 1.0, tuple(nodes.T.astype(float)))
    np.testing.assert_allclose(at, v[tuple(nodes.T)], atol=1e-10)


# ---------------------------------------------------------------------------
# Surface extraction: dual contouring (Ju et al. 2002)
# ---------------------------------------------------------------------------

_CELL_EDGES = [((0, 0, 0), a, (o1, o2)) for a in range(3) for o1 in (0, 1) for o2 in (0, 1)]


def qef_vertices(f, origin, shape):
    """Dual contouring's vertices restated (theory manual (11.4)-(11.7)):
    per crossed cell, the minimizer of sum_i (n_i . (x - p_i))^2 about the
    mass point c, x = c + A^+ (b - A c), clamped to the cell.  Ju et al.
    (2002, §2.3) truncate the singular values below 0.1 of the matrix whose
    rows are the n_i, so A = sum n_i n_i^T drops eigenvalues below 0.01.
    The crossings p_i are the exact roots of the SDF on each edge (Brent's
    method here); n_i is the SDF's unit normal there."""
    from scipy.optimize import brentq

    from jig.backends.contour import sdf_gradient
    out = []
    for cell in np.ndindex(*(np.array(f.shape) - 1)):
        pts = []
        for _, a, (o1, o2) in _CELL_EDGES:
            b, c = (a + 1) % 3, (a + 2) % 3
            n0 = np.array(cell)
            n0[b] += o1
            n0[c] += o2
            n1 = n0.copy()
            n1[a] += 1
            f0, f1 = f[tuple(n0)], f[tuple(n1)]
            if (f0 < 0) != (f1 < 0):
                x0, x1 = n0 + origin, n1 + origin
                t = brentq(lambda s: shape.evaluate((x0 + s * (x1 - x0))[None], {})[0],
                           0.0, 1.0, xtol=1e-14)
                pts.append(n0 + t * (n1 - n0))
        if not pts:
            continue
        p = np.array(pts)
        nrm = sdf_gradient(shape, {}, p + origin, 1e-3)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        A = nrm.T @ nrm
        rhs = (nrm * np.einsum("ij,ij->i", nrm, p)[:, None]).sum(0)
        w, V = np.linalg.eigh(A)
        winv = np.where(w >= 0.01, 1 / np.where(w >= 0.01, w, 1), 0)
        mean = p.mean(0)
        x = mean + V @ (winv * (V.T @ (rhs - A @ mean)))
        out.append(np.clip(x, cell, np.array(cell) + 1) + origin)
    return np.array(out)


@pytest.mark.parametrize("which", ["box", "sphere"])
def test_dual_contouring_vertices_minimize_the_qef(which):
    """On the box only whole directions are dropped; on the sphere the
    normals of a cell spread by about h / R, which is where an absolute and
    a relative truncation differ.  Both shapes stay clear of the border
    samples, whose edges keep the linear crossing."""
    lo, hi = np.array([1.3, 1.4, 1.35]), np.array([6.3, 5.45, 4.7])
    shape = box_between(lo, hi) if which == "box" else Sphere((3.8, 3.43, 3.02), 1.8)
    field, origin = sample_sdf(shape, {}, lo - 1.17, hi + 1.0, 1.0)  # no node on a face
    verts, _ = dual_contour(field, 1.0, shape, {}, origin)
    np.testing.assert_allclose(verts, qef_vertices(field, origin, shape), atol=1e-7)


def test_dual_contouring_puts_every_vertex_on_a_box_and_one_on_each_corner():
    """Ju et al. (2002): with exact Hermite data, flat-face vertices stay on
    their face, edge vertices move onto the edge and corner vertices onto
    the corner.  (Linear crossings left vertices up to 0.15 h off this box.)"""
    lo, hi = np.array([1.3, 1.4, 1.35]), np.array([6.3, 5.45, 4.7])
    box = box_between(lo, hi)
    field, origin = sample_sdf(box, {}, lo - 1.17, hi + 1.0, 1.0)    # no node on a face
    verts, _ = dual_contour(field, 1.0, box, {}, origin)
    np.testing.assert_allclose(box.evaluate(verts, {}), 0.0, atol=1e-9)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    nearest = np.linalg.norm(corners[:, None] - verts[None], axis=2).min(1)
    # the box's zero set is rounded by 1e-6 mm at its corners: ops.length
    # takes sqrt(s + 1e-12), so each corner vertex lands 1e-6 in along every axis
    np.testing.assert_allclose(nearest, np.sqrt(3) * 1e-6, atol=1e-8)


def test_edge_roots_converge_where_false_position_stalls():
    """The Illinois method (Dowell & Jarratt 1971) on g(t) = sqrt(t^2 + d^2) - r
    with the root near the minimum, the near-tangent edge that regula falsi
    alone takes hundreds of steps on; and on a linear g, one step."""
    from jig.backends.contour import edge_roots
    d, r = np.array([0.05, 0.3, 0.0]), np.array([0.0501, 0.9, 0.5])
    root = np.sqrt(r**2 - d**2)
    g = lambda k, t: np.sqrt(t**2 + d[k] ** 2) - r[k]        # noqa: E731
    t = edge_roots(g, g(np.arange(3), np.zeros(3)), g(np.arange(3), np.ones(3)), 1e-12)
    np.testing.assert_allclose(t, root, atol=1e-9)
    calls = []
    lin = lambda k, t: (calls.append(1), t - 0.3)[1]           # noqa: E731
    np.testing.assert_allclose(edge_roots(lin, np.array([-0.3]), np.array([0.7]), 1e-12), 0.3)
    assert len(calls) == 1
