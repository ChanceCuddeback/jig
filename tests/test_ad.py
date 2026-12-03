import numpy as np

from formwork import ad, geometry as G
from formwork.expr import EvalContext, Param


def test_dual_arithmetic_matches_finite_differences():
    x = ad.Dual(np.array([0.3, 1.2, 2.0]), np.array([[1.0, 1.0, 1.0]]))
    f = ad.sqrt(x * x + 1.0) / (x + 2.0) - ad.tanh(x) * 3.0
    h = 1e-6
    xp, xm = x.v + h, x.v - h
    ref = lambda v: np.sqrt(v * v + 1) / (v + 2) - np.tanh(v) * 3
    np.testing.assert_allclose(f.g[0], (ref(xp) - ref(xm)) / (2 * h), rtol=1e-6)


def test_scalar_gradient_broadcasts_over_field():
    r = ad.Dual(2.0, np.array([1.0, 0.0]))
    field = ad.Dual(np.linspace(0, 1, 5))
    out = field * r + r
    assert out.g.shape == (2, 5)
    np.testing.assert_allclose(out.g[0], field.v + 1.0)
    np.testing.assert_allclose(out.g[1], 0.0)


def test_sdf_gradients_through_smooth_booleans():
    r = Param("r", 3.0, (1, 5))
    t = Param("t", 4.0, (2, 8))
    k = Param("k", 1.5, (0.5, 3))
    s = G.union(G.box_between((0, 0, 0), (t, 10, 10)),
                G.Capsule((0, 5, 2), (20, 5, 10), r), blend=k) - G.Cylinder((2, 5, 5), 1.0, 30, "x")
    pts = np.random.default_rng(1).uniform(-2, 22, (400, 3))
    base = {"r": 3.0, "t": 4.0, "k": 1.5}
    ctx = EvalContext(base, ["r", "t", "k"])
    d = s.sdf(ctx, tuple(ad.Dual(pts[:, i]) for i in range(3)))
    for i, n in enumerate(["r", "t", "k"]):
        h = 1e-6
        vp, vm = dict(base), dict(base)
        vp[n] += h
        vm[n] -= h
        fd = (s.evaluate(pts, vp) - s.evaluate(pts, vm)) / (2 * h)
        np.testing.assert_allclose(d.g[i], fd, atol=1e-6)


def test_primitive_distances_are_exact_where_expected():
    pts = np.array([[5.0, 0, 0], [0, 0, 0]])
    np.testing.assert_allclose(G.Sphere((0, 0, 0), 2.0).evaluate(pts), [3.0, -2.0], atol=1e-5)
    np.testing.assert_allclose(G.Box((0, 0, 0), (2, 2, 2)).evaluate(pts), [4.0, -1.0], atol=1e-5)
    np.testing.assert_allclose(G.Capsule((0, 0, -5), (0, 0, 5), 1.0).evaluate(pts), [4.0, -1.0], atol=1e-5)
