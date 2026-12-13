"""Turned, swept, arrayed and periodic shapes."""

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.backends import JaxBackend
from jig.expr import EvalContext

needs_jax = pytest.mark.skipif(not JaxBackend.is_available(), reason="JAX not installed")
PTS = np.random.default_rng(0).uniform(-12, 12, (4000, 3))


def test_revolve_is_the_cylinder_it_draws():
    solid = G.Revolve([(-4, 0), (-4, 5), (4, 5), (4, 0)], axis="x", center=(1, 2, 3))
    np.testing.assert_allclose(solid.evaluate(PTS), G.Cylinder((1, 2, 3), 5, 8, axis="x").evaluate(PTS), atol=1e-6)


def test_revolve_with_a_bore_and_a_taper():
    """A thin-walled cone: the sign against the radii, the distance against a
    brute-force one to points on the surface."""
    lines = [(-5, 3), (5, 6), (5, 8), (-5, 5)]
    tube = G.Revolve(lines, axis="z")
    d = tube.evaluate(PTS)
    r, z = np.hypot(PTS[:, 0], PTS[:, 1]), PTS[:, 2]
    inside = (np.abs(z) < 5) & (r > 4.5 + 0.3 * z) & (r < 6.5 + 0.3 * z)
    assert np.array_equal(d < 0, inside)
    edge = np.concatenate([np.linspace(a, b, 2001) for a, b in zip(lines, lines[1:] + lines[:1])])
    brute = np.sqrt(((z - edge[:, :1]) ** 2 + (r - edge[:, 1:]) ** 2).min(0))
    np.testing.assert_allclose(np.abs(d), brute, atol=5e-3)


def test_sweep_is_a_union_of_capsules():
    path = ((-8, 0, 1), (0, 4, 0), (7, -3, 2))
    both = G.Union([G.Capsule(path[0], path[1], 2.0), G.Capsule(path[1], path[2], 2.0)])
    np.testing.assert_allclose(G.Sweep(path, 2.0).evaluate(PTS), both.evaluate(PTS), atol=1e-9)
    taper = G.Sweep(path, (1.0, 2.0, 3.0))
    np.testing.assert_allclose(taper.evaluate(np.array(path)), [-1, -2, -3], atol=1e-5)


def test_rect_sweep_is_a_box_along_a_straight_path():
    bar = G.RectSweep(((-20, 1, 2), (20, 1, 2)), width=3.0, height=5.0, normal=(0, 1, 0))
    np.testing.assert_allclose(bar.evaluate(PTS), G.Box((0, 1, 2), (80, 3, 5)).evaluate(PTS), atol=1e-5)


def test_polar_array_is_a_union_of_turned_copies():
    ring = G.PolarArray(G.Sphere((6, 0, 1), 1.5), 6)
    all_six = G.Union([G.Sphere((6 * np.cos(a), 6 * np.sin(a), 1), 1.5) for a in np.arange(6) * np.pi / 3])
    np.testing.assert_allclose(ring.evaluate(PTS), all_six.evaluate(PTS), atol=1e-6)
    turned = G.PolarArray(G.Sphere((0, 6, 1), 1.5), 4, angle=90.0)
    assert turned.evaluate(np.array([[6, 0, 1], [0, -6, 1], [4.2, 4.2, 1]]))[:2] == pytest.approx([-1.5, -1.5])


def test_gyroid_wall_has_its_thickness():
    """The minimal surface has 3.0915 a^2 of area per cell of edge a
    (Schoen 1970), so a thin wall of thickness t fills 3.0915 t / a."""
    a = 10.0
    x = (np.arange(60) + 0.5) / 60 * a
    cell = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
    for t, tol in ((0.5, 0.02), (1.0, 0.06)):
        assert (G.Gyroid(a, t).evaluate(cell) < 0).mean() == pytest.approx(3.0915 * t / a, rel=tol)
    wall, one, two = (G.Gyroid(a, 1.0, side=s).evaluate(cell) < 0 for s in (0, 1, -1))
    assert np.array_equal(wall | one | two, np.ones(len(cell), bool)) and not (one & two).any()
    assert one.mean() == pytest.approx(two.mean(), rel=0.02)


def designs():
    p = jig.Param("p", 5.0, bounds=(3.0, 7.0))
    return {"revolve": G.Revolve([(-5, p * 0.5), (p, 3), (6, p + 1), (-5, 7)], axis="y"),
            "sweep": G.Sweep(((-8, 0, p), (p, 4, 0), (7, -3, 2)), (1.0, p * 0.4, 2.0)),
            "rect": G.RectSweep(((-8, 1, p), (0, 1, 2), (8, 1, p * 0.5)), p * 0.5, (2.0, p * 0.6, 2.0), (0, 1, 0)),
            "array": G.PolarArray(G.Cylinder((p, 0, 0), p * 0.2, 99), 7, angle=10.0),
            "gyroid": G.Gyroid(p * 2, p * 0.2)}


@pytest.mark.parametrize("name", list(designs()))
def test_gradients_on_both_backends(name):
    shape, at = designs()[name], {"p": 5.137}
    from jig import ad
    got = ad.stack_grad(shape.sdf(EvalContext(at, ["p"]), tuple(ad.Dual(PTS[:, i]) for i in range(3))), 1)[0]
    e = 1e-6
    fd = (shape.evaluate(PTS, {"p": at["p"] + e}) - shape.evaluate(PTS, {"p": at["p"] - e})) / (2 * e)
    # all but the few points a kink (a medial surface) passes over
    assert (np.abs(got - fd) > 1e-4).mean() < 2e-3
    assert jig.from_dict(shape.to_dict()).to_dict() == shape.to_dict()
    if JaxBackend.is_available():
        import jax
        from jig.backends.jax_backend import JaxOps
        jax.config.update("jax_enable_x64", True)
        f = jax.jit(lambda v: shape.sdf(EvalContext({"p": v}, [], JaxOps()), tuple(PTS.T)))
        np.testing.assert_allclose(f(at["p"]), shape.evaluate(PTS, at), atol=1e-9)
        np.testing.assert_allclose(jax.jacfwd(f)(at["p"]), got, atol=1e-6)


def test_refusals():
    with pytest.raises(jig.ModelError, match="three corners"):
        G.Revolve([(0, 1), (2, 1)])
    with pytest.raises(jig.ModelError, match="one per point"):
        G.Sweep(((0, 0, 0), (1, 0, 0)), (1.0, 2.0, 3.0))
    with pytest.raises(jig.ModelError, match="side must be"):
        G.Gyroid(10.0, 1.0, side=2)
