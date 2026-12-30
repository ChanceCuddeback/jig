"""The rolling-ball blend (theory (4.2)): the fillet a ball of radius r leaves."""
import json

import numpy as np
import pytest

import jig
from jig import ad, geometry as G
from jig.backends import jax_backend
from jig.expr import EvalContext, Param

needs_jax = pytest.mark.skipif(jax_backend.jax is None, reason="needs the jax extra")
RNG = np.random.default_rng(5)


class HalfSpace(G.Shape):
    """x . n <= 0: the exact setting of (4.2)."""

    def __init__(self, n):
        self.n = np.asarray(n, float) / np.linalg.norm(n)

    def sdf(self, ctx, p):
        return sum(x * float(c) for x, c in zip(p, self.n))


def wedge(degrees):
    """Two half-spaces whose outward normals are ``degrees`` apart."""
    t = np.radians(degrees / 2)
    return HalfSpace((np.cos(t), np.sin(t), 0)), HalfSpace((np.cos(t), -np.sin(t), 0)), t


@pytest.mark.parametrize("degrees", [30, 60, 90, 120, 150])
def test_two_planes_join_in_a_circular_arc(degrees):
    """Between its contact points the zero set is the circle of radius r
    about the ball's centre, and phi is the distance to it."""
    r = 2.0
    a, b, t = wedge(degrees)
    s = G.union(a, b, blend=r)
    centre = np.array([r / np.cos(t), 0, 0])
    th = np.linspace(-0.98 * t, 0.98 * t, 41)
    ray = -np.stack([np.cos(th), np.sin(th), 0 * th], -1)
    for d in (-0.5, 0.0, 0.5):
        np.testing.assert_allclose(s.evaluate(centre + (r + d) * ray), -d, atol=1e-6)
    away = centre + 30.0 * np.array([[0, 1.0, 0], [0, -1.0, 0]])      # past the contacts: untouched
    np.testing.assert_allclose(s.evaluate(away), np.minimum(a.evaluate(away), b.evaluate(away)), atol=1e-9)


def test_three_planes_meet_in_a_sphere():
    """In a corner of three faces the ball touches all three, whichever order
    they are listed in."""
    r = 2.0
    faces = [HalfSpace(n) for n in np.eye(3)]
    centre, ray = np.full(3, r), -np.abs(RNG.normal(size=(200, 3)))
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    for order in ((0, 1, 2), (2, 0, 1), (1, 0, 2)):
        s = G.union(*[faces[i] for i in order], blend=r)
        np.testing.assert_allclose(s.evaluate(centre + r * ray), 0.0, atol=1e-6)


def test_a_boss_on_a_plate_gets_a_torus():
    """A cylinder of radius R standing on a plate: the fillet is the torus of
    tube radius r about the circle of radius R + r at height r."""
    R, r = 5.0, 2.0
    s = G.union(G.box_between((-20, -20, -5), (20, 20, 0)), G.Cylinder((0, 0, 5), R, 20, "z"), blend=r)
    az, el = RNG.uniform(0, 2 * np.pi, 300), RNG.uniform(0.02, np.pi / 2 - 0.02, 300)
    rho, z = R + r - r * np.cos(el), r - r * np.sin(el)
    p = np.stack([rho * np.cos(az), rho * np.sin(az), z], -1)
    np.testing.assert_allclose(s.evaluate(p), 0.0, atol=1e-5)


def test_intersection_and_difference_round_convex_edges():
    """Rounding is filleting the complement (Rossignac & Requicha 1986)."""
    r = 2.0
    a, b, t = wedge(90)
    centre = np.array([-r / np.cos(t), 0, 0])
    th = np.linspace(-0.9 * t, 0.9 * t, 21)
    p = centre + r * np.stack([np.cos(th), np.sin(th), 0 * th], -1)
    np.testing.assert_allclose(G.Intersection(a, b, blend=r).evaluate(p), 0.0, atol=1e-6)
    other = HalfSpace(-b.n)                                  # its complement is b
    np.testing.assert_allclose(G.Difference(a, other, blend=r).evaluate(p), 0.0, atol=1e-6)


def test_coincident_and_separate_faces_are_left_alone():
    a, b = G.box_between((0, 0, 0), (6, 10, 4)), G.box_between((3, 0, 0), (12, 10, 4))
    p = RNG.uniform((1, 1, 1), (11, 9, 6), (500, 3))         # over the flush top faces
    np.testing.assert_allclose(G.union(a, b, blend=1.0).evaluate(p),
                               np.minimum(a.evaluate(p), b.evaluate(p)), atol=1e-5)


def _part():
    r, t, k = Param("r", 3.1, (1, 5)), Param("t", 4.3, (2, 8)), Param("k", 1.7, (0.5, 3))
    s = G.union(G.box_between((0, 0, 0), (t, 10, 10)), G.box_between((0, 0, 8.2), (20, 10, 10)),
                G.Capsule((0, 5, 2), (20, 5, 10), r), blend=k)
    s = s - G.Cylinder((2, 5, 5), 1.0, 30, "x")
    pts = RNG.uniform(-1, 12, (3000, 3))
    return s, pts, {"r": 3.1, "t": 4.3, "k": 1.7}


def test_a_face_too_narrow_for_the_ball_is_still_filled():
    """The parametric bracket's plate shows 5 mm beside its arm, and an 8 mm
    ball resting on the arm's side touches the plate at its edge.  A search
    from the nearest solid alone missed this fill."""
    s = G.union(G.box_between((0, 0, 0), (8, 40, 80)), G.box_between((0, 5, -20), (60, 35, 100)), blend=8.0)
    p = np.array([[8.3, 35.1, 40.0], [8.3, 4.9, 40.0], [10.0, 36.0, 40.0]])
    centre = np.array([8 + np.sqrt(8.0**2 - 3.0**2), 43.0])  # 8 from the arm's side and from the edge
    q = np.stack([p[:, 0], np.where(p[:, 1] > 20, p[:, 1], 40 - p[:, 1])], -1)
    np.testing.assert_allclose(s.evaluate(p), 8.0 - np.linalg.norm(q - centre, axis=1), atol=1e-5)


def test_parameter_gradients_match_finite_differences():
    s, pts, base = _part()
    d = s.sdf(EvalContext(base, list(base)), tuple(ad.Dual(pts[:, i]) for i in range(3)))
    near = np.abs(d.v) < 1.0                                 # where the analysis reads it
    for i, n in enumerate(base):
        e = 1e-4                                             # above the primitives' 1e-6 rounding
        fd = (s.evaluate(pts, base | {n: base[n] + e}) - s.evaluate(pts, base | {n: base[n] - e})) / (2 * e)
        bad = np.abs(d.g[i] - fd)[near] > 1e-2
        assert bad.mean() < 0.005, (n, bad.sum())            # points on a kink of the children
        assert np.abs(fd[near]).max() > 0.1


@needs_jax
def test_jax_matches_numpy():
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    s, pts, base = _part()
    names = list(base)
    d = s.sdf(EvalContext(base, names), tuple(ad.Dual(pts[:, i]) for i in range(3)))
    ops = jax_backend.JaxOps()

    def f(theta):
        return s.sdf(EvalContext(dict(zip(names, theta)), names, ops),
                     tuple(jnp.asarray(pts[:, i]) for i in range(3)))
    theta = jnp.array([base[n] for n in names])
    np.testing.assert_allclose(f(theta), d.v, atol=1e-9)
    g = np.asarray(jax.jacfwd(f)(theta)).T
    assert np.isfinite(g).all() and np.isfinite(np.asarray(jax.jacrev(f)(theta))).all()
    near = np.abs(d.v) < 1.0
    assert (np.abs(g - d.g)[:, near] > 1e-6).mean() < 0.005


@needs_jax
def test_backends_agree_on_flush_faces_and_midway_points():
    """On points lined up with the faces, midway between two, or on a face two
    solids share, rounding must not choose the answer."""
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    s = G.union(G.box_between((0, 0, 0), (8, 40, 80)), G.box_between((0, 5, 68), (60, 35, 80)),
                G.Capsule((4, 20, 25), (50, 20, 74), 7.0), blend=8.0)
    ax = [np.arange(lo, hi, 4.0 / 3.0) for lo, hi in ((0, 30), (0, 40), (50, 84))]
    pts = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    ctx = EvalContext({}, [], jax_backend.JaxOps())
    got = jax.jit(lambda q: s.sdf(ctx, (q[:, 0], q[:, 1], q[:, 2])))(jnp.asarray(pts))
    want = s.evaluate(pts)
    np.testing.assert_allclose(got, want, atol=1e-9)
    np.testing.assert_allclose(s.evaluate(pts * (1 + 2e-16)), want, atol=1e-9)


def test_a_blend_inside_a_blend():
    """The inner fillet hands the outer search its exact normals."""
    inner = G.union(G.box_between((-20, -20, -5), (20, 20, 0)), G.Cylinder((0, 0, 5), 5.0, 20, "z"), blend=2.0)
    outer = G.union(inner, G.box_between((10, -20, -5), (20, 20, 15)), blend=1.5)
    y = np.linspace(-15, 15, 11)                             # the outer fillet, at 45 degrees on its arc
    d = 1.5 - 1.5 / np.sqrt(2)
    np.testing.assert_allclose(outer.evaluate(np.stack([10 - d + 0 * y, y, d + 0 * y], -1)), 0.0, atol=1e-5)
    p = np.array([[5 + 2 - np.sqrt(2), 0, 2 - np.sqrt(2)]])  # the inner one
    np.testing.assert_allclose(outer.evaluate(p), 0.0, atol=1e-5)


@needs_jax
@pytest.mark.parametrize("shape", [
    lambda r: G.Revolve(((0, 0), (0, r), (12, r), (12, 0)), axis="z", center=(1, 0, 0)),
    lambda r: G.Sweep(((-12, 0, 8), (0, 0, 2), (12, 1, 8)), (r, 3.0, r)),
    lambda r: G.RectSweep(((-8, 0, 0), (0, 0, 8), (8, 0, 9)), width=6.0, height=r, normal=(0, 1, 0)),
    lambda r: G.PolarArray(G.Capsule((7, 0, 0), (7, 0, 9), r), 4),
], ids=["revolve", "sweep", "rect-sweep", "polar-array"])
def test_turned_swept_and_arrayed_shapes_are_filleted(shape):
    """Standing on a plate: a fillet is there, both backends agree on it, and
    its derivative is right."""
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    r = Param("r", 3.3, bounds=(1, 5))
    parts = G.box_between((-20, -20, -5), (20, 20, 0)), shape(r)
    s, sharp = G.union(*parts, blend=2.0), G.union(*parts)
    pts = RNG.uniform((-14, -14, -2), (14, 14, 10), (4000, 3))
    phi = s.evaluate(pts, {"r": 3.3})
    assert ((phi < -0.05) & (sharp.evaluate(pts, {"r": 3.3}) > 0.05)).sum() > 10
    d = s.sdf(EvalContext({"r": 3.3}, ["r"]), tuple(ad.Dual(pts[:, i]) for i in range(3)))
    near = np.abs(phi) < 1.5

    def f(v):
        return s.sdf(EvalContext({"r": v}, ["r"], jax_backend.JaxOps()), tuple(jnp.asarray(pts.T)))
    got, slope = jax.jvp(jax.jit(f), (3.3,), (1.0,))
    np.testing.assert_allclose(np.asarray(got)[near], phi[near], atol=1e-5)
    assert (np.abs(slope - d.g[0])[near] > 1e-5).mean() < 0.005
    h = 1e-5
    fd = (s.evaluate(pts, {"r": 3.3 + h}) - s.evaluate(pts, {"r": 3.3 - h})) / (2 * h)
    assert (np.abs(fd - d.g[0])[near] > 1e-3).mean() < 0.01


def test_old_files_keep_the_polynomial_blend():
    """JSON written before ``method`` existed was made with the polynomial."""
    s = G.union(G.Sphere((0, 0, 0), 3), G.Sphere((4, 0, 0), 3), blend=2.0)
    d = s.to_dict()
    assert jig.from_dict(json.loads(s.to_json())).method == "rolling-ball"
    del d["method"]
    old = jig.from_dict(d)
    p = np.array([[2.0, 0.0, 2.4]])
    assert old.method == "polynomial"
    a, b = (c.evaluate(p) for c in s.children)
    assert old.evaluate(p) == pytest.approx(ad.smin(a, b, 2.0).v)
    with pytest.raises(jig.ModelError, match="blend method"):
        G.Union([G.Sphere((0, 0, 0), 1)], blend=1.0, method="cubic")


def test_the_analysis_reads_a_filleted_joint_at_its_volume():
    """The fill takes |grad phi| = 1, which the polynomial blend broke: an L
    of two boxes read up to 4.9% light (theory §13.2 item 13)."""
    for r in (4.0, 8.0):
        s = G.union(G.box_between((3, 3, 3), (9, 7, 40)), G.box_between((3, 3, 34), (40, 7, 40)), blend=r)
        clamp = jig.Region("clamp", G.box_between((2, 2, 2), (10, 8, 4)))
        tip = jig.Region("tip", G.box_between((39, 2, 33), (41, 8, 41)))
        study = jig.Study(name="L", geometry=s, material=jig.materials.ALSI10MG_AM,
                          domain=jig.Domain(lo=(0, 0, 0), hi=(43, 10, 43), voxel=1.0),
                          supports=[jig.Fixed(clamp)], loads=[jig.Force(tip, (0, 0, -10.0))],
                          objective=jig.Minimize(jig.Volume()), constraints=[])
        exact = (37 * 37 - 31 * 31 + (1 - np.pi / 4) * r * r) * 4
        assert study.evaluate(gradients=False).responses["volume"] == pytest.approx(exact, rel=0.004)
