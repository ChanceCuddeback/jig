"""The shape stage: B-spline level sets (spline.py, geometry.BSplineField),
Analysis.run_sdf and its gradients, and jig.refine (design note
docs/design/shape-stage.md, theory manual §11.2)."""

import dataclasses
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

import jig
from jig import geometry as G, spline
from jig.refine import SplineShape
from jig.topology import generated_field

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_generative import small_part  # noqa: E402

RNG = np.random.default_rng(7)


# -- representation ------------------------------------------------------------------

def test_spline_matches_scipys_cubic_interpolation_everywhere():
    c = RNG.normal(size=(9, 7, 8))
    p = RNG.uniform(-3, 11, size=(3, 500))          # inside and outside the grid
    ours = spline.evaluate(c, (0.0, 0.0, 0.0), 1.0, tuple(p))
    ref = ndimage.map_coordinates(c, p, order=3, prefilter=False, mode="nearest")
    np.testing.assert_allclose(ours, ref, atol=1e-12)


def test_spline_reproduces_a_plane_and_its_gradient_exactly():
    origin, shape = spline.coefficient_grid((0, 0, 0), (10, 8, 6), 1.5)
    n = np.array([0.3, -0.5, 0.81])
    n /= np.linalg.norm(n)
    nodes = spline.node_points(origin, 1.5, shape)
    c = spline.fit(nodes @ n - 2.0)
    p = RNG.uniform((1, 1, 1), (9, 7, 5), size=(300, 3))
    np.testing.assert_allclose(spline.evaluate(c, origin, 1.5, tuple(p.T)), p @ n - 2.0, atol=1e-6)
    np.testing.assert_allclose(spline.gradient(c, origin, 1.5, p), np.broadcast_to(n, p.shape),
                               atol=1e-6)


@pytest.mark.parametrize("shape", [G.Sphere((10, 8, 7), 5.0), G.Cylinder((10, 8, 7), 3.5, 30, "y")],
                         ids=["sphere", "cylinder"])
def test_fitted_distance_is_within_a_twentieth_of_the_spacing(shape):
    """§13.1 of the design note: the fit of an exact SDF, near its surface."""
    h = 1.0
    origin, cs = spline.coefficient_grid((0, 0, 0), (20, 16, 14), h)
    c = spline.fit(shape.evaluate(spline.node_points(origin, h, cs)))
    p = RNG.uniform((2, 2, 2), (18, 14, 12), size=(100_000, 3))
    exact = shape.evaluate(p)
    near = np.abs(exact) < h
    err = np.abs(spline.evaluate(c, origin, h, tuple(p.T)) - exact)[near]
    assert err.max() < 0.05 * h
    # Redistancing keeps the surface where it is.
    c2 = spline.redistance(c, origin, h)
    err2 = np.abs(spline.evaluate(c2, origin, h, tuple(p.T)) - exact)[near]
    assert err2.max() < 0.05 * h


def test_fit_region_uses_only_the_sign():
    h = 1.0
    origin, cs = spline.coefficient_grid((0, 0, 0), (20, 16, 14), h)
    ball = G.Sphere((10, 8, 7), 5.0)
    c = spline.fit_region(lambda p: np.sign(ball.evaluate(p)), origin, h, cs, fine=4)
    p = RNG.uniform((2, 2, 2), (18, 14, 12), size=(50_000, 3))
    exact = ball.evaluate(p)
    near = np.abs(exact) < h
    assert np.abs(spline.evaluate(c, origin, h, tuple(p.T)) - exact)[near].max() < 0.2 * h


def test_lattice_basis_and_its_transpose():
    c = RNG.normal(size=(8, 7, 9))
    origin, h = (-1.0, -2.0, 0.5), 1.25
    ax = [np.arange(0.3, 6, 0.4), np.arange(-0.7, 4, 0.4), np.arange(2.0, 9, 0.4)]
    p = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    p = p[RNG.permutation(len(p))]
    B = spline.LatticeBasis(origin, h, c.shape, p)
    np.testing.assert_allclose(B(c), spline.evaluate(c, origin, h, tuple(p.T)), atol=1e-12)
    g = RNG.normal(size=len(p))
    assert B(c) @ g == pytest.approx(np.sum(B.T(g) * c), rel=1e-12)
    for a in range(3):
        dB = spline.LatticeBasis(origin, h, c.shape, p, deriv=a)
        np.testing.assert_allclose(dB(c), spline.gradient(c, origin, h, p)[:, a], atol=1e-12)


def test_mirror_and_fold_are_transposes():
    z, g = RNG.normal(size=(3, 2, 4)), RNG.normal(size=(3, 4, 4))
    full = spline.mirror(z, 1)
    assert full.shape == (3, 4, 4) and np.allclose(full, np.flip(full, 1))
    assert np.sum(full * g) == pytest.approx(np.sum(z * spline.fold(g, 1)))
    origin, shape = spline.coefficient_grid((0, 0, 0), (10, 7, 4), 2.0, symmetry=1)
    ys = origin[1] + 2.0 * np.arange(shape[1])
    assert shape[1] % 2 == 0 and np.allclose(ys + ys[::-1], 7.0)     # pairs about the mid-plane


def test_bspline_field_is_a_shape_that_round_trips():
    origin, cs = spline.coefficient_grid((0, 0, 0), (12, 10, 10), 2.0)
    c = spline.fit(G.Sphere((6, 5, 5), 3.0).evaluate(spline.node_points(origin, 2.0, cs)))
    field = G.BSplineField(origin, 2.0, c)
    body = G.Union([field, G.Box((0, 5, 5), (2, 4, 4))], blend=0.5)
    again = jig.from_dict(json.loads(body.to_json()))
    p = RNG.uniform(0, 12, size=(200, 3))
    np.testing.assert_allclose(again.evaluate(p), body.evaluate(p))
    assert again.content_hash() == body.content_hash()


def test_a_flat_level_set_still_reads_as_a_distance():
    """The slope of a level set does not move its surface, so it must not
    change the shape either: 0.05 is what the stage drifts to on thin members."""
    h = 1.0
    origin, cs = spline.coefficient_grid((0, 0, 0), (20, 16, 14), h)
    ball = G.Sphere((10, 8, 7), 5.0)
    c = spline.fit(ball.evaluate(spline.node_points(origin, h, cs)))
    p = RNG.uniform((2, 2, 2), (18, 14, 12), size=(50_000, 3))
    exact = ball.evaluate(p)
    near = np.abs(exact) < h
    for slope in (1.0, 0.05, 4.0):
        got = G.BSplineField(origin, h, slope * c).evaluate(p)
        assert np.abs(got - exact)[near].max() < 0.05 * h, slope
        assert np.array_equal(got <= 0, spline.evaluate(c, origin, h, tuple(p.T)) <= 0)


def test_the_analysis_does_not_see_the_slope_of_a_level_set():
    """Partial material spread by a flat level set once carried load that the
    solid, which is what is exported, cannot (design note §17, item 10)."""
    part = _part()
    origin, cs = spline.coefficient_grid(part.domain.lo, part.domain.hi, 2.5)
    c = spline.fit_region(BEAM.evaluate, origin, 2.5, cs, sigma=1.25)
    a, b = (jig.verify(part.to_study(jig.topology.compose(part, G.BSplineField(origin, 2.5, k * c), 0.0)),
                       {}, voxel=2.0).responses for k in (1.0, 0.1))
    for k in a:
        assert b[k] == pytest.approx(a[k], rel=0.01), k


# -- analysis of a sampled SDF -------------------------------------------------------

def _part(symmetry=None):
    pad = jig.LoadPad("tip", at=(37, 5, 10), normal="+z", size=(6, 6), force=(0, 0, -300),
                      thickness=2.5)
    return jig.Part(
        name="beam", domain=jig.Domain((0, 0, 0), (40, 10, 10), voxel=2.5, symmetry=symmetry),
        material=jig.materials.AL6061_T6,
        interfaces=[jig.BoltHole("bolt", at=(0, 5, 5), axis="-x", size="M3", boss=2.0, depth=4.0,
                                 head_access=False), pad],
        objective=jig.Minimize(jig.Compliance()),
        constraints=[jig.Mass() <= 1.0, jig.MaxVonMises(ignore_near_bcs=2.5) <= 100.0],
        monitor=[jig.Displacement(pad.region), jig.MaxFailureIndex(ignore_near_bcs=2.5)])


BEAM = G.Difference(G.box_between((-5, 2, 2), (45, 8, 8.3)), G.Cylinder((20, 5, 5), 1.7, 20, "y"))


def test_run_sdf_is_run_on_the_same_shape():
    """Given the composed SDF at the samples, run_sdf is the ordinary
    finite-cell analysis of that shape: same responses, same peaks."""
    part = _part()
    shape = jig.topology.compose(part, BEAM, 1.0)
    an = part.to_study(shape).analysis("numpy")
    a = an.run(gradients=False)
    b = an.run_sdf(shape.evaluate(an.discretization.sub_points), shape, gradients=False)
    assert b.wrt == "sdf"
    for k in a.responses:
        assert b.responses[k] == pytest.approx(a.responses[k], rel=1e-10)
    assert b.peaks == pytest.approx(a.peaks, rel=1e-10)


def _spline_shape(backend, symmetry):
    part = _part(symmetry)
    study = part.to_study()
    study.domain.voxel = 2.0
    an = study.analysis(backend)
    axis = None if symmetry is None else "xyz".index(symmetry)
    origin, cs = spline.coefficient_grid(part.domain.lo, part.domain.hi, 2.5, axis)
    c = spline.fit_region(BEAM.evaluate, origin, 2.5, cs, sigma=1.25)
    ss = SplineShape(part, an, origin, 2.5, cs, 1.25, axis)
    ss.hold_weights = False                 # the exact gradient
    return ss, ss.design(c) + 0.05 * RNG.normal(size=ss.design(c).size)


@pytest.mark.parametrize("symmetry", [None, "y"])
def test_coefficient_gradients_match_finite_differences(symmetry):
    """(2)-(3) of the design note through the interfaces, every response kind,
    at a generic design (random perturbation, random direction)."""
    ss, z = _spline_shape("numpy", symmetry)
    ev, grads = ss.evaluate(z)
    v = RNG.normal(size=z.size)
    eps = 1e-4
    up, _ = ss.evaluate(z + eps * v, gradients=False)
    down, _ = ss.evaluate(z - eps * v, gradients=False)
    for k in ev.responses:
        fd = (up.responses[k] - down.responses[k]) / (2 * eps)
        tol = 1e-3 if "von_mises" in k or "failure" in k else 1e-5
        assert grads[k] @ v == pytest.approx(fd, rel=tol), k


def test_held_weights_drop_only_the_stress_weight_term():
    ss, z = _spline_shape("numpy", None)
    _, exact = ss.evaluate(z)
    ss.hold_weights = True
    _, held = ss.evaluate(z)
    for k in ("compliance", "mass", "displacement[tip]"):
        np.testing.assert_allclose(held[k], exact[k])
    assert not np.allclose(held["max_von_mises"], exact["max_von_mises"])


# -- the driver -----------------------------------------------------------------------

@pytest.fixture(scope="module")
def density_result():
    part = small_part()
    return jig.generate(part, maxiter=10, verbose=False, validate=False)


def test_refine_returns_a_spline_part_and_leaves_the_input_alone(density_result):
    before = pickle.dumps(density_result.shape)
    out = jig.refine(density_result, iters=3, voxel=2.5, verbose=False)
    assert pickle.dumps(density_result.shape) == before
    field, _ = generated_field(out.shape)
    assert isinstance(field, G.BSplineField) and out.density_shape is density_result.shape
    assert out.stage["iterations"] == 3 == len(out.history) - len(density_result.history)
    assert all(row["stage"] == "shape" for row in out.history[out.stage["first"]:])
    assert out.final.wrt == "sdf" and out.final.grid.h == 2.5
    # The shape is an ordinary shape: it re-analyses like any other.
    ev = out.check(voxel=2.5)
    assert ev.responses["compliance"] == pytest.approx(out.final.responses["compliance"], rel=1e-6)
    assert "Shape stage: 3 iterations" in out.report()
    json.dumps(out.to_dict()["stage"])


def test_refine_improves_a_stiffness_design(density_result):
    """At the density design's own mass, the smooth shape gets stiffer."""
    out = jig.refine(density_result, iters=15, voxel=2.5, verbose=False)
    rows = out.history[out.stage["first"]:]
    assert rows[-1]["compliance"] < rows[0]["compliance"]
    assert rows[-1]["volume"] <= 1200.0 * 1.02


def test_refine_rejects_nonsense(density_result):
    with pytest.raises(jig.ModelError):
        jig.refine(density_result, iters=0, verbose=False)
    with pytest.raises(jig.ModelError):
        jig.refine(density_result, spacing=-1.0, verbose=False)


def test_the_stage_survives_cutting_the_part_through():
    """A step that severs a member reads a stress 10^4 times its limit, and
    MMA's subproblem then divided by zero (theory §10.1)."""
    part = dataclasses.replace(_part(), objective=jig.Minimize(jig.Mass()), monitor=[],
                               constraints=[jig.MaxVonMises(ignore_near_bcs=2.0) <= 150.0])
    result = jig.generate(part, maxiter=10, verbose=False, validate=False)
    out = jig.refine(result, iters=16, voxel=2.5, move=0.1, min_thickness=0, verbose=False)
    rows = out.history[out.stage["first"]:]
    worst = max(r["max_von_mises"] for r in rows)
    assert worst > 100 * 150.0                               # it did cut it through
    assert rows[-1]["max_von_mises"] < 0.1 * worst           # and came back


# -- minimum member thickness -------------------------------------------------------------

def _plate(t, symmetry=None, tilt=0.0, at=5.0):
    """A generated plate ``t`` mm thick across the whole domain, no interfaces."""
    part = dataclasses.replace(_part(symmetry), interfaces=[
        jig.LoadPad("tip", at=(37, 5, 10), normal="+z", size=(2, 2), force=(0, 0, -300), thickness=0.1)])
    study = part.to_study()
    study.supports = [jig.Fixed(jig.Region("wall", G.box_between((-1, -1, -1), (0.1, 11, 11))))]
    study.domain.voxel = 1.0
    axis = None if symmetry is None else "xyz".index(symmetry)
    origin, cs = spline.coefficient_grid(part.domain.lo, part.domain.hi, 1.0, axis)
    nodes = spline.node_points(origin, 1.0, cs)
    n = np.array([np.sin(tilt), 0.0, np.cos(tilt)])
    c = spline.fit(np.abs((nodes - [20.0, 5.0, at]) @ n) - t / 2)
    return SplineShape(part, study.analysis("numpy"), origin, 1.0, cs, 0.0, axis), c


@pytest.mark.parametrize("tilt", [0.0, 0.1])
def test_min_thickness_reads_a_plate(tilt):
    """A plate is as thick as it is, square to the grid or not, and only a
    thinner one than asked violates the limit."""
    from jig.thickness import MinThickness
    for t in (1.2, 1.6, 2.5):
        ss, c = _plate(t, tilt=tilt)
        ss.phi(c)
        limit = MinThickness(ss, 2.0)
        if t < 2.0:
            assert limit.thinnest(c) == pytest.approx(t, abs=0.1)
            assert limit.evaluate(c)[0] > 0
        else:
            assert limit.thinnest(c) is None and limit.evaluate(c)[0] == -1.0


@pytest.mark.parametrize("symmetry", [None, "y"])
def test_min_thickness_gradient_moves_both_faces(symmetry):
    """Raising every coefficient by e thins a plate by 2e, both faces by e
    (one of them at the lattice's samples, the other where they look).  To
    10%: the samples' weights are held."""
    from jig.thickness import MinThickness
    ss, c = _plate(1.5, symmetry, at=5.13)
    limit = MinThickness(ss, 2.0)

    def value(c, gradient=False):
        ss.phi(c)
        return limit.evaluate(c, gradient)
    _, g = value(c, True)
    e = 1e-4
    fd = (value(c + e)[0] - value(c - e)[0]) / (2 * e)
    assert fd > 0 and g.sum() == pytest.approx(fd, rel=0.1)


def test_an_edge_and_a_bolt_hole_are_no_thin_members():
    """Material tapering to an edge at the design space's wall, and the wall
    round an interface's hole, whose thickness the interface gives."""
    from jig.thickness import MinThickness
    ss, c = _plate(6.0, tilt=np.pi / 3)                       # meets the walls z = 0 and 10 at 60 degrees
    ss.phi(c)
    assert MinThickness(ss, 3.0).evaluate(c)[0] < 0
    ss, _ = _spline_shape("numpy", None)                      # M3 bolt, 2 mm boss
    slab = G.box_between((-5, -5, 2.2), (45, 15, 7.8))         # 1.1 mm over the hole
    c = spline.fit_region(slab.evaluate, ss.origin, ss.h, ss.shape)
    ss.phi(c)
    assert MinThickness(ss, 3.0).evaluate(c)[0] < 0


def test_a_shell_beside_a_screwdriver_channel_is_a_thin_member():
    """The channel runs the length of the part, and the interface says nothing
    of what is beside it: an aluminium lever kept four arms 2 mm thick there,
    with sixteen times the stress that the voxel check read."""
    from jig.thickness import MinThickness
    ss, _ = _spline_shape("numpy", None)
    bolt = dataclasses.replace(ss.part.interfaces[0], head_access=True)
    radius = bolt.fastener.head_diameter / 2
    ss.part = dataclasses.replace(ss.part, interfaces=[bolt, ss.part.interfaces[1]])
    top = 5.0
    while ss.part.voids()[0].evaluate(np.array([[20.0, 5.0, top]]))[0] <= 0 or top < 5 + radius:
        top += 0.05                                            # where the channel ends
    slab = G.box_between((-5, -5, -5), (45, 15, top + 1.2))
    c = spline.fit_region(slab.evaluate, ss.origin, ss.h, ss.shape)
    ss.phi(c)
    limit = MinThickness(ss, 3.0)
    value, g = limit.evaluate(c)
    assert value > 0 and limit.thinnest(c) < 2.2
    assert g.sum() > 0                                         # less material would be worse


def test_a_thin_neck_starts_whole():
    """A neck thinner than the spline's spacing is made as thick before the
    blur, which would cut it; what is thicker, and its edges, stay."""
    h, ends = 1.0, G.Union([G.box_between((0, 0, 0), (12, 16, 16)), G.box_between((28, 0, 0), (40, 16, 16))])
    neck = G.Union([ends, G.box_between((10, 7.3, 7.3), (30, 8.7, 8.7))])
    at = spline.node_points((-2, -2, -2), 0.5, (89, 41, 41))
    inside = (neck.evaluate(at.reshape(-1, 3)) <= 0).reshape(at.shape[:3])
    out = spline.thicken(inside, 0.5, 4.0)
    middle = out[44]                                           # x = 20
    assert middle.sum() * 0.25 == pytest.approx(np.pi * 2 ** 2, rel=0.3)
    assert (out[:22] == inside[:22]).all()                     # the block, its corners too
    origin, cs = spline.coefficient_grid((0, 0, 0), (40, 16, 16), 4.0)
    x = np.stack([np.linspace(12, 28, 50), np.full(50, 8.0), np.full(50, 8.0)], 1)
    for least, whole in ((0.0, False), (4.0, True)):
        c = spline.fit_region(neck.evaluate, origin, 4.0, cs, sigma=1.0, least=least)
        assert (spline.evaluate(c, origin, 4.0, tuple(x.T)) < 0).all() == whole


def test_the_stage_thickens_thin_members(density_result):
    thin = jig.refine(density_result, iters=12, voxel=1.25, min_thickness=0, verbose=False)
    held = jig.refine(density_result, iters=12, voxel=1.25, min_thickness=3.0, verbose=False)
    assert "thinnest" not in thin.stage and held.stage["min_thickness"] == 3.0
    rows = held.history[held.stage["first"]:]
    assert rows[-1]["thin"] < max(r["thin"] for r in rows[:3])
    assert "at least 3 mm thick asked" in held.report()
    # By default two voxels, or what the part asks if that is more.
    out = jig.refine(density_result, iters=1, voxel=1.25, verbose=False)
    assert out.stage["min_thickness"] == 2.5
    part = dataclasses.replace(density_result.part, process=jig.Process(min_thickness=4.0))
    out = jig.refine(dataclasses.replace(density_result, part=part), iters=1, voxel=1.25, verbose=False)
    assert out.stage["min_thickness"] == 4.0


def test_process_refuses_a_nonsense_thickness():
    with pytest.raises(jig.ModelError, match="min_thickness"):
        jig.Process(min_thickness=-1.0)
    assert jig.from_dict({"type": "Process", "min_feature": 2.0}).min_thickness == 0.0    # saved before it
