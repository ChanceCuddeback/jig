"""Generative design: interfaces, MMA, filter/projection chain, end to end."""

import dataclasses
import json

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.mma import MMA
from jig.topology import DesignMap, density_filter, project, regional_boxes

from bracket_generative import build_part  # noqa: E402

needs_jax = pytest.mark.skipif(not jig.JaxBackend.is_available(), reason="jax not installed")


def small_part(symmetry=None, material=jig.materials.AL6061_T6, **kw):
    """A 40 x 10 x 10 mm cantilever: one bolt on the wall, a load at the tip."""
    return jig.Part(
        name="small",
        domain=jig.Domain((0, 0, 0), (40, 10, 10), voxel=2.5, symmetry=symmetry),
        material=material,
        interfaces=[jig.BoltHole("bolt", at=(0, 5, 5), axis="-x", size="M3", boss=2.0, depth=4.0,
                                head_access=False),  # would bore down the whole beam
                    jig.LoadPad("tip", at=(37, 5, 10), normal="+z", size=(6, 6),
                               force=(0, 0, -100), thickness=2.5)],
        objective=jig.Minimize(jig.Compliance()),
        constraints=[jig.Volume() <= 1200.0],
        **kw)


# -- MMA ----------------------------------------------------------------------

def test_mma_solves_svanbergs_toy_problem():
    opt = MMA(3, 2, 0.0, 5.0, move=1.0)
    x = np.array([4.0, 3.0, 2.0])
    c1, c2 = np.array([5, 2, 1]), np.array([3, 4, 3])
    for _ in range(30):
        f = [((x - c1) ** 2).sum() - 9, ((x - c2) ** 2).sum() - 9]
        x = opt.step(x, (x ** 2).sum(), 2 * x, f, [2 * (x - c1), 2 * (x - c2)])
    np.testing.assert_allclose(x, [2.0175, 1.7800, 1.2375], atol=2e-4)  # Svanberg (2007)


def test_mma_respects_bounds_and_an_active_constraint():
    n = 50
    t = np.linspace(-1, 2, n)
    opt = MMA(n, 1, 0.0, 1.0, move=0.5)
    x = np.full(n, 0.5)
    for _ in range(60):
        x = opt.step(x, np.sum((x - t) ** 2), 2 * (x - t), [x.sum() - 10.0], [np.ones(n)])
    assert x.min() >= 0 and x.max() <= 1
    assert x.sum() == pytest.approx(10.0, abs=1e-4)


# -- filter, projection, chain rule ----------------------------------------------

def test_filter_rows_sum_to_one_and_reach_the_radius():
    g = jig.physics.VoxelGrid.covering((0, 0, 0), (20, 10, 10), 2.0)
    H = density_filter(g, 4.5)
    np.testing.assert_allclose(np.asarray(H.sum(1)).ravel(), 1.0)
    row = H[g.n_elements // 2].toarray().ravel()
    d = np.linalg.norm(g.element_centers() - g.element_centers()[g.n_elements // 2], axis=1)
    assert np.all(d[row > 0] < 4.5) and np.all(row[(d < 4.4)] > 0)


@pytest.mark.parametrize("beta", [1.0, 8.0])
def test_projection_derivative(beta):
    x = np.linspace(0.01, 0.99, 50)
    v, dv = project(x, beta)
    fd = (project(x + 1e-6, beta)[0] - project(x - 1e-6, beta)[0]) / 2e-6
    np.testing.assert_allclose(dv, fd, rtol=1e-6)
    assert project(np.array([0.0, 1.0]), beta)[0] == pytest.approx([0.0, 1.0])


REGIONAL_STRESS = jig.MaxVonMises(ignore_near_bcs=2.5, within=G.box_between((10, -1, -1), (30, 11, 11)),
                                  name="stress_mid")


REGIONAL_INDEX = jig.MaxFailureIndex(ignore_near_bcs=2.5, within=G.box_between((10, -1, -1), (30, 11, 11)),
                                     name="index_mid")
# An orthotropic print, raster along the beam, built along y: every constant distinct.
PRINTED = jig.OrthotropicMaterial(
    "test print", E=(4000.0, 2500.0, 1500.0), nu=(0.35, 0.30, 0.40), G=(1200.0, 250.0, 600.0),
    density=1250.0, strength=(40.0, 25.0, 15.0), shear_strength=(20.0, 10.0, 12.0)).oriented("x", "y")
# The same print, stronger in compression than in tension: the Tsai-Wu index.
PRINTED_TW = dataclasses.replace(PRINTED, compressive_strength=(55.0, 35.0, 30.0))


@pytest.mark.parametrize("label,material", [("compliance", jig.materials.AL6061_T6),
                                            ("stress_mid", jig.materials.AL6061_T6),
                                            ("compliance", PRINTED), ("index_mid", PRINTED),
                                            ("index_mid", PRINTED_TW)],
                         ids=["compliance", "stress_mid", "compliance-printed", "index_mid-printed",
                              "index_mid-tsai-wu"])
@pytest.mark.parametrize("beta", [1.0, 4.0])
def test_design_gradient_matches_finite_differences(beta, label, material):
    part = small_part(material=material, monitor=[REGIONAL_STRESS, REGIONAL_INDEX])
    an = part.to_study().analysis("numpy")
    dm = DesignMap(part, an.discretization.grid, an.discretization.centers, 4.0)
    z = np.random.default_rng(3).uniform(0.3, 0.8, dm.n)
    rho, chain = dm(z, beta)
    g = chain(an.run_density(rho).gradients[label])
    for i in np.random.default_rng(4).choice(dm.n, 4, replace=False):
        zp, zm = z.copy(), z.copy()
        zp[i] += 1e-6
        zm[i] -= 1e-6
        fp = an.run_density(dm(zp, beta)[0], False).responses[label]
        fm = an.run_density(dm(zm, beta)[0], False).responses[label]
        assert g[i] == pytest.approx((fp - fm) / 2e-6, rel=1e-4, abs=1e-6 * abs(g).max())


@needs_jax
@pytest.mark.parametrize("material", [jig.materials.AL6061_T6, PRINTED, PRINTED_TW],
                         ids=["isotropic", "printed", "tsai-wu"])
def test_run_density_agrees_across_backends(material):
    study = small_part(material=material, monitor=[jig.MaxVonMises(), REGIONAL_STRESS,
                                                   jig.MaxFailureIndex(), REGIONAL_INDEX,
                                                   jig.Mass()]).to_study()
    rho = np.random.default_rng(0).uniform(0.05, 1.0, study.analysis().discretization.grid.n_elements)
    a = study.analysis("numpy").run_density(rho)
    b = study.analysis("jax").run_density(rho)
    assert a.wrt == b.wrt == "density"
    for k in a.responses:
        assert b.responses[k] == pytest.approx(a.responses[k], rel=1e-9)
        np.testing.assert_allclose(b.gradients[k], a.gradients[k], rtol=1e-6,
                                   atol=1e-9 * np.abs(a.gradients[k]).max())


# -- interfaces and boundary conditions ---------------------------------------------

def test_bolt_hole_makes_a_boss_with_a_clear_bore_and_head_access():
    b = jig.BoltHole("b", at=(0, 20, 12), axis="-x", size="M6", boss=4.0, depth=8.0)
    solid, void = b.solid(), b.void()
    pts = np.array([[4, 20, 12],          # bore centre: void
                    [4, 20 + 5.0, 12],    # in the boss wall: solid, not void
                    [30, 20, 12],         # head access, deep in the part: void
                    [4, 20 + 9.0, 12]])   # outside the boss: neither
    assert list(solid.evaluate(pts) <= 0) == [True, True, False, False]
    assert list(void.evaluate(pts) <= 0) == [True, False, True, False]
    assert b.clearance == 6.6


def test_symmetric_model_carries_half_of_a_straddling_load():
    study = build_part(voxel=5.0).to_study()
    d = study.analysis().discretization
    assert d.F[0, 2::3].sum() == pytest.approx(-3000.0 / 2)
    # two of the four bolts are on the mirrored side: their images are analysed
    assert d.fixed.size > 0


def test_symmetry_refuses_a_one_sided_load():
    """A half model mirrors everything: a load on one side only would be
    silently doubled into a symmetric pair."""
    part = small_part(symmetry="y")
    part.interfaces[1] = jig.LoadPad("tip", at=(37, 8, 10), normal="+z", size=(6, 3),
                                    force=(0, 0, -100), thickness=2.5)
    with pytest.raises(ValueError, match="mirror-symmetric"):
        part.to_study().analysis()


def test_symmetry_refuses_a_force_across_the_plane():
    part = small_part(symmetry="y")
    part.interfaces[1] = jig.LoadPad("tip", at=(37, 5, 10), normal="+z", size=(6, 6),
                                    force=(0, 50, -100), thickness=2.5)
    with pytest.raises(ValueError, match="loads"):
        part.to_study().analysis()


def test_symmetry_accepts_a_mirrored_pair_of_loads():
    part = small_part(symmetry="y")
    part.interfaces[1:] = [jig.LoadPad(f"tip{i}", at=(37, y, 10), normal="+z", size=(6, 3),
                                      force=(0, 0, -50), thickness=2.5)
                           for i, y in enumerate((3, 7))]
    d = part.to_study().analysis().discretization
    assert d.F[0, 2::3].sum() == pytest.approx(-100.0 / 2)


def test_symmetric_mean_displacement_counts_the_mirror_image():
    """Mean of a symmetric field over a straddling region: plane nodes once,
    the others twice (themselves and their mirror image)."""
    part = small_part(symmetry="y")
    d = part.to_study().analysis().discretization
    pad = part.interfaces[1].region
    lz = d.mean_displacement_vector(pad, (0, 0, -1))[2::3]
    assert lz.sum() == pytest.approx(-1.0)           # a uniform field reads as itself
    on_plane = d._on_plane()
    w = lz[lz != 0]
    assert np.allclose(np.sort(np.unique(np.round(w / w.max(), 9))), [1.0, 2.0])
    assert np.all(lz[on_plane & (lz != 0)] == w.max())
    ly = d.mean_displacement_vector(pad, (0, 1, 0))[1::3]
    assert np.allclose(ly[~on_plane], 0.0)            # mirrored y-motion cancels (on the plane
                                                      # it is held at zero by the symmetry BC)


def test_thin_region_snaps_to_nearest_node_layer():
    part = small_part()
    part.domain.voxel = 3.0                        # no node layer at z = 10
    d = part.to_study().analysis().discretization
    assert d.F[0, 2::3].sum() == pytest.approx(-100.0)


def test_part_round_trips_through_json():
    part = build_part(voxel=5.0)
    clone = jig.from_dict(json.loads(part.to_json()))
    assert clone.content_hash() == part.content_hash()


def test_stress_mask_excludes_near_supports_and_outside_region():
    d = small_part().to_study().analysis().discretization
    assert d.stress_mask(0.0).all()
    near = d.stress_mask(2.5)
    assert 0 < (near == 0).sum() < 0.2 * near.size
    mid = (d.centers[:, 0] > 10) & (d.centers[:, 0] < 30)
    assert np.all(near[mid] == 1.0)                          # far from the bolt and the pad...
    tip = d.centers[:, 0] > 33                               # ...except under the load pad
    assert np.any(near[tip] == 0)
    region = d.stress_mask(0.0, G.box_between((10, -1, -1), (30, 11, 11)))
    assert np.array_equal(region == 1, (d.centers[:, 0] > 10) & (d.centers[:, 0] < 30))


def test_regional_boxes_partition_the_elements():
    g = jig.physics.VoxelGrid.covering((0, 0, 0), (40, 10, 10), 2.5)
    c = g.element_centers()
    boxes = regional_boxes(c, g.h, 8)
    inside = np.stack([b.evaluate(c) <= 0 for b in boxes])
    assert len(boxes) == 8
    assert np.all(inside.sum(0) == 1)                        # each element in exactly one
    assert inside.sum(1).min() >= 0.5 * inside.sum(1).max()  # roughly balanced


# -- end to end -----------------------------------------------------------------------

# -- density -> shape: a true distance, and the load path -----------------------

def test_redistancing_keeps_the_surface_and_measures_distance():
    """theory §11.2: a scaled field (|grad phi| = 0.2) becomes the distance
    to the same surface, to h/2 everywhere and closer near the surface."""
    from jig import spline
    h = 0.5
    x = np.arange(-5, 5.01, h)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    r = np.sqrt(X**2 + Y**2 + Z**2)
    d = spline.redistance_samples(0.2 * (r - 3.0), h)
    assert np.array_equal(d <= 0, r <= 3.0)
    assert np.abs(d - (r - 3.0)).max() <= 0.5 * h
    near = np.abs(r - 3.0) < h
    assert np.abs(d - (r - 3.0))[near].max() < 0.1 * h


def test_redistancing_keeps_a_thin_member_thin():
    """The ridge of a member just past the cut level has no gradient; the
    estimate there is capped at the crossings, or the member (0.62 mm
    between crossings) came out 3.54 mm thick and distorted the design."""
    from jig import spline
    h, r = 2.5, 6.25
    x = np.arange(-6, 7) * h
    phi = np.broadcast_to(((0.48 - 0.5 * np.exp(-(x / 4.0) ** 2)) * 2 * r)[:, None, None],
                          (x.size, 5, 5))
    d = spline.redistance_samples(phi, h)[:, 2, 2]
    xs = np.linspace(x[0], x[-1], 20001)
    width = lambda f: np.count_nonzero(np.interp(xs, x, f) <= 0) * (xs[1] - xs[0])
    assert width(phi[:, 2, 2]) == pytest.approx(0.62, abs=0.01)
    assert width(d) < 0.8


def test_a_grey_gap_reads_as_far_outside():
    """The case that let a part in two pieces pass the voxel check: a flat
    field just past the cut level (0.05 below it, times 2r) across a 6 mm
    gap read 0.375 mm outside.  Redistanced, its middle is 3 mm out."""
    from jig import spline
    h, r = 1.0, 3.75
    xt = np.full((31, 9, 9), 0.0)
    xt[2:-2, 2:-2, 2:-2] = 0.9                       # material ...
    xt[12:19, 2:-2, 2:-2] = 0.35                     # ... with a grey 6 mm gap (x = 12..18)
    raw = (0.4 - xt) * 2 * r
    d = spline.redistance_samples(raw, h)
    assert raw[15, 4, 4] == pytest.approx(0.375)
    assert d[15, 4, 4] == pytest.approx(3.5, abs=0.5 * h)   # midway; surface at ~11.6 and ~18.4


def beam_study(gap: bool, symmetry=None):
    """A 30 x 6 x 6 mm beam held at x = 0, loaded at x = 30; with ``gap``, a
    4 mm cut at its middle leaves the loaded end loose."""
    body = G.box_between((0, 0, 0), (30, 6, 6))
    if gap:
        body = G.Difference(body, G.box_between((13, -1, -1), (17, 7, 7)))
    wall = jig.Region("wall", G.box_between((-0.1, -1, -1), (0.1, 7, 7)))
    tip = jig.Region("tip", G.box_between((29.9, -1, -1), (30.1, 7, 7)))
    return jig.Study(geometry=body, material=jig.materials.AL6061_T6,
                     domain=jig.Domain((0, 0, 0), (30, 6, 6), voxel=1.0, symmetry=symmetry),
                     supports=[jig.Fixed(wall, "xyz")], loads=[jig.Force(tip, (0, 0, -10))],
                     objective=jig.Minimize(jig.Compliance()))


@pytest.mark.parametrize("symmetry", [None, "y"])
def test_load_path_finds_a_load_that_reaches_no_support(symmetry):
    """theory §12.3: a loaded end cut off from the wall is found, on the half
    model too (the plane's held normal is no support); the whole beam is
    connected."""
    for gap, loose in ((False, False), (True, True)):
        an = beam_study(gap, symmetry).analysis("numpy")
        ev = an.run({}, gradients=False)
        n = an.discretization.unsupported_loads(ev.fields["rho"])
        assert (n > 0) == loose


def test_a_shape_in_two_pieces_fails_both_checks():
    """The 40 mm cantilever after 12 iterations is two pieces: the voxel
    check's load path and the body-fitted check both fail it, and the
    report says why."""
    pytest.importorskip("pytetwild", reason="the body-fitted check needs pytetwild")
    from test_events import stress_part
    res = jig.generate(stress_part(), maxiter=12, check_voxel=2.5, check_rounds=0, verbose=False)
    assert res.checks[0]["unsupported_loads"] > 0 and not res.checks[0]["feasible"]
    assert res.validation is None and "touches no support" in res.validation_failure
    report = res.report()
    assert "[VIOLATED] load path" in report and "NO LOAD PATH" in report
    from jig.sweep import judge
    assert not judge(res.part, res, check_voxel=2.5)["feasible"]


def test_generate_finds_a_stiff_layout_within_budget(tmp_path):
    part = small_part()
    res = jig.generate(part, maxiter=120, beta_every=20, verbose=False, validate=False)
    budget = part.constraints[0].limit
    assert res.final.responses["volume"] <= 1.03 * budget
    assert res.final.responses["compliance"] < 0.5 * res.initial.responses["compliance"]
    # 4 voxels across: most voxels sit in the one-voxel transition layer
    assert res.grey < 0.25
    assert res.converged
    # the frozen interfaces survive: boss voxels solid, bore voxels empty
    assert np.all(res.rho[res.design_map.solid] == 1.0)
    assert np.all(res.rho[res.design_map.void] == 0.0)
    # the generated shape is a closed mesh and re-analyses close to the density model
    mesh = jig.realize(res.shape, {}, part.domain, resolution=1.0)
    e = np.sort(np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]]), 1)
    assert np.all(np.unique(e, axis=0, return_counts=True)[1] == 2)
    # the shape keeps the optimized amount of material, and is about as stiff
    check = res.check(voxel=1.25)
    assert check.responses["volume"] == pytest.approx(res.final.responses["volume"], rel=0.05)
    assert check.responses["compliance"] < 2.0 * res.final.responses["compliance"]
    # the generated shape saves and reloads exactly
    loaded = jig.load(res.shape.save(tmp_path / "shape.json"))
    assert loaded.content_hash() == res.shape.content_hash()
    pts = np.random.default_rng(5).uniform((-2, -2, -2), (42, 12, 12), (500, 3))
    np.testing.assert_array_equal(loaded.evaluate(pts), res.shape.evaluate(pts))


def test_stress_constrained_generation_holds_on_the_shape():
    """Mechanism, on a coarse grid (fast): the returned shape passes its own check."""
    part = small_part(process=jig.Process(min_feature=5.0))
    part.objective = jig.Minimize(jig.Volume())
    limit = 60.0
    part.constraints = [jig.MaxVonMises(ignore_near_bcs=2.5) <= limit]
    res = jig.generate(part, maxiter=150, beta_every=25, check_voxel=1.25, verbose=False, validate=False)
    assert res.checks and res.checks[res.chosen_round]["feasible"]
    assert res.checked["max_von_mises"] <= limit * (1 + res.check_tol)
    assert res.final.responses["volume"] < res.initial.responses["volume"]
    # the regional constraints are internal: not in the report
    assert "max_von_mises[" not in res.report()
    # least-volume problems start from the full (feasible) design
    assert res.initial.responses["volume"] == pytest.approx(4000.0, rel=0.02)


def test_failure_index_constrained_generation_of_a_print_holds_on_the_shape():
    """The same mechanism for an orthotropic print and its failure index:
    regional split, calibration and the shape check all take the measure
    of the response they are given.  Strengths are 3x PRINTED_TW's, so that
    the solid beam (index ~0.2) has the room the isotropic test has; the
    tension/compression asymmetry exercises the Tsai-Wu linear term."""
    strong = dataclasses.replace(
        PRINTED_TW, strength=tuple(3 * s for s in PRINTED_TW.strength),
        shear_strength=tuple(3 * s for s in PRINTED_TW.shear_strength),
        compressive_strength=tuple(3 * s for s in PRINTED_TW.compressive_strength))
    part = small_part(material=strong, process=jig.Process(min_feature=5.0))
    part.objective = jig.Minimize(jig.Volume())
    limit = 0.6
    part.constraints = [jig.MaxFailureIndex(ignore_near_bcs=2.5) <= limit]
    res = jig.generate(part, maxiter=150, beta_every=25, check_voxel=1.25, verbose=False, validate=False)
    assert res.checks and res.checks[res.chosen_round]["feasible"]
    assert res.checked["max_failure_index"] <= limit * (1 + res.check_tol)
    assert res.final.responses["volume"] < res.initial.responses["volume"]
    assert "max_failure_index[" not in res.report()
    assert res.internal and all(k.startswith("max_failure_index[") for k in res.internal)


@pytest.mark.slow
def test_stress_constrained_generation_saves_material_when_resolved():
    """Resolved members: the shape passes and material is still saved.  The
    correction can be conservative when the density model reads stress far
    below the shape (here about 4x in the first round), so this asserts a
    real saving, not an optimum."""
    part = small_part(process=jig.Process(min_feature=3.75))
    part.domain.voxel = 1.25
    part.objective = jig.Minimize(jig.Volume())
    limit = 60.0
    part.constraints = [jig.MaxVonMises(ignore_near_bcs=1.25) <= limit]
    res = jig.generate(part, maxiter=100, beta_every=20, check_voxel=0.833,
                      check_rounds=2, verbose=False, validate=False)
    assert res.checked["max_von_mises"] <= limit * (1 + res.check_tol)
    assert res.final.responses["volume"] < 0.85 * res.initial.responses["volume"]


def test_report_keeps_responses_whose_label_has_brackets():
    """Displacement's default label is 'displacement[<region>]'; only
    generate's own regional stress constraints are hidden from the report."""
    part = small_part()
    pad = part.interfaces[1]
    part.monitor = [jig.Displacement(pad.region)]
    part.constraints = [jig.MaxVonMises() <= 500.0, jig.Volume() <= 1200.0]
    res = jig.generate(part, maxiter=3, verbose=False, validate=False)
    report = res.report()
    assert "displacement[tip]" in report
    assert "max_von_mises[" not in report
    assert res.internal and all(k.startswith("max_von_mises[") for k in res.internal)


def test_generate_does_not_change_the_part():
    part = small_part()
    part.constraints = [jig.MaxVonMises() <= 500.0]
    before = part.content_hash()
    jig.generate(part, maxiter=3, verbose=False, validate=False)
    assert part.content_hash() == before


def test_responses_with_the_same_label_are_refused():
    part = small_part()
    a = jig.MaxVonMises(within=G.box_between((0, 0, 0), (20, 10, 10)))
    b = jig.MaxVonMises(within=G.box_between((20, 0, 0), (40, 10, 10)))
    part.constraints = [a <= 100.0, b <= 150.0]
    with pytest.raises(ValueError, match="both labelled 'max_von_mises'"):
        part.to_study().analysis()
