"""Print direction and overhang limits (theory §9.6): the additive
manufacturing filter, the surface's overhang, and which way up to print."""

import dataclasses

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.backends import TriMesh
from jig.printing import DIRECTIONS, OverhangFilter
from jig.topology import DesignMap

RNG = np.random.default_rng(11)


def flat(a):
    return np.asarray(a).ravel(order="F")


def filter_for(shape, build="+z", solid=None, void=None, symmetry=None):
    none = np.zeros(shape, bool)
    return OverhangFilter(shape, build, flat(none if solid is None else solid),
                          flat(none if void is None else void), symmetry)


def in_mid_air(material, build="+z"):
    """Voxels of a boolean grid with none of the five below them, and not in
    the lowest layer that has any: straight from the definition, by voxel."""
    axis, up = "xyz".index(build[1]), 1 if build[0] == "+" else -1
    a = np.moveaxis(material, axis, 2)[:, :, ::up]
    out = []
    for i, j, k in np.argwhere(a):
        if k == 0:
            continue
        below = [(i, j), (i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
        if not any(0 <= p < a.shape[0] and 0 <= q < a.shape[1] and a[p, q, k - 1] for p, q in below):
            out.append((i, j, k))
    return out


def arch(n=12):
    """Two legs and a flat roof, one voxel layer resting on the plate."""
    a = np.zeros((n, 4, 8), bool)
    a[:2], a[-2:] = True, True
    a[:, :, 6:] = True
    return a


# -- the filter -------------------------------------------------------------------

@pytest.mark.parametrize("build", DIRECTIONS)
def test_the_filter_leaves_nothing_in_mid_air(build):
    axis, up = "xyz".index(build[1]), 1 if build[0] == "+" else -1
    a = np.moveaxis(arch()[:, :, ::up], 2, axis)
    assert len(in_mid_air(a, build)) == 6 * 4             # the roof between the legs' 45 degree cones
    f = filter_for(a.shape, build)
    printed = f.print(flat(a).astype(float))[0].reshape(a.shape, order="F")
    assert in_mid_air(printed > 0.5, build) == []
    assert np.all(printed[~a] < 1e-9) and printed.max() <= 1.0
    assert np.all(printed[a & (printed > 0.5)] > 0.98)    # what stays is whole
    assert (printed > 0.5).sum() == a.sum() - 6 * 4 - 4 * 4


@pytest.mark.parametrize("build", DIRECTIONS)
def test_any_level_of_the_printable_field_can_be_printed(build):
    x = RNG.random((7, 6, 5))
    f = filter_for(x.shape, build)
    y = f.printable(flat(x)).reshape(x.shape, order="F")
    assert np.all(y <= x)
    for level in (0.2, 0.5, 0.8):
        assert in_mid_air(y > level, build) == []
        # ... and it is the most of x that can: put back any voxel and it hangs.
        lost = (x > level) & (y <= level)
        for v in np.argwhere(lost)[:10]:
            z = y > level
            z[tuple(v)] = True
            assert tuple(np.moveaxis(z, "xyz".index(build[1]), 2).shape) and in_mid_air(z, build)


def test_every_direction_is_the_same_filter_turned():
    x = RNG.random((6, 6, 6))
    want = filter_for(x.shape, "+z").print(flat(x))[0].reshape(x.shape, order="F")
    for build in DIRECTIONS:
        axis, up = "xyz".index(build[1]), 1 if build[0] == "+" else -1
        turned = np.moveaxis(x[:, :, ::up], 2, axis)
        got = filter_for(x.shape, build).print(flat(turned))[0].reshape(x.shape, order="F")
        np.testing.assert_allclose(np.moveaxis(got, axis, 2)[:, :, ::up], want, rtol=1e-12)


@pytest.mark.parametrize("build,symmetry", [("+z", None), ("-x", None), ("+y", "x"), ("+y", "y"),
                                            ("-y", "y")])
def test_the_adjoint_matches_finite_differences(build, symmetry):
    shape = (5, 4, 6)
    solid, void = np.zeros(shape, bool), np.zeros(shape, bool)
    solid[3:, 1, 3], void[1, :, 2] = True, True
    f = filter_for(shape, build, solid, void, symmetry)
    x = np.where(flat(solid), 1.0, np.where(flat(void), 0.0, RNG.uniform(0.2, 0.9, solid.size)))
    w = RNG.standard_normal(solid.size)

    def value(x):
        rho = f.print(x)[0]
        return w @ rho + f.unsupported(rho)[0]
    rho, tape = f.print(x)
    g = f.pull_back(w + f.unsupported(rho)[1], tape)
    for i in np.flatnonzero(~flat(solid | void))[::5]:
        d = np.zeros(x.size)
        d[i] = 1e-6
        assert g[i] == pytest.approx((value(x + d) - value(x - d)) / 2e-6, abs=1e-6)
    assert np.all(g[flat(solid | void)] == 0)


def test_a_full_or_empty_design_prints_as_it_is():
    f = filter_for((5, 5, 5))
    for v in (0.0, 1.0):
        np.testing.assert_allclose(f.print(np.full(125, v))[0], v, atol=1e-12)
    grey = f.print(np.full(125, 0.5))[0].reshape(5, 5, 5, order="F")
    assert grey[1:4, 1:4].min() > 0.49                    # half dense stays half dense, inside


def test_mirror_voxels_hold_up_the_plane():
    """The half model prints as half of the whole."""
    half = RNG.random((4, 5, 6))
    whole = np.concatenate([half[::-1], half])
    got = filter_for(half.shape, "+z", symmetry="x").print(flat(half))[0]
    want = filter_for(whole.shape, "+z").print(flat(whole))[0].reshape(whole.shape, order="F")
    np.testing.assert_allclose(got.reshape(half.shape, order="F"), want[4:], rtol=1e-12)


def test_built_across_the_mirror_plane_both_halves_are_held_up():
    half = RNG.random((8, 8, 8))
    f = filter_for(half.shape, "+y", symmetry="y")
    for field in (f.printable(flat(half)), f.print(flat(np.round(half)))[0]):
        y = field.reshape(half.shape, order="F")
        whole = np.concatenate([y[:, ::-1], y], axis=1) > 0.5
        assert whole.any() and in_mid_air(whole, "+y") == []


def test_the_plate_is_under_the_design_spaces_lowest_layer():
    x, void = np.ones((4, 4, 6)), np.zeros((4, 4, 6), bool)
    void[:, :, :2] = True                                 # the design space begins above the domain's floor
    f = filter_for(x.shape, void=void)
    np.testing.assert_allclose(f.print(flat(np.where(void, 0, x)))[0], flat(~void))


# -- required solids and voids --------------------------------------------------------

def floating_boss():
    solid, void = np.zeros((7, 7, 8), bool), np.zeros((7, 7, 8), bool)
    solid[2:5, 2:5, 5:7] = True
    return solid, void


def test_a_floating_boss_stays_and_asks_for_support():
    solid, void = floating_boss()
    f = filter_for(solid.shape, solid=solid, void=void)
    bare = f.print(flat(solid).astype(float))[0]
    np.testing.assert_array_equal(bare, flat(solid))      # required: there, held up or not
    value, grad = f.unsupported(bare)
    assert value > 0.9 and not f.lost[False].any()
    assert f.unsupported(np.ones(solid.size))[0] < 1e-12  # the full design holds it up
    # The derivative asks for material right under the boss, and nowhere else.
    column = solid.copy()
    column[:, :, :5] |= solid[:, :, 5:6]
    grey = f.print(np.where(flat(solid), 1.0, 0.4 * flat(column)))[0]
    g = f.unsupported(grey)[1].reshape(solid.shape, order="F")
    assert g.min() < 0 and np.all(g[:, :, :4] == 0) and np.all(g[:, :, 5:] == 0) and g.max() == 0
    assert f.unsupported(flat(column).astype(float))[0] < 1e-12


def test_a_boss_over_a_required_void_is_reported_not_refused():
    solid, void = floating_boss()
    void[2:5, 2:5, :5] = True                             # a tool's path from below
    f = filter_for(solid.shape, solid=solid, void=void)
    lost = f.lost[False].reshape(solid.shape, order="F")
    assert np.argwhere(lost).tolist() == [[3, 3, 5]]      # the rim is within reach of a neighbour
    assert f.unsupported(np.where(flat(void), 0.0, 1.0))[0] < 1e-12


def test_densities_near_zero_keep_the_derivatives_finite():
    """1e-8 to the 40th power is no number to divide by."""
    x = 10.0 ** RNG.uniform(-12, 0, (6, 6, 8))
    solid, void = floating_boss()
    f = filter_for((6, 6, 8), solid=solid[:6, :6], void=void[:6, :6])
    rho, tape = f.print(np.where(flat(solid[:6, :6]), 1.0, flat(x)))
    for r in (rho, rho * 1e-8, np.zeros(rho.size)):
        assert np.isfinite(f.pull_back(f.unsupported(r)[1] + 1.0, tape)).all()


# -- Process ----------------------------------------------------------------------------

def beam(process=None, material=jig.materials.AL6061_T6, symmetry=None, interfaces=None, **kw):
    """An MBB-like arm: held on the wall at x = 0, loaded at the far top edge."""
    pad = jig.LoadPad("tip", at=(45, 6, 24), normal="+z", size=(6, 12), force=(0, 0, -100.0), thickness=3.0)
    return jig.Part(
        name="arm", domain=jig.Domain((0, 0, 0), (48, 12, 24), 3.0, symmetry=symmetry),
        material=material, interfaces=[jig.BoltHole("wall", at=(0, 6, 12), axis="-x", size="M3", boss=3.0,
                                                    depth=6.0, head_access=False), pad]
        + (interfaces or []),
        objective=jig.Minimize(jig.Compliance()), constraints=[jig.Volume() <= 5000.0],
        process=process or jig.Process(min_feature=4.5), **kw)


LIMITED = jig.Process(min_feature=4.5, build="+z", max_overhang=45.0)


@pytest.mark.parametrize("bad,why", [
    (dict(build="z"), "axis"), (dict(build="+w"), "axis"), (dict(max_overhang=45.0), "build direction"),
    (dict(build="+z", max_overhang=0.0), "between 0 and 90"),
    (dict(build="+z", max_overhang=90.0), "between 0 and 90"),
    (dict(build="+z", max_overhang=float("nan")), "between 0 and 90")])
def test_process_refuses_what_it_cannot_mean(bad, why):
    with pytest.raises(jig.ModelError, match=why):
        jig.Process(**bad)


def test_an_angle_the_voxels_cannot_hold_is_refused():
    with pytest.raises(jig.ModelError, match="45 degrees"):
        jig.generate(beam(jig.Process(build="+z", max_overhang=30.0)), maxiter=1, verbose=False)


def test_the_materials_layers_must_follow_the_build_direction():
    pla = jig.materials.PLA_FFF
    with pytest.raises(jig.ModelError, match="oriented"):
        beam(jig.Process(build="+y"), material=pla)
    part = beam(jig.Process(build="-y"), material=pla.oriented(raster="x", build="y"))
    part.material = pla                                   # changed behind the part's back
    with pytest.raises(jig.ModelError, match="oriented"):
        part.to_study()
    beam(jig.Process(build="+y"))                         # an isotropic material has no layers
    beam(material=pla)                                    # no build direction, nothing to disagree with


def test_process_survives_json_and_old_files():
    p = jig.from_dict(LIMITED.to_dict())
    assert (p.build, p.max_overhang) == ("+z", 45.0)
    old = jig.from_dict({"type": "Process", "min_feature": 2.0, "min_thickness": 1.0})
    assert old.build is None and old.max_overhang is None


# -- generate -----------------------------------------------------------------------------

@pytest.mark.parametrize("symmetry,build", [(None, "+z"), ("y", "-z"), ("y", "+y")])
def test_design_gradient_through_the_whole_chain(symmetry, build):
    part = beam(dataclasses.replace(LIMITED, build=build), symmetry=symmetry)
    an = part.to_study().analysis("numpy")
    dm = DesignMap(part, an.discretization.grid, an.discretization.centers, 4.5)
    z = RNG.uniform(0.3, 0.8, dm.n)
    rho, chain = dm(z, 4.0)
    g = chain(an.run_density(rho).gradients["compliance"])
    for i in RNG.choice(dm.n, 4, replace=False):
        d = np.zeros(dm.n)
        d[i] = 1e-6
        fd = [an.run_density(dm(z + s * d, 4.0)[0], False).responses["compliance"] for s in (1, -1)]
        assert g[i] == pytest.approx((fd[0] - fd[1]) / 2e-6, rel=2e-4, abs=1e-5 * abs(g).max())


@pytest.fixture(scope="module")
def runs():
    """The arm at the same volume: free, printed upright with the limit."""
    kw = dict(maxiter=60, beta_every=12, verbose=False, validate=False)
    free = jig.generate(beam(jig.Process(min_feature=4.5, build="+z")), **kw)
    return free, jig.generate(beam(LIMITED), **kw)


def test_the_limit_takes_the_overhang_out_of_a_generated_arm(runs):
    free, limited = runs
    assert free.print_check.area > 250.0                  # mm^2
    assert limited.print_check.area < 0.45 * free.print_check.area
    # What is left is as small as the voxels, 3 mm: no patch reaches further.
    assert max(p["reach"] for p in limited.print_check.patches) < 3.0
    assert limited.print_check.islands == 0
    assert limited.final.responses["volume"] <= 5000.0 * 1.01
    ratio = limited.final.responses["compliance"] / free.final.responses["compliance"]
    assert 1.0 < ratio < 1.6                              # the price, at equal volume
    rho = limited.rho.reshape(limited.design_map.grid.shape, order="F")
    solid = limited.design_map.solid.reshape(rho.shape, order="F")
    hanging = [v for v in in_mid_air(rho > 0.5) if not solid[tuple(v)]]
    assert hanging == []
    assert limited.history[-1]["unsupported"] < 0.3       # the pad and the boss are held up
    assert "Printed along +z" in limited.report()
    assert limited.to_dict()["print_check"]["area"] == limited.print_check.area


def test_the_build_direction_alone_changes_nothing(runs):
    plain = jig.generate(beam(), maxiter=60, beta_every=12, verbose=False, validate=False)
    assert plain.print_check is None and "print_check" not in plain.to_dict()
    np.testing.assert_array_equal(plain.rho, runs[0].rho)


@pytest.mark.parametrize("optimizer", ["gcmma", "oc"])
def test_every_optimizer_runs_with_the_limit(optimizer):
    r = jig.generate(beam(LIMITED), maxiter=40, beta_every=8, optimizer=optimizer, verbose=False,
                     validate=False)
    assert r.final.responses["volume"] <= 5000.0 * 1.02
    assert r.history[-1]["unsupported"] < 0.4
    assert r.print_check.area < 150.0


def test_the_shape_stage_is_measured_too():
    """It does not know the limit: the result says what overhangs after it."""
    r = jig.generate(beam(LIMITED), maxiter=20, beta_every=5, shape_stage=True, shape_iters=2, shape_voxel=3.0,
                     verbose=False, validate=False)
    want = jig.overhangs(r.shape, "+z", domain=r.part.domain)
    assert r.print_check.to_dict() == want.to_dict()
    assert r.print_check.area != jig.overhangs(r.density_shape, "+z", domain=r.part.domain).area


def test_what_no_design_can_hold_up_is_in_the_report():
    """The pad's tool path from below must stay clear: the pad then hangs."""
    clear = jig.KeepOut("tool", G.box_between((36, -1, -1), (49, 13, 20.9)))
    r = jig.generate(beam(LIMITED, interfaces=[clear]), maxiter=3, verbose=False, validate=False)
    [spot] = r.print_check.unsupportable
    assert spot["interfaces"] == ["tip"] and spot["center"][0] == pytest.approx(45.0, abs=2.0)
    assert spot["area"] == pytest.approx(6 * 12, abs=36)
    assert "no design can hold it up" in r.report()


# -- the surface --------------------------------------------------------------------------------

DOMAIN = jig.Domain((0, 0, 0), (40, 20, 30), 2.0)


def table():
    """A 20 x 20 mm leg under a 40 x 20 mm top, 10 mm thick, 20 mm up."""
    return G.Union([G.box_between((0, 0, 0), (20, 20, 20)), G.box_between((0, 0, 20), (40, 20, 30))])


def test_overhang_of_a_table():
    up = jig.overhangs(table(), "+z", domain=DOMAIN)
    assert up.area == pytest.approx(400.0, rel=0.06) and len(up.patches) == 1
    patch = up.patches[0]
    assert patch["center"] == pytest.approx([30, 10, 20], abs=0.6)
    assert patch["steepest"] == pytest.approx(90.0, abs=0.1) and not patch["island"] and up.islands == 0
    assert patch["reach"] == pytest.approx(10.0, abs=1.0)
    assert up.plate_area == pytest.approx(400.0, rel=0.06)
    down = jig.overhangs(table(), "-z", domain=DOMAIN)
    assert down.area == 0.0 and down.plate_area == pytest.approx(800.0, rel=0.06)


@pytest.mark.parametrize("lean,area", [(40.0, 0.0), (60.0, 1.0)])
def test_the_angle_is_from_the_vertical(lean, area):
    """A wall 20 mm wide and high leaning over by ``lean`` degrees."""
    t = 20 * np.tan(np.radians(lean))
    v = np.array([(x + (t if z else 0), y, z) for z in (0, 20) for y in (0, 20) for x in (0, 10)], float)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    m = TriMesh(v, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]))
    assert m.volume() == pytest.approx(4000.0)
    got = jig.overhangs(m, "+z")
    assert got.area == pytest.approx(area * 20 * 20 / np.cos(np.radians(lean)))
    assert got.plate_area == pytest.approx(200.0)
    assert jig.overhangs(m, "+z", max_overhang=70.0).area == 0.0


def test_a_part_that_starts_in_mid_air_says_so():
    leg = G.box_between((0, 0, 0), (6, 20, 30))
    top = G.box_between((0, 0, 24), (40, 20, 30))
    hook = G.box_between((30, 0, 10), (36, 20, 30))
    got = jig.overhangs(G.Union([leg, top, hook]), "+z", domain=DOMAIN)
    assert got.islands == 1 and sum(p["island"] for p in got.patches) == 1
    assert "STARTS IN MID-AIR" in got.report()
    assert next(p for p in got.patches if p["island"])["center"][2] == pytest.approx(10.0, abs=0.1)
    cone = TriMesh(np.array([[0, 0, 0], [9, 0, 0], [0, 9, 0], [0, 0, 9.0],          # stands on the plate
                             [20, 20, 5], [22, 20, 20], [20, 22, 20], [18, 18, 20.0]]),  # a steep point down
                   np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2],
                             [4, 6, 5], [4, 7, 6], [4, 5, 7], [5, 6, 7]]))
    got = jig.overhangs(cone, "+z")
    assert got.area == 0.0 and got.islands == 1


def test_overhangs_reads_studies_and_refuses_the_rest():
    from bracket import build_study
    study = build_study(voxel=4.0)
    a = jig.overhangs(study, "+z")
    assert a.area > 0 and a.area == jig.overhangs(study.geometry, "+z", domain=study.domain,
                                                  resolution=1.0).area
    with pytest.raises(jig.ModelError, match="domain"):
        jig.overhangs(table(), "+z")
    with pytest.raises(jig.ModelError, match="mesh, a shape"):
        jig.overhangs("bracket.stl", "+z")


# -- which way up -----------------------------------------------------------------------------------

def test_orientations_rank_overhang_and_strength():
    """A bar pulled along x: weakest printed standing up, and a table's
    overhang is least upside down."""
    study = jig.Study(
        geometry=table(), material=jig.materials.PLA_FFF.oriented(raster="x", build="z"),
        domain=DOMAIN, supports=[jig.Fixed(jig.Region("wall", G.box_between((-1, -1, -1), (0.1, 21, 31))))],
        loads=[jig.Force(jig.Region("end", G.box_between((39.9, -1, 19), (41, 21, 31))), (2000.0, 0, 0))],
        objective=jig.Minimize(jig.Mass()),
        constraints=[jig.MaxFailureIndex(name="index", ignore_near_bcs=4.0) <= 0.9])
    before = study.to_dict()
    got = jig.print_orientations(study)
    assert study.to_dict() == before
    by = {r["build"]: r for r in got}
    assert set(by) == set(DIRECTIONS)
    assert by["+x"]["failure_index"] == by["-x"]["failure_index"]
    assert by["+x"]["failure_index"] > 1.2 * by["+z"]["failure_index"]
    assert by["-z"]["overhang"] == 0.0 and by["+z"]["overhang"] > 350.0
    assert by["-z"]["overhang_rank"] == 1 and got[0]["overhang_rank"] == 1
    turned = dataclasses.replace(study, material=study.material.oriented(raster="z", build="x"))
    direct = jig.verify(turned, {}, 2.0)
    assert by["+x"]["failure_index"] == direct.peaks["index"]
    assert "NOT MET" in got.report() or all(r["feasible"] for r in got)
