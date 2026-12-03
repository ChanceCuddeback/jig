"""Generative design: interfaces, MMA, filter/projection chain, end to end."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import formwork as fw
from formwork import geometry as G
from formwork.mma import MMA
from formwork.topology import DesignMap, density_filter, project

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from bracket_generative import build_part  # noqa: E402

needs_jax = pytest.mark.skipif(not fw.JaxBackend.is_available(), reason="jax not installed")


def small_part(symmetry=None, **kw):
    """A 40 x 10 x 10 mm cantilever: one bolt on the wall, a load at the tip."""
    return fw.Part(
        name="small",
        domain=fw.Domain((0, 0, 0), (40, 10, 10), voxel=2.5, symmetry=symmetry),
        material=fw.materials.AL6061_T6,
        interfaces=[fw.BoltHole("bolt", at=(0, 5, 5), axis="-x", size="M3", boss=2.0, depth=4.0,
                                head_access=False),  # would bore down the whole beam
                    fw.LoadPad("tip", at=(37, 5, 10), normal="+z", size=(6, 6),
                               force=(0, 0, -100), thickness=2.5)],
        objective=fw.Minimize(fw.Compliance()),
        constraints=[fw.Volume() <= 1200.0],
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
    g = fw.physics.VoxelGrid.covering((0, 0, 0), (20, 10, 10), 2.0)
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


@pytest.mark.parametrize("beta", [1.0, 4.0])
def test_design_gradient_matches_finite_differences(beta):
    part = small_part()
    an = part.to_study().analysis("numpy")
    dm = DesignMap(part, an.discretization.grid, an.discretization.centers, 4.0)
    z = np.random.default_rng(3).uniform(0.3, 0.8, dm.n)
    rho, chain = dm(z, beta)
    g = chain(an.run_density(rho).gradients["compliance"])
    for i in np.random.default_rng(4).choice(dm.n, 4, replace=False):
        zp, zm = z.copy(), z.copy()
        zp[i] += 1e-6
        zm[i] -= 1e-6
        fp = an.run_density(dm(zp, beta)[0], False).responses["compliance"]
        fm = an.run_density(dm(zm, beta)[0], False).responses["compliance"]
        assert g[i] == pytest.approx((fp - fm) / 2e-6, rel=1e-4)


@needs_jax
def test_run_density_agrees_across_backends():
    study = small_part(monitor=[fw.MaxVonMises(), fw.Mass()]).to_study()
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
    b = fw.BoltHole("b", at=(0, 20, 12), axis="-x", size="M6", boss=4.0, depth=8.0)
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
    assert d.F[2::3].sum() == pytest.approx(-3000.0 / 2)
    # two of the four bolts are on the mirrored side: skipped, not an error
    assert d.fixed.size > 0


def test_load_wholly_on_one_side_of_the_plane_is_carried_in_full():
    part = small_part(symmetry="y")
    part.interfaces[1] = fw.LoadPad("tip", at=(37, 8, 10), normal="+z", size=(6, 3),
                                    force=(0, 0, -100), thickness=2.5)
    d = part.to_study().analysis().discretization
    assert d.F[2::3].sum() == pytest.approx(-100.0)


def test_thin_region_snaps_to_nearest_node_layer():
    part = small_part()
    part.domain.voxel = 3.0                        # no node layer at z = 10
    d = part.to_study().analysis().discretization
    assert d.F[2::3].sum() == pytest.approx(-100.0)


def test_part_round_trips_through_json():
    part = build_part(voxel=5.0)
    clone = fw.from_dict(json.loads(part.to_json()))
    assert clone.content_hash() == part.content_hash()


# -- end to end -----------------------------------------------------------------------

def test_generate_finds_a_stiff_layout_within_budget(tmp_path):
    part = small_part()
    res = fw.generate(part, maxiter=120, beta_every=20, verbose=False)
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
    mesh = fw.realize(res.shape, {}, part.domain, resolution=1.0)
    e = np.sort(np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]]), 1)
    assert np.all(np.unique(e, axis=0, return_counts=True)[1] == 2)
    # the shape keeps the optimized amount of material, and is about as stiff
    check = res.check(voxel=1.25)
    assert check.responses["volume"] == pytest.approx(res.final.responses["volume"], rel=0.05)
    assert check.responses["compliance"] < 2.0 * res.final.responses["compliance"]
    # the generated shape saves and reloads exactly
    loaded = fw.load(res.shape.save(tmp_path / "shape.json"))
    assert loaded.content_hash() == res.shape.content_hash()
    pts = np.random.default_rng(5).uniform((-2, -2, -2), (42, 12, 12), (500, 3))
    np.testing.assert_array_equal(loaded.evaluate(pts), res.shape.evaluate(pts))
