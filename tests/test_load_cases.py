"""Load cases and remote loads.

Most checks compare a study with several load cases against single-case
studies of each case alone: the cases share one factorization, but their
responses must be exactly those of separate analyses (compliance adds up,
stress takes the worst case)."""

import dataclasses
import json

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.physics.discretize import remote_nodal_forces

from bracket import build_study  # noqa: E402

needs_jax = pytest.mark.skipif(not jig.JaxBackend.is_available(), reason="jax not installed")

DOWN, SIDE = (0.0, 0.0, -100.0), (0.0, 40.0, 0.0)


def cantilever(force, symmetry=None, moment=(0.0, 0.0, 0.0), about=None, monitor=()):
    """A 40 x 10 x 10 mm cantilever bolted to the wall, loaded on a tip pad."""
    return jig.Part(
        name="cantilever",
        domain=jig.Domain((0, 0, 0), (40, 10, 10), voxel=2.5, symmetry=symmetry),
        material=jig.materials.AL6061_T6,
        interfaces=[jig.BoltHole("bolt", at=(0, 5, 5), axis="-x", size="M3", boss=2.0, depth=4.0,
                                 head_access=False),
                    jig.LoadPad("tip", at=(37, 5, 10), normal="+z", size=(6, 6), force=force,
                                thickness=2.5, moment=moment, about=about)],
        objective=jig.Minimize(jig.Compliance()),
        constraints=[jig.Volume() <= 1200.0],
        monitor=list(monitor))


def two_case_monitor():
    return [jig.MaxVonMises(ignore_near_bcs=2.5), jig.MaxVonMises(ignore_near_bcs=2.5, case="side"),
            jig.Compliance(case="down"),
            jig.Displacement(jig.Region("tip_face", G.box_between((34, 2, 9.5), (40, 8, 10.5))),
                             direction=(0, 0, -1), case="down", name="sag"),
            jig.Displacement(jig.Region("tip_face", G.box_between((34, 2, 9.5), (40, 8, 10.5))),
                             direction=(0, 1, 0), case="side", name="sway_out_there",
                             point=(60.0, 5.0, 20.0))]


def generic_rho(study):
    n = study.analysis().discretization.grid.n_elements
    return np.random.default_rng(7).uniform(0.2, 1.0, n)


# -- remote loads ------------------------------------------------------------------

def test_remote_nodal_forces_reproduce_force_and_moment():
    pts = np.random.default_rng(0).uniform(-5, 5, (40, 3))
    point, F, M = np.array([20.0, -3.0, 7.0]), np.array([10.0, -40.0, 25.0]), np.array([300.0, -50.0, 120.0])
    f = remote_nodal_forces(pts, point, F, M)
    np.testing.assert_allclose(f.sum(0), F, rtol=1e-12)
    np.testing.assert_allclose(np.cross(pts - point, f).sum(0), M, rtol=1e-10)


def test_remote_load_without_moment_at_the_centroid_is_an_even_spread():
    pts = np.random.default_rng(1).uniform(-5, 5, (12, 3))
    f = remote_nodal_forces(pts, pts.mean(0), (1.0, 2.0, 3.0), (0.0, 0.0, 0.0))
    np.testing.assert_allclose(f, np.tile([1 / 12, 2 / 12, 3 / 12], (12, 1)), rtol=1e-12)


def test_nodes_on_a_line_cannot_carry_a_moment_about_it():
    pts = np.stack([np.linspace(0, 10, 6), np.zeros(6), np.zeros(6)], 1)
    remote_nodal_forces(pts, (5, 0, 0), (0, 0, -1), (0, 30, 0))     # bending about y: fine
    with pytest.raises(ValueError, match="cannot carry a moment"):
        remote_nodal_forces(pts, (5, 0, 0), (0, 0, -1), (30, 0, 0))  # torsion about the line
    # A force along the line, applied at a point on it, has no moment: only
    # round-off in the moment arm, which must not count as one.
    line = np.stack([np.linspace(0.1, 0.7, 7), np.linspace(0.2, 1.4, 7), np.linspace(0.3, 2.1, 7)], 1)
    f = remote_nodal_forces(line, line[2] * 1.3, line[1] * 3.7, (0.0, 0.0, 0.0))
    np.testing.assert_allclose(f, np.tile(line[1] * 3.7 / 7, (7, 1)), rtol=1e-12)


def test_offset_load_on_a_pad_balances_about_its_point():
    """The load vector of an offset pad load has the declared resultant and
    moment about ``about`` (no symmetry: every node is in the model)."""
    about, F, M = (45.0, 5.0, 14.0), (0.0, 30.0, -100.0), (50.0, 200.0, -80.0)
    d = cantilever(F, moment=M, about=about).to_study().analysis().discretization
    f = d.F[0].reshape(-1, 3)
    np.testing.assert_allclose(f.sum(0), F, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(np.cross(d.nodes - np.array(about), f).sum(0), M, rtol=1e-9, atol=1e-7)


def test_half_model_of_a_symmetric_offset_load_matches_the_full_model():
    """A force in the plane of symmetry with a moment about its normal is
    mirror-symmetric: the half model gives the full model's compliance."""
    kw = dict(force=(20.0, 0.0, -100.0), moment=(0.0, 300.0, 0.0), about=(45.0, 5.0, 14.0))
    rho_full = cantilever(**kw).to_study()
    full = rho_full.analysis().run_density(np.ones(rho_full.analysis().discretization.grid.n_elements))
    half_study = cantilever(symmetry="y", **kw).to_study()
    half = half_study.analysis().run_density(np.ones(half_study.analysis().discretization.grid.n_elements))
    assert half.responses["compliance"] == pytest.approx(full.responses["compliance"], rel=1e-9)


@pytest.mark.parametrize("symmetry", [None, "y"])
def test_point_displacement_follows_a_rigid_motion_of_its_region(symmetry):
    """``Displacement(point=...)`` reads a point tied to the region: under a
    rigid motion of the region it is exactly that point's motion.  With
    symmetry the motion is mirror-symmetric (no y translation, rotation
    about y only), and the point on the plane."""
    d = cantilever(DOWN, symmetry=symmetry).to_study().analysis().discretization
    region = jig.Region("tip_face", G.box_between((34, 2, 9.5), (40, 8, 10.5)))
    t, theta, x0 = np.array([0.03, 0.0, -0.05]), np.array([0.0, 2e-3, 0.0]), np.array([20.0, 5.0, 5.0])
    if symmetry is None:
        t[1], theta[[0, 2]] = 0.02, (1e-3, -3e-3)
    u = (t + np.cross(theta, d.nodes - x0)).ravel()
    point = np.array([60.0, 5.0, 20.0])
    for direction in np.eye(3):
        l = d.mean_displacement_vector(region, direction, point)
        expected = direction @ (t + np.cross(theta, point - x0))
        assert l @ u == pytest.approx(expected, rel=1e-10, abs=1e-12)


def test_point_displacement_on_the_half_model_matches_the_full_model():
    tip = jig.Region("tip_face", G.box_between((34, 2, 9.5), (40, 8, 10.5)))
    out = [jig.Displacement(tip, (0, 0, -1), name="drop", point=(60.0, 5.0, 20.0)),
           jig.Displacement(tip, (1, 0, 0), name="slide", point=(60.0, 5.0, 20.0))]
    kw = dict(force=(20.0, 0.0, -100.0), moment=(0.0, 300.0, 0.0), about=(45.0, 5.0, 14.0), monitor=out)
    evs = []
    for symmetry in (None, "y"):
        an = cantilever(symmetry=symmetry, **kw).to_study().analysis()
        evs.append(an.run_density(np.ones(an.discretization.grid.n_elements)).responses)
    for k in ("drop", "slide"):
        assert evs[1][k] == pytest.approx(evs[0][k], rel=1e-9)


def test_symmetry_refuses_a_moment_that_is_not_mirror_symmetric():
    part = cantilever(DOWN, symmetry="y", moment=(300.0, 0.0, 0.0))   # twists about x
    with pytest.raises(ValueError, match="mirror-symmetric"):
        part.to_study().analysis()


# -- load cases ----------------------------------------------------------------------

def test_one_named_case_is_the_same_as_no_case():
    rho = generic_rho(cantilever(DOWN).to_study())
    a = cantilever(DOWN).to_study().analysis().run_density(rho)
    b = cantilever({"down": DOWN}).to_study().analysis().run_density(rho)
    assert a.responses == b.responses
    for k in a.gradients:
        np.testing.assert_array_equal(a.gradients[k], b.gradients[k])


@pytest.mark.parametrize("path", ["density", "shape"])
def test_cases_respond_like_separate_analyses(path):
    both = cantilever({"down": DOWN, "side": SIDE}, monitor=two_case_monitor()).to_study()
    down = cantilever({"down": DOWN}, monitor=[jig.MaxVonMises(ignore_near_bcs=2.5)]).to_study()
    side = cantilever({"side": SIDE}, monitor=[jig.MaxVonMises(ignore_near_bcs=2.5)]).to_study()
    rho = generic_rho(both)

    def run(study):
        an = study.analysis()
        return an.run_density(rho) if path == "density" else an.run()
    b, d, s = run(both), run(down), run(side)
    assert b.responses["compliance"] == pytest.approx(d.responses["compliance"] + s.responses["compliance"],
                                                      rel=1e-12)
    if path == "density":   # the cantilever's shape has no design parameters
        np.testing.assert_allclose(b.gradients["compliance"],
                                   d.gradients["compliance"] + s.gradients["compliance"],
                                   rtol=1e-8, atol=1e-10 * np.abs(b.gradients["compliance"]).max())
    assert b.responses["compliance[down]"] == pytest.approx(d.responses["compliance"], rel=1e-12)
    worst = max(d.peaks["max_von_mises"], s.peaks["max_von_mises"])
    assert b.peaks["max_von_mises"] == pytest.approx(worst, rel=1e-12)
    assert b.peaks["max_von_mises[side]"] == pytest.approx(s.peaks["max_von_mises"], rel=1e-12)
    np.testing.assert_allclose(b.fields["von_mises"],
                               np.maximum(d.fields["von_mises"], s.fields["von_mises"]), rtol=1e-9)


@pytest.mark.parametrize("beta", [1.0, 4.0])
def test_density_gradients_of_every_case_response_match_finite_differences(beta):
    from jig.topology import DesignMap
    part = cantilever({"down": DOWN, "side": SIDE}, monitor=two_case_monitor())
    an = part.to_study().analysis("numpy")
    dm = DesignMap(part, an.discretization.grid, an.discretization.centers, 4.0)
    z = np.random.default_rng(3).uniform(0.3, 0.8, dm.n)
    rho, chain = dm(z, beta)
    ev = an.run_density(rho)
    for label in ["compliance", "compliance[down]", "max_von_mises", "max_von_mises[side]", "sag",
                  "sway_out_there"]:
        g = chain(ev.gradients[label])
        for i in np.random.default_rng(4).choice(dm.n, 4, replace=False):
            zp, zm = z.copy(), z.copy()
            zp[i] += 1e-6
            zm[i] -= 1e-6
            fp = an.run_density(dm(zp, beta)[0], False).responses[label]
            fm = an.run_density(dm(zm, beta)[0], False).responses[label]
            assert g[i] == pytest.approx((fp - fm) / 2e-6, rel=1e-4, abs=1e-6 * abs(g).max()), label


def two_case_bracket():
    """The example bracket on a full model, loaded down at the tip in one
    case and sideways with a twist, through a pin above the tip, in another."""
    s = build_study(voxel=8.0)
    tip = s.loads[0].region
    side = jig.RemoteLoad(tip, point=(115.0, 20.0, 95.0), force=(0, 400, 0), moment=(0, 0, 2000),
                          case="side")
    return dataclasses.replace(
        s, domain=dataclasses.replace(s.domain, symmetry=None),
        loads=[jig.Force(tip, (0, 0, -3000), case="down"), side],
        constraints=[jig.MaxVonMises(ignore_near_bcs=10 / 3) <= 200.0,
                     jig.Displacement(tip, (0, 0, -1), case="down", name="sag") <= 0.6,
                     jig.Displacement(tip, (0, 1, 0), case="side", name="sway") <= 0.6,
                     jig.Displacement(tip, (0, 1, 0), case="side", name="pin_sway",
                                      point=(115.0, 20.0, 95.0)) <= 1.0],
        monitor=[jig.Compliance(), jig.MaxVonMises(ignore_near_bcs=10 / 3, case="side")])


def test_shape_gradients_with_two_cases_match_finite_differences():
    """At a generic design (see test_study.py for why)."""
    study = two_case_bracket()
    an = study.analysis()
    vals = {p.name: p.value + 0.0137 * (p.bounds[1] - p.bounds[0]) for p in study.design_params()}
    ev = an.run(vals)
    for i, p in enumerate(study.design_params()):
        h = 1e-4 * (p.bounds[1] - p.bounds[0])
        vp, vm = dict(ev.values), dict(ev.values)
        vp[p.name] += h
        vm[p.name] -= h
        rp, rm = an.run(vp, False).responses, an.run(vm, False).responses
        for lab, g in ev.gradients.items():
            fd = (rp[lab] - rm[lab]) / (2 * h)
            assert g[i] == pytest.approx(fd, rel=2e-3, abs=1e-9 * abs(ev.responses[lab])), (lab, p.name)


@needs_jax
@pytest.mark.parametrize("solver", ["direct", "cg"])
def test_jax_matches_numpy_with_two_cases(solver):
    study = two_case_bracket()
    a = study.evaluate(backend="numpy")
    b = study.evaluate(backend=jig.JaxBackend(solver=solver))
    for k, v in a.responses.items():
        assert b.responses[k] == pytest.approx(v, rel=1e-8), k
        np.testing.assert_allclose(b.gradients[k], a.gradients[k], rtol=1e-6,
                                   atol=1e-9 * np.abs(a.gradients[k]).max())
        if k in a.peaks:
            assert b.peaks[k] == pytest.approx(a.peaks[k], rel=1e-8), k
    np.testing.assert_allclose(b.fields["von_mises"], a.fields["von_mises"], rtol=1e-7)
    part = cantilever({"down": DOWN, "side": SIDE}, monitor=two_case_monitor()).to_study()
    rho = generic_rho(part)
    a, b = part.analysis("numpy").run_density(rho), part.analysis(jig.JaxBackend(solver=solver)).run_density(rho)
    for k, v in a.responses.items():
        assert b.responses[k] == pytest.approx(v, rel=1e-8), k
        np.testing.assert_allclose(b.gradients[k], a.gradients[k], rtol=1e-6,
                                   atol=1e-9 * np.abs(a.gradients[k]).max())


# -- declarations and refusals ----------------------------------------------------------

def test_case_labels():
    assert jig.Compliance().label == "compliance"
    assert jig.Compliance(case="side").label == "compliance[side]"
    assert jig.MaxVonMises(case="side").label == "max_von_mises[side]"
    assert jig.MaxFailureIndex(case="side").label == "max_failure_index[side]"
    assert jig.MaxVonMises(case="side", name="s").label == "s"
    tip = jig.Region("tip", G.Box((0, 0, 0), (1, 1, 1)))
    assert jig.Displacement(tip, case="side").label == "displacement[tip][side]"


def test_mixing_named_and_unnamed_loads_is_refused():
    study = cantilever(DOWN).to_study()
    study.loads.append(jig.Force(study.loads[0].region, SIDE, case="side"))
    with pytest.raises(ValueError, match="no load case"):
        study.analysis()


def test_displacement_must_name_its_case_when_there_are_several():
    tip = jig.Region("tip_face", G.box_between((34, 2, 9.5), (40, 8, 10.5)))
    part = cantilever({"down": DOWN, "side": SIDE}, monitor=[jig.Displacement(tip)])
    with pytest.raises(ValueError, match="give case="):
        part.to_study().analysis()


def test_unknown_case_is_refused():
    part = cantilever({"down": DOWN}, monitor=[jig.MaxVonMises(case="sdie")])
    with pytest.raises(ValueError, match="'sdie'"):
        part.to_study().analysis()


def test_symmetry_names_the_case_that_is_not_symmetric():
    part = cantilever({"down": DOWN, "side": SIDE}, symmetry="y")
    with pytest.raises(ValueError, match="case 'side'"):
        part.to_study().analysis()


def test_pad_force_and_moment_must_be_given_the_same_way():
    with pytest.raises(ValueError, match="both per case"):
        cantilever({"down": DOWN}, moment=(0.0, 10.0, 0.0))


def test_pad_with_cases_and_a_moment_round_trips_through_json():
    part = cantilever({"down": DOWN, "side": SIDE}, moment={"twist": (0.0, 0.0, 500.0)},
                      about=(40.0, 5.0, 15.0), monitor=two_case_monitor()[:3])
    loads = part.to_study().loads
    assert [(type(ld).__name__, ld.case) for ld in loads] == [
        ("RemoteLoad", "down"), ("RemoteLoad", "side"), ("RemoteLoad", "twist")]
    clone = jig.from_dict(json.loads(part.to_json()))
    assert clone.content_hash() == part.content_hash()
    assert clone.interfaces[1].force == part.interfaces[1].force
    assert clone.to_study().analysis().discretization.cases == ["down", "side", "twist"]


def test_motor_mount_example_builds_and_analyses():
    """examples/motor_mount: four cases on a remote load at the motor's centre
    of mass, the motor's movement read there, and every case monitored."""
    from motor_mount import FORCES, build_part
    an = build_part(voxel=10.0, monitor_all=True).to_study().analysis()
    assert an.discretization.cases == list(FORCES)
    ev = an.run_density(np.ones(an.discretization.grid.n_elements), gradients=False)
    for c in FORCES:
        assert ev.responses[f"max_von_mises[{c}]"] > 0
    assert all(ev.responses[f"motor_move[{c}]"] > 0 for c in ("vertical", "fore_aft", "lateral"))
    vertical = build_part(voxel=10.0, cases=("vertical",)).to_study()
    assert vertical.analysis().discretization.cases == ["vertical"]


# -- batched adjoint solves --------------------------------------------------------------

@pytest.mark.parametrize("backend", ["numpy", pytest.param("jax", marks=needs_jax)])
def test_every_adjoint_is_solved_in_one_call(backend, monkeypatch):
    """Two load cases and six responses: one solve for the cases, then one
    for every response's adjoints together; without gradients, none."""
    from jig.physics.fem import LinearElastic
    part = cantilever({"down": DOWN, "side": SIDE}, monitor=two_case_monitor()).to_study()
    an = part.analysis(backend if backend == "numpy" else jig.JaxBackend())
    rho = generic_rho(part)
    an.run_density(rho)   # compiles, for JAX
    shapes = []
    solve_rhs = LinearElastic.solve_rhs
    monkeypatch.setattr(LinearElastic, "solve_rhs",
                        lambda self, rhs: shapes.append(np.shape(rhs)) or solve_rhs(self, rhs))
    an.run_density(rho)
    assert len(shapes) == 2, shapes
    assert shapes[0] == (2, an.discretization.ndof)
    if backend == "numpy":
        shapes.clear()
        an.run_density(rho, gradients=False)
        assert len(shapes) == 1, shapes


def test_state_partials_come_back_with_an_explicit_one():
    """A response that depends on the displacement and directly on a field:
    the batched adjoint gives ``explicit - lam . (dK/d scale) u`` with
    K lam = dR/du, and leaves the explicit partial of ``vol`` alone."""
    part = cantilever({"down": DOWN, "side": SIDE}).to_study()
    an = part.analysis("numpy")
    an.run_density(generic_rho(part))
    fem, u = an.fem, an.states["displacement"]
    rhs = np.random.default_rng(8).standard_normal((2, fem.ndof))
    second = np.stack([np.zeros(fem.ndof), rhs[1]])
    explicit = np.random.default_rng(9).standard_normal((fem.grid.n_elements, 1))
    d_vol = np.ones(fem.grid.n_elements)
    got = an._pull_back({"a": (1.0, {"displacement": rhs, "scale": explicit, "vol": d_vol}, None),
                         "b": (2.0, {"displacement": second}, None)})
    lam = np.stack([fem.solve_rhs(r) for r in rhs])
    for want, have in [(explicit - fem.contract(lam, u), got["a"][1]["scale"]),
                       (-fem.contract(lam[1], u[1]), got["b"][1]["scale"])]:
        np.testing.assert_allclose(have, want, rtol=1e-9, atol=1e-12 * np.abs(want).max())
    assert got["a"][1]["vol"] is d_vol and "displacement" not in got["a"][1]
