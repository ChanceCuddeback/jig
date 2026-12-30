"""End-to-end checks on the bracket study: gradients, serialization, optimization."""

import json

import numpy as np
import pytest

import jig
from jig import geometry as G

from bracket import build_study  # noqa: E402


@pytest.fixture(scope="module")
def study():
    return build_study(voxel=8.0)


def test_every_response_gradient_matches_finite_differences(study):
    """At a generic design.  At round-number values the geometry lines up
    with the grid, and some sub-cell points sit exactly on a medial surface
    of the SDF (equidistant from two faces), where the SDF itself has a kink:
    the gradient there is a valid one-sided derivative, a central difference
    averages the two sides, and they differ by up to about 1%."""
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


def test_study_round_trips_through_json(study):
    clone = jig.from_dict(json.loads(study.to_json()))
    assert clone.content_hash() == study.content_hash()
    a = study.evaluate(gradients=False).responses
    b = clone.evaluate(gradients=False).responses
    for k in a:
        assert a[k] == pytest.approx(b[k], rel=1e-12)


def test_shared_params_stay_shared_after_deserialization(study):
    clone = jig.from_dict(study.to_dict())
    names = [p.name for p in clone.geometry.params()]
    assert len(names) == len(set(names)) == 6


@pytest.mark.parametrize("backend", [
    "numpy",
    pytest.param("jax", marks=pytest.mark.skipif(not jig.JaxBackend.is_available(),
                                                 reason="jax not installed")),
])
def test_optimizer_reduces_mass_and_meets_constraints(backend):
    study = build_study(voxel=8.0)  # fresh: optimize recalibrates stress scales in place
    res = jig.optimize(study, rounds=1, maxiter=15, verbose=False, backend=backend)
    assert res.backend == backend
    assert res.final.responses["mass"] < 0.8 * res.initial.responses["mass"]
    assert res.feasible(tol=0.03)


def test_a_violating_check_tightens_the_target_by_its_ratio():
    """``optimize(check_voxel=...)``: a constraint the finer grid reads over
    its limit is re-aimed at model x limit / check for the next pass, and the
    report judges the design on the check grid."""
    study = build_study(voxel=8.0)
    study.constraints[0].limit = 60.0     # tight, so the 4 mm check reads it over
    res = jig.optimize(study, rounds=1, maxiter=8, check_voxel=4.0, check_rounds=1, verbose=False)
    first = res.checks[0]
    lab = study.constraints[0].response.label
    assert first["check"][lab] > 60.0 * 1.02, "test needs a violated first check"
    assert len(res.checks) == 2
    assert res.checks[1]["targets"][0] == pytest.approx(first["model"][lab] * 60.0 / first["check"][lab])
    assert res.checked == res.checks[res.chosen_round]["check"]
    assert "check grid" in res.report()
    assert res.feasible() == res.checks[res.chosen_round]["feasible"]


def test_realized_mesh_is_closed_and_matches_voxel_volume(study):
    vals = study.initial_values()
    mesh = jig.realize(study.geometry, vals, study.domain, resolution=1.0)
    # closed manifold: every edge shared by exactly two faces
    e = np.sort(np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]],
                                mesh.faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    assert np.all(counts == 2)
    fine = jig.verify(study, vals, voxel=10 / 3).responses["mass"]
    mass_mesh = mesh.volume() * study.material.density * 1e-9
    # The mesh chamfers and the fill is coarse at 3.3 mm; blends no longer read light.
    assert mass_mesh == pytest.approx(fine, rel=0.04)


def test_plots_render(study, tmp_path):
    """Smoke test for viz: the example calls these, and an import break here
    is otherwise only visible as 'skipping plots'."""
    pytest.importorskip("matplotlib")
    from jig import viz
    res = jig.optimize(build_study(voxel=8.0), rounds=1, maxiter=2, verbose=False)
    for name, fn in [("cmp", viz.render_comparison), ("stress", viz.plot_stress)]:
        fn(res.study, res, tmp_path / f"{name}.png", **({"resolution": 3.0} if name == "cmp" else {}))
    viz.plot_history(res, tmp_path / "hist.png")
    assert all((tmp_path / f).stat().st_size > 1000 for f in ["cmp.png", "stress.png", "hist.png"])


def test_a_stress_region_with_no_material_yet_does_not_crash_the_next_round():
    """A stress limit over a place the arm has not reached reads a peak of 0;
    calibrating to it made the scale 0, and the next round divided by it."""
    t = jig.Param("t", 4.0, (4.0, 14.0))
    root = jig.Region("root", G.box_between((-1, -1, -1), (0.1, 11, 16)))
    tip = jig.Region("tip", G.box_between((39, -1, -1), (41, 11, 1)))
    s = jig.Study(geometry=G.box_between((0, 0, 0), (40, 10, t)), material=jig.materials.AL6061_T6,
                  domain=jig.Domain((0, 0, 0), (40, 10, 15), 2.5), supports=[jig.Fixed(root)],
                  loads=[jig.Force(tip, (0, 0, -200.0))], objective=jig.Minimize(jig.Mass()),
                  constraints=[jig.MaxVonMises(within=G.box_between((0, 0, 10), (40, 10, 15))) <= 100.0])
    r = jig.optimize(s, rounds=2, maxiter=3, verbose=False)
    assert r.final.responses["max_von_mises"] == 0.0 and r.feasible()


def test_the_comparison_plot_shows_each_limits_direction(study, tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from jig import viz
    s = build_study(voxel=8.0)
    s.constraints.append(jig.Volume() >= 10.0)
    res = jig.optimize(s, rounds=1, maxiter=1, verbose=False)
    monkeypatch.setattr(viz.plt, "close", lambda fig: titles.extend(a.get_title() for a in fig.axes))
    titles = []
    viz.render_comparison(s, res, tmp_path / "cmp.png", resolution=5.0)
    assert all("(>= 10)" in t and "(<= 0.6)" in t for t in titles) and titles


def test_a_verdict_names_what_no_model_looked_at():
    """Buckling above all: a column can pass its stress limit at twice its
    buckling load.  Heat alone passes no judgement on strength."""
    from test_events import heat_part
    res = jig.optimize(build_study(voxel=8.0), rounds=1, maxiter=1, backend="numpy", verbose=False)
    assert "[NOT CHECKED] buckling, fatigue, vibration" in res.report()
    assert res.to_dict()["not_modelled"] == ["buckling", "fatigue", "vibration"]
    hot = jig.generate(heat_part(), maxiter=2, backend="numpy", verbose=False, validate=False)
    assert "buckling" not in hot.report() and hot.to_dict()["not_modelled"] == []
