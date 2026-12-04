"""End-to-end checks on the bracket study: gradients, serialization, optimization."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

import formwork as fw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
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
    clone = fw.from_dict(json.loads(study.to_json()))
    assert clone.content_hash() == study.content_hash()
    a = study.evaluate(gradients=False).responses
    b = clone.evaluate(gradients=False).responses
    for k in a:
        assert a[k] == pytest.approx(b[k], rel=1e-12)


def test_shared_params_stay_shared_after_deserialization(study):
    clone = fw.from_dict(study.to_dict())
    names = [p.name for p in clone.geometry.params()]
    assert len(names) == len(set(names)) == 6


@pytest.mark.parametrize("backend", [
    "numpy",
    pytest.param("jax", marks=pytest.mark.skipif(not fw.JaxBackend.is_available(),
                                                 reason="jax not installed")),
])
def test_optimizer_reduces_mass_and_meets_constraints(backend):
    study = build_study(voxel=8.0)  # fresh: optimize recalibrates stress scales in place
    res = fw.optimize(study, rounds=1, maxiter=15, verbose=False, backend=backend)
    assert res.backend == backend
    assert res.final.responses["mass"] < 0.8 * res.initial.responses["mass"]
    assert res.feasible(tol=0.03)


def test_realized_mesh_is_closed_and_matches_voxel_volume(study):
    vals = study.initial_values()
    mesh = fw.realize(study.geometry, vals, study.domain, resolution=1.0)
    # closed manifold: every edge shared by exactly two faces
    e = np.sort(np.concatenate([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]],
                                mesh.faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    assert np.all(counts == 2)
    fine = fw.verify(study, vals, voxel=2.0).responses["mass"]
    mass_mesh = mesh.volume() * study.material.density * 1e-9
    assert mass_mesh == pytest.approx(fine, rel=0.03)


def test_plots_render(study, tmp_path):
    """Smoke test for viz: the example calls these, and an import break here
    is otherwise only visible as 'skipping plots'."""
    pytest.importorskip("matplotlib")
    from formwork import viz
    res = fw.optimize(build_study(voxel=8.0), rounds=1, maxiter=2, verbose=False)
    for name, fn in [("cmp", viz.render_comparison), ("stress", viz.plot_stress)]:
        fn(res.study, res, tmp_path / f"{name}.png", **({"resolution": 3.0} if name == "cmp" else {}))
    viz.plot_history(res, tmp_path / "hist.png")
    assert all((tmp_path / f).stat().st_size > 1000 for f in ["cmp.png", "stress.png", "hist.png"])
