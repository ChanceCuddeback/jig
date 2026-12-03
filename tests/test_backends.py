"""Backend interface: registry, and agreement between analysis backends."""

import sys
from pathlib import Path

import numpy as np
import pytest

import formwork as fw
from formwork.backends import Realized

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from bracket import build_study  # noqa: E402

needs_jax = pytest.mark.skipif(not fw.JaxBackend.is_available(), reason="jax not installed")


@pytest.fixture(scope="module")
def study():
    return build_study(voxel=8.0)


@pytest.fixture(scope="module")
def reference(study):
    return study.evaluate(backend="numpy")


def test_registry_lists_builtin_backends():
    av = fw.available_backends()
    assert av["analysis"]["numpy"] and av["realization"]["mesh"]
    assert {"jax"} <= set(av["analysis"]) and {"picogk"} <= set(av["realization"])


def test_unknown_backend_is_a_clear_error(study):
    with pytest.raises(KeyError, match="known"):
        study.analysis("nope")


def test_backend_accepts_name_options_or_instance():
    assert isinstance(fw.get_analysis_backend("numpy"), fw.NumpyBackend)
    be = fw.NumpyBackend()
    assert fw.get_analysis_backend(be) is be


@needs_jax
@pytest.mark.parametrize("solver", ["direct", "cg"])
def test_jax_matches_numpy_values_and_gradients(study, reference, solver):
    ev = study.evaluate(backend=fw.JaxBackend(solver=solver))
    assert ev.design == reference.design
    for k, v in reference.responses.items():
        assert ev.responses[k] == pytest.approx(v, rel=1e-9), k
        np.testing.assert_allclose(ev.gradients[k], reference.gradients[k],
                                   rtol=1e-7, atol=1e-9 * np.abs(reference.gradients[k]).max())
    for k, v in reference.peaks.items():
        assert ev.peaks[k] == pytest.approx(v, rel=1e-9)
    np.testing.assert_allclose(ev.rho, reference.rho, rtol=1e-12, atol=1e-14)


@needs_jax
def test_jax_without_gradients_matches(study, reference):
    ev = study.evaluate(gradients=False, backend="jax")
    assert ev.design == []
    for k, v in reference.responses.items():
        assert ev.responses[k] == pytest.approx(v, rel=1e-9)


@needs_jax
def test_jax_reads_stress_scale_at_run_time(study):
    """calibrate_stress mutates MaxVonMises.scale; a jitted analysis must not
    have baked the old value in."""
    an = study.analysis("jax")
    r = next(r for r in study.responses() if isinstance(r, fw.MaxVonMises))
    old = r.scale
    try:
        a = an.run(gradients=False).responses[r.label]
        r.scale = 2.0 * old
        b = an.run(gradients=False).responses[r.label]
    finally:
        r.scale = old
    assert b == pytest.approx(2.0 * a, rel=1e-12)


@needs_jax
def test_verify_can_cross_check_on_another_backend(study):
    vals = study.initial_values()
    a = fw.verify(study, vals, voxel=8.0, backend="numpy").responses
    b = fw.verify(study, vals, voxel=8.0, backend="jax").responses
    for k in a:
        assert b[k] == pytest.approx(a[k], rel=1e-9)


def test_realization_backends_return_parts(study, tmp_path):
    mesh = fw.realize(study.geometry, study.initial_values(), study.domain,
                      backend="mesh", resolution=2.0)
    assert isinstance(mesh, Realized)
    assert mesh.save_stl(tmp_path / "a.stl").stat().st_size > 84


@pytest.mark.skipif(fw.available_backends()["realization"]["picogk"], reason="picopie installed")
def test_missing_optional_backend_says_how_to_install(study):
    with pytest.raises(ImportError, match="uv sync --extra picogk"):
        fw.realize(study.geometry, study.initial_values(), study.domain, backend="picogk")
