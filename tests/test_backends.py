"""Backend interface: registry, and agreement between analysis backends."""


import numpy as np
import pytest

import jig
from jig.backends import Realized

from bracket import build_study  # noqa: E402

needs_jax = pytest.mark.skipif(not jig.JaxBackend.is_available(), reason="jax not installed")


@pytest.fixture(scope="module")
def study():
    return build_study(voxel=8.0)


@pytest.fixture(scope="module")
def reference(study):
    return study.evaluate(backend="numpy")


def test_registry_lists_builtin_backends():
    av = jig.available_backends()
    assert av["analysis"]["numpy"] and av["realization"]["mesh"]
    assert {"jax"} <= set(av["analysis"]) and {"picogk"} <= set(av["realization"])


def test_unknown_backend_is_a_clear_error(study):
    with pytest.raises(jig.ModelError, match="known"):
        study.analysis("nope")


@pytest.mark.parametrize("pardiso, jax, expected", [
    (True, True, "numpy"), (True, False, "numpy"), (False, True, "jax-cg"), (False, False, "numpy")])
def test_auto_prefers_pardiso_then_jax_cg_then_numpy(monkeypatch, pardiso, jax, expected):
    from jig.physics import sparse
    if expected == "jax-cg" and not jig.JaxBackend.is_available():
        pytest.skip("jax not installed")
    monkeypatch.delenv("JIG_BACKEND", raising=False)
    monkeypatch.setattr(sparse, "pardiso_available", lambda: pardiso)
    monkeypatch.setattr(jig.JaxBackend, "is_available", classmethod(lambda cls: jax))
    assert jig.default_analysis_backend() == expected
    be = jig.get_analysis_backend()
    if expected == "jax-cg":
        assert isinstance(be, jig.JaxBackend) and be.solver == "cg"
    else:
        assert isinstance(be, jig.NumpyBackend)


def test_jig_backend_env_overrides_auto(monkeypatch):
    monkeypatch.setenv("JIG_BACKEND", "numpy")
    assert isinstance(jig.get_analysis_backend(), jig.NumpyBackend)
    assert isinstance(jig.get_analysis_backend(None), jig.NumpyBackend)


@needs_jax
def test_jax_cg_preset_takes_extra_options():
    be = jig.get_analysis_backend("jax-cg", tol=1e-8)
    assert isinstance(be, jig.JaxBackend) and be.solver == "cg" and be.tol == 1e-8


def test_backend_accepts_name_options_or_instance():
    assert isinstance(jig.get_analysis_backend("numpy"), jig.NumpyBackend)
    be = jig.NumpyBackend()
    assert jig.get_analysis_backend(be) is be


@needs_jax
@pytest.mark.parametrize("solver", ["direct", "cg"])
def test_jax_matches_numpy_values_and_gradients(study, reference, solver):
    ev = study.evaluate(backend=jig.JaxBackend(solver=solver))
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
    """calibrate_stress changes Analysis.stress_scales; a jitted analysis must
    not have baked the old value in."""
    an = study.analysis("jax")
    label = next(r.label for r in study.responses() if isinstance(r, jig.MaxVonMises))
    a = an.run(gradients=False).responses[label]
    an.stress_scales[label] *= 2.0
    b = an.run(gradients=False).responses[label]
    assert b == pytest.approx(2.0 * a, rel=1e-12)


def test_optimizing_does_not_change_the_study(study):
    """Stress calibration is solver state on the Analysis: the declarative
    Study (and so its content hash) is the same after a run."""
    before = study.content_hash()
    an = study.analysis("numpy")
    from jig.optimize import calibrate_stress
    calibrate_stress(an, an.run(gradients=False))
    assert study.content_hash() == before
    assert any(v != 1.0 for v in an.stress_scales.values())


@needs_jax
def test_verify_can_cross_check_on_another_backend(study):
    vals = study.initial_values()
    a = jig.verify(study, vals, voxel=8.0, backend="numpy").responses
    b = jig.verify(study, vals, voxel=8.0, backend="jax").responses
    for k in a:
        assert b[k] == pytest.approx(a[k], rel=1e-9)


def test_realization_backends_return_parts(study, tmp_path):
    mesh = jig.realize(study.geometry, study.initial_values(), study.domain,
                      backend="mesh", resolution=2.0)
    assert isinstance(mesh, Realized)
    assert mesh.save_stl(tmp_path / "a.stl").stat().st_size > 84


@pytest.mark.skipif(jig.available_backends()["realization"]["picogk"], reason="picopie installed")
def test_missing_optional_backend_says_how_to_install(study):
    with pytest.raises(ImportError, match="uv sync --extra picogk"):
        jig.realize(study.geometry, study.initial_values(), study.domain, backend="picogk")


# -- conjugate gradients that do not converge --------------------------------------

@needs_jax
@pytest.mark.parametrize("jit", [True, False])
def test_unconverged_cg_is_an_error_not_a_number(study, jit):
    """30 iterations read the 5 mm bracket's 0.568 mm deflection as 0.136 mm."""
    an = jig.JaxBackend(solver="cg", maxiter=30, jit=jit).prepare(study)
    with pytest.raises(jig.SolverError, match="did not converge.*30 iterations.*maxiter"):
        an.run(gradients=False)


@needs_jax
def test_unconverged_cg_is_caught_in_the_density_model(study):
    an = jig.JaxBackend(solver="cg", maxiter=30).prepare(study)
    with pytest.raises(jig.SolverError, match="did not converge"):
        an.run_density(np.full(an.discretization.grid.n_elements, 0.5))


@needs_jax
def test_an_adjoint_that_does_not_converge_is_caught(study):
    """The forward solve and the adjoints converge at their own pace: a cap
    that just suffices for the first must not hide a failure of the others."""
    an = jig.JaxBackend(solver="cg").prepare(study)
    an.run(gradients=False)
    forward = an.cg_iterations
    an.run()
    assert an.cg_iterations > forward > 0
    an = jig.JaxBackend(solver="cg", maxiter=forward).prepare(study)
    with pytest.raises(jig.SolverError, match="did not converge"):
        an.run()
    an.run(gradients=False)          # and the failure is not held against the next run
