"""Backend interface: registry, and agreement between analysis backends."""


import pytest

import jig
from jig.backends import Realized

from bracket import build_study  # noqa: E402



@pytest.fixture(scope="module")
def study():
    return build_study(voxel=8.0)


@pytest.fixture(scope="module")
def reference(study):
    return study.evaluate(backend="numpy")


def test_registry_lists_builtin_backends():
    av = jig.available_backends()
    assert av["analysis"]["numpy"] and av["realization"]["mesh"]


def test_unknown_backend_is_a_clear_error(study):
    with pytest.raises(jig.ModelError, match="known"):
        study.analysis("nope")


def test_auto_is_numpy(monkeypatch):
    monkeypatch.delenv("JIG_BACKEND", raising=False)
    assert jig.default_analysis_backend() == "numpy"
    assert isinstance(jig.get_analysis_backend(), jig.NumpyBackend)


def test_jig_backend_env_overrides_auto(monkeypatch):
    monkeypatch.setenv("JIG_BACKEND", "numpy")
    assert isinstance(jig.get_analysis_backend(), jig.NumpyBackend)
    assert isinstance(jig.get_analysis_backend(None), jig.NumpyBackend)


def test_backend_accepts_name_options_or_instance():
    assert isinstance(jig.get_analysis_backend("numpy"), jig.NumpyBackend)
    be = jig.NumpyBackend()
    assert jig.get_analysis_backend(be) is be


def test_optimizing_does_not_change_the_study(study):
    """Stress calibration is solver state on the Analysis: the declarative
    Study (and so its content hash) is the same after a run."""
    before = study.content_hash()
    an = study.analysis("numpy")
    from jig.optimize import calibrate_stress
    calibrate_stress(an, an.run(gradients=False))
    assert study.content_hash() == before
    assert any(v != 1.0 for v in an.stress_scales.values())


def test_realization_backends_return_parts(study, tmp_path):
    mesh = jig.realize(study.geometry, study.initial_values(), study.domain,
                      backend="mesh", resolution=2.0)
    assert isinstance(mesh, Realized)
    assert mesh.save_stl(tmp_path / "a.stl").stat().st_size > 84
