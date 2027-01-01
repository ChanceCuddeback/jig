"""jig pins NumPy's OpenBLAS to one thread while it computes, so results do
not depend on the machine's core count (``jig.threads``)."""

import numpy as np
import pytest
from threadpoolctl import threadpool_info, threadpool_limits

import jig
from jig.threads import PINNED, serial_blas

from bracket_generative import build_part  # noqa: E402

pytestmark = pytest.mark.skipif(
    not any(i["internal_api"] in PINNED for i in threadpool_info()),
    reason="NumPy is not linked to OpenBLAS here")


def pools(api):
    return {i["filepath"]: i["num_threads"] for i in threadpool_info() if i["internal_api"] == api}


def test_serial_blas_pins_openblas_and_restores_it():
    with threadpool_limits(limits=4, user_api="blas"):
        mkl, before = pools("mkl"), pools("openblas")
        with serial_blas():
            assert set(pools("openblas").values()) == {1}
            assert pools("mkl") == mkl   # PARDISO keeps its threads
        assert pools("openblas") == before


@pytest.mark.parametrize("driver", ["generate", "optimize"])
def test_drivers_run_with_one_openblas_thread(driver):
    seen = []

    def listen(ev):
        seen.append(set(pools("openblas").values()))

    with threadpool_limits(limits=4, user_api="blas"):
        before = pools("openblas")
        if driver == "generate":
            jig.generate(build_part(voxel=10.0), maxiter=2, verbose=False, on_event=listen, validate=False)
        else:
            from bracket import build_study
            jig.optimize(build_study(voxel=8.0), maxiter=1, rounds=1, verbose=False,
                         on_event=listen)
        assert pools("openblas") == before
    assert seen and all(s == {1} for s in seen)


def test_an_analysis_run_by_hand_is_pinned_too(monkeypatch):
    """On a 4-core ARM machine the threads made small ones 50 times slower."""
    from jig.physics.fem import LinearVoxel
    seen, real = [], LinearVoxel.factorize
    monkeypatch.setattr(LinearVoxel, "factorize", lambda self, scale: (
        seen.append(set(pools("openblas").values())), real(self, scale))[1])
    with threadpool_limits(limits=4, user_api="blas"):
        an = build_part(voxel=10.0).to_study().analysis("numpy")
        an.run({}, gradients=False)
        an.run_density(np.full(an.discretization.grid.n_elements, 0.5))
    assert seen and all(s == {1} for s in seen)


def test_an_analysis_does_not_depend_on_the_openblas_thread_count():
    """The 2.5 mm bracket's shape analysis changed in the last bits between
    OpenBLAS on 1 and on 16 threads before jig pinned it."""
    study = build_part(2.5, "mass", "pla").to_study()

    def run(n):
        with threadpool_limits(limits=n, user_api="blas"):
            ev = study.evaluate(gradients=True)
        return ev.responses, ev.gradients

    (r1, g1), (r16, g16) = run(1), run(16)
    assert r1 == r16
    for k in g1:
        np.testing.assert_array_equal(g1[k], g16[k])
