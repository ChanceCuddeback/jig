"""The backend benchmark still runs against the current API (coarse grid)."""

import sys
from pathlib import Path

import pytest

import jig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import profile_backends as pb  # noqa: E402


@pytest.mark.parametrize("name", list(pb.BACKENDS))
def test_bench_times_every_phase(name):
    if name != "numpy" and not jig.JaxBackend.is_available():
        pytest.skip("jax not installed")
    r = pb.bench(name, voxel=8.0, repeats=1)
    assert set(r["seconds"]) == set(pb.PHASES)
    assert all(s > 0 for s in r["seconds"].values())
    assert r["elements"] > 0
    assert "numpy" in pb.table([r, pb.bench("numpy", 8.0, 1)])


def test_out_of_memory_is_recorded_not_fatal(monkeypatch):
    def oom(self, *a, **k):
        raise MemoryError
    monkeypatch.setattr(jig.NumpyBackend.prepare(jig.NumpyBackend(), pb.build_study(8.0)).__class__,
                        "run_density", oom)
    r = pb.bench("numpy", voxel=8.0, repeats=1, phases=("density",))
    assert r["oom"] == ["density"] and r["seconds"]["density"] is None
    assert r["seconds"]["shape"] is None and r["seconds"]["first"] > 0   # shape not asked for
    text = pb.table([r])
    assert "OOM" in text and " -" in text


def test_profile_reports_hotspots():
    report = pb.profile("numpy", voxel=8.0, repeats=1, top=5, mode="density")
    assert "cumulative" in report and "run_density" in report
