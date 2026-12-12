"""Sweeps: points, routing, the core budget, caching, workers, and jig-run --sweep."""

import csv
import json
import os
from pathlib import Path

import pytest

import jig
from jig.run import main, parse_values
from jig.sweep import (SERIAL_VARS, THREAD_VARS, _split, _thread_env, budget, label_of,
                       point_key, points_of)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def cantilever(budget: float = 1200.0, material=jig.materials.AL6061_T6, tip=(37, 5, 10)):
    """A 40 x 10 x 10 mm cantilever, stiffest under a volume budget: small
    enough that a sweep of it runs in seconds."""
    return jig.Part(
        name="cantilever",
        domain=jig.Domain((0, 0, 0), (40, 10, 10), voxel=2.5),
        material=material,
        interfaces=[jig.BoltHole("bolt", at=(0, 5, 5), axis="-x", size="M3", boss=2.0, depth=4.0,
                                head_access=False),
                    jig.LoadPad("tip", at=tip, normal="+z", size=(6, 6),
                               force=(0, 0, -100), thickness=2.5)],
        objective=jig.Minimize(jig.Compliance()),
        constraints=[jig.Volume() <= budget])


FAST = {"maxiter": 30, "beta_every": 10, "validate": False}


# -- points and routing -----------------------------------------------------------

def test_points_cross_a_mapping_or_take_a_list():
    assert points_of({"a": [1, 2], "b": ["x", "y", "z"]}) == [
        {"a": a, "b": b} for a in (1, 2) for b in ("x", "y", "z")]
    assert points_of([{"a": 1}, {"a": 2, "b": 3}]) == [{"a": 1}, {"a": 2, "b": 3}]
    with pytest.raises(TypeError, match="must be a list"):
        points_of({"material": "pla"})   # a string is not a list of values


def test_labels_name_materials_and_trim_floats():
    assert label_of(0.5) == "0.5" and label_of(3) == "3" and label_of("mma") == "mma"
    assert label_of(jig.materials.AL6061_T6) == jig.materials.AL6061_T6.name


def test_point_names_go_to_the_builder_or_the_driver():
    args, options = _split(cantilever, {"budget": 900.0, "move": 0.1, "check_voxel": 1.25})
    assert args == {"budget": 900.0}
    assert options == {"move": 0.1, "check_voxel": 1.25}
    with pytest.raises(ValueError, match="cannot sweep 'colour'"):
        _split(cantilever, {"colour": ["red"]})

    def clash(maxiter=3):
        return cantilever()
    with pytest.raises(ValueError, match="both a builder argument and a driver option"):
        _split(clash, {"maxiter": 5})


def test_an_option_of_the_other_driver_is_refused(tmp_path):
    # beta_every belongs to generate, and the bracket example is a Study (optimize).
    from bracket import build_study
    with pytest.raises(ValueError, match="not options of optimize"):
        jig.sweep(build_study, {"beta_every": [10]}, tmp_path, workers=1)


def test_budget_keeps_workers_times_threads_within_the_cores():
    for cores in (1, 4, 16):
        for n in (1, 3, 40):
            w, t = budget(n, cores=cores)
            assert 1 <= w <= max(n, 1) and w * t <= cores
            w, t = budget(n, threads=2, cores=cores)
            assert t == 2 and w * t <= max(cores, 2)
    assert budget(40, workers=4, cores=16) == (4, 4)


def test_workers_get_their_mkl_share_and_one_numpy_blas_thread():
    """MKL (PARDISO) is reproducible on any number of threads; NumPy's
    OpenBLAS is not, so workers get one of its threads whatever the budget."""
    names = (*THREAD_VARS, *SERIAL_VARS)
    before = {k: os.environ.get(k) for k in names}
    with _thread_env(3):
        assert os.environ["MKL_NUM_THREADS"] == "3"
        assert os.environ["OPENBLAS_NUM_THREADS"] == os.environ["OMP_NUM_THREADS"] == "1"
    assert {k: os.environ.get(k) for k in names} == before


def test_point_key_follows_content_options_and_backend():
    a, b = cantilever(), cantilever()
    assert point_key(a, {"move": 0.1}, "numpy") == point_key(b, {"move": 0.1}, "numpy")
    assert point_key(a, {"move": 0.1}, "numpy") != point_key(a, {"move": 0.2}, "numpy")
    assert point_key(a, {}, "numpy") != point_key(a, {}, "jax")
    assert point_key(a, {}, "numpy") != point_key(cantilever(900.0), {}, "numpy")


def test_parse_values_reads_numbers_and_names():
    assert parse_values("1, 0.5,mma") == [1, 0.5, "mma"]


# -- running ----------------------------------------------------------------------

def test_sweep_runs_judges_and_caches(tmp_path):
    """Two budgets on the shape check: rows in point order, judged on the
    shape, files written; a second sweep reads every point back."""
    seen = []
    res = jig.sweep(cantilever, {"budget": [900.0, 1500.0]}, tmp_path, check_voxel=1.25,
                    options=FAST, workers=1, stl=False, on_point=seen.append)
    assert [r["point"]["budget"] for r in res.rows] == [900.0, 1500.0]
    assert len(seen) == 2
    for r in res.rows:
        assert r["status"] in ("converged", "stopped") and not r["cached"]
        assert r["judged_on"] == "shape check at 1.25 mm"
        assert r["objective"]["label"] == "compliance"
        assert set(r["responses"]) >= {"compliance", "volume"}
        d = Path(r["dir"])
        assert (d / "shape.json").exists() and (d / "point.json").exists()
        assert Path(r["run"]).parent == tmp_path / "runs"
    # More material, stiffer part: the larger budget wins.
    c = [r["responses"]["compliance"] for r in res.rows]
    assert c[1] < c[0]
    assert res.best() in res.rows and res.best()["objective"]["value"] == min(
        r["objective"]["value"] for r in res.rows if r["feasible"])

    summary = list(csv.DictReader(open(tmp_path / "summary.csv", encoding="utf-8")))
    assert [row["budget"] for row in summary] == ["900", "1500"]
    assert json.loads((tmp_path / "sweep.json").read_text())["keys"] == ["budget"]
    assert "| budget |" in res.table()

    again = jig.sweep(cantilever, {"budget": [900.0, 1500.0, 1200.0]}, tmp_path,
                      check_voxel=1.25, options=FAST, workers=1, stl=False)
    assert [r["cached"] for r in again.rows] == [True, True, False]
    for old, new in zip(res.rows, again.rows):
        assert new["responses"] == old["responses"]


def test_workers_give_the_same_results_as_one_process(tmp_path):
    """Each point runs alone in its process, from its JSON: the same
    numbers, bit for bit, as running it here.  The builder is a local
    function, which a worker could not import: only data crosses."""
    def build(budget=1200.0):
        return cantilever(budget)

    over = {"budget": [900.0, 1500.0]}
    serial = jig.sweep(build, over, tmp_path / "serial", options=FAST, workers=1, stl=False)
    pooled = jig.sweep(build, over, tmp_path / "pooled", options=FAST, workers=2, threads=1,
                       stl=False)
    assert [r["status"] for r in pooled.rows] == [r["status"] for r in serial.rows]
    for s, p in zip(serial.rows, pooled.rows):
        assert p["key"] == s["key"]
        assert p["responses"] == s["responses"]
        assert p["judged_on"] == "density model (no shape check)"


def test_a_failing_point_is_reported_and_retried(tmp_path):
    """A load pad off the part selects no nodes: that point errors, the
    others still run, and the next sweep tries it again."""
    over = [{"tip": (37, 5, 10)}, {"tip": (37, 5, 60)}]
    res = jig.sweep(cantilever, over, tmp_path, options=FAST, workers=1, stl=False)
    ok, bad = res.rows
    assert ok["status"] in ("converged", "stopped")
    assert bad["status"] == "error" and bad["message"].startswith("ModelError: region")
    assert "error" in res.table() and res.best() is ok
    again = jig.sweep(cantilever, over, tmp_path, options=FAST, workers=1, stl=False)
    assert again.rows[0]["cached"] and not again.rows[1]["cached"]


def test_jig_run_sweeps_a_script(tmp_path, capsys):
    out = tmp_path / "out"
    code = main([str(EXAMPLES / "bracket_generative" / "bracket_generative.py"),
                 "--sweep", "material=alsi10mg,pla", "--voxel", "10", "--maxiter", "2",
                 "--backend", "numpy", "--workers", "1", "--no-validate", "--out", str(out)])
    assert code == 0
    rows = list(csv.DictReader(open(out / "summary.csv", encoding="utf-8")))
    assert [r["material"] for r in rows] == ["alsi10mg", "pla"]
    assert all(r["voxel"] == "10" for r in rows)
    assert len(jig.list_runs(out / "runs")) == 2
    text = capsys.readouterr().out
    assert "| material | voxel |" in text and "[material=pla, voxel=10]" in text


def test_jig_run_sweep_rejects_a_malformed_spec(tmp_path, capsys):
    assert main([str(EXAMPLES / "bracket" / "bracket.py"), "--sweep", "voxel"]) == 1
    assert "NAME=V1,V2" in capsys.readouterr().err
