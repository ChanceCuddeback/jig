"""Run events (docs/icd.md): stream invariants, encodings, recording, cancellation."""

import dataclasses
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

import jig
from jig import events as E
from jig import geometry as G

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bracket import build_study  # noqa: E402
from test_generative import small_part  # noqa: E402


def run_optimize(**kw):
    seen = []
    res = jig.optimize(build_study(voxel=8.0), rounds=2, maxiter=2, verbose=False,
                       on_event=[seen.append, *kw.pop("extra", [])], **kw)
    return res, seen


def stress_part():
    p = small_part()
    p.objective = jig.Minimize(jig.Mass())
    p.constraints = [jig.MaxVonMises(name="s") <= 60.0, jig.Compliance() <= 200.0]
    return p


@pytest.fixture(scope="module")
def generated():
    seen = []
    res = jig.generate(stress_part(), maxiter=8, beta_every=4, check_voxel=2.5, check_rounds=1, shape_stage=False,
                       refine_iters=3, verbose=False, on_event=seen.append, validate=False)
    return res, seen


def check_stream(seen, history, first=0):
    """The invariants of docs/icd.md §8 that every run must keep.  A
    ``refine`` run's evaluations continue its input's history from ``first``."""
    assert seen[0].type == "run.started" and seen[-1].type == "run.finished"
    assert [e.type for e in seen].count("run.started") == 1
    assert [e.type for e in seen].count("run.finished") == 1
    assert [e.seq for e in seen] == list(range(len(seen)))
    assert len({e.run for e in seen}) == 1
    assert all(b.t >= a.t for a, b in zip(seen, seen[1:]))
    assert set(e.type for e in seen) <= set(E.EVENT_TYPES)
    start = seen[0].data
    assert start["schema"] == E.SCHEMA and start["version"] == E.SCHEMA_VERSION
    grids = {}
    for e in seen:
        json.dumps(e.header(), allow_nan=False)       # data is plain JSON
        if e.type == "grid":
            grids[e.data["id"]] = e.data
        if "grid" in e.data and e.type != "grid":
            assert e.data["grid"] in grids, "grid referenced before it was declared"
            n = int(np.prod(grids[e.data["grid"]]["shape"]))
            for a in e.arrays.values():
                assert a.shape == (n,)
    evals = [e for e in seen if e.type == "evaluation"]
    assert [e.data["index"] for e in evals] == list(range(first, len(history)))
    for e, h in zip(evals, history[first:]):
        for k, v in e.data["responses"].items():
            assert h[k] == pytest.approx(v)
    assert seen[-1].data["status"] in E.STATUSES
    return grids


def test_optimize_stream_follows_the_icd():
    res, seen = run_optimize(run_id="job-42")
    grids = check_stream(seen, res.history)
    assert seen[0].run == "job-42" and seen[0].data["kind"] == "optimize"
    start = seen[0].data
    assert {r["label"]: r["unit"] for r in start["responses"]}["mass"] == "kg"
    assert [p["name"] for p in start["design"]["params"]] == [p.name for p in
                                                              res.study.design_params()]
    rounds = [e.data["round"] for e in seen if e.type == "round.started"]
    assert rounds == [0, 1]
    ev = next(e for e in seen if e.type == "evaluation")
    assert set(ev.arrays) == {"rho", "von_mises"} and not ev.arrays["rho"].flags.writeable
    assert grids["analysis"]["shape"] == list(res.final.grid.shape)
    fin = seen[-1].data
    assert fin["result"]["final_responses"] == pytest.approx(res.final.responses)
    np.testing.assert_allclose(seen[-1].arrays["rho"], res.final.fields["rho"])


def test_a_response_names_the_field_its_limit_applies_to():
    """1.9: only a peak of the whole field does."""
    study = build_study(voxel=8.0)
    half = G.box_between((0, 0, 0), (9, 9, 9))
    study.monitor = [jig.MaxFailureIndex(), jig.MaxTemperature(),
                     jig.MaxVonMises(name="half", within=half)]
    field = {r["label"]: r.get("field") for r in E.response_catalog(study)}
    assert field["max_von_mises"] == "von_mises" and field["max_temperature"] == "temperature"
    assert field["max_failure_index"] == "failure_index"
    assert field["mass"] is None and field["half"] is None
    assert all("field" not in r for r in E.response_catalog(study) if r["label"] in ("mass", "half"))


def test_warnings_reach_evaluations_checks_and_the_result(capsys):
    """1.8: a support the grid has no nodes for says so everywhere the design
    is reported, and nowhere else."""
    t = jig.Param("t", 8.0, bounds=(7.0, 9.0))
    ends = [jig.Region(n, G.Box((x, 5, 5.0), (0.2, 12, 0.2))) for n, x in (("left", 0), ("right", 40))]
    study = jig.Study(G.Box((20, 5, 5), (44, 6, t)), jig.materials.AL6061_T6,
                      jig.Domain((0, 0, 0), (40, 10, 10), 2.0), [jig.Fixed(r) for r in ends],
                      [jig.Force(jig.Region("mid", G.Box((20, 5, 5), (4, 12, 12))), (0, 0, -50.0))],
                      jig.Minimize(jig.Mass()), constraints=[jig.Compliance() <= 1e3])
    seen = []
    res = jig.optimize(study, rounds=1, maxiter=1, on_event=seen.append, check_voxel=10 / 7, check_rounds=0)
    check_stream(seen, res.history)
    for kind in ("evaluation", "check"):
        found = [e.data["warnings"] for e in seen if e.type == kind]
        assert found and all(any("lies between the grid's nodes" in m for m in w) for w in found)
    assert any("lies between the grid's nodes" in m for m in seen[-1].data["result"]["warnings"])
    assert "OUTSIDE ITS RANGE" in res.report() and "outside its range" in capsys.readouterr().out
    _, plain = run_optimize()
    assert not any("warnings" in e.data for e in plain)


def test_optimize_with_a_check_streams_checks_and_targets():
    """1.3: ``optimize(check_voxel=...)`` emits a ``check`` per check, with the
    design's values, and its rounds carry the targets they aim at."""
    res, seen = run_optimize(check_voxel=4.0, check_rounds=1)
    grids = check_stream(seen, res.history)
    assert seen[0].data["settings"]["check_voxel"] == 4.0
    checks = [e for e in seen if e.type == "check"]
    assert len(checks) == len(res.checks) >= 1
    for e, c in zip(checks, res.checks):
        assert e.data["shape"] == pytest.approx(c["check"])
        assert e.data["values"] == pytest.approx(c["values"])
        assert "level" not in e.data and set(e.data["targets"]) == set(e.data["model"])
        assert grids[e.data["grid"]]["role"] == "check" and grids[e.data["grid"]]["h"] == 4.0
    rounds = [e.data for e in seen if e.type == "round.started"]
    assert [r["round"] for r in rounds] == list(range(2 * len(checks)))   # two per pass
    assert all("targets" in r for r in rounds) and rounds[0]["retargeted"] == []
    assert res.checked == res.checks[res.chosen_round]["check"]
    assert seen[-1].data["result"]["chosen_round"] == res.chosen_round
    # Without a check the stream is as in 1.2: no targets in the rounds.
    _, plain = run_optimize()
    assert not any("targets" in e.data for e in plain if e.type == "round.started")


def test_generate_stream_follows_the_icd(generated):
    res, seen = generated
    grids = check_stream(seen, res.history)
    assert seen[0].data["design"]["internal"] == res.internal
    settings = seen[0].data["settings"]                  # 1.1: the optimizer and its options
    assert settings["optimizer"]["name"] == "mma" and settings["optimizer"]["move"] == 0.05
    assert settings["move"] == 0.05                      # resolved: a stress limit is present
    for e in (e for e in seen if e.type == "evaluation"):   # MMA's move limit at this beta
        assert e.data["optimizer"] == {"move": pytest.approx(0.05 * min(1.0, 4.0 / e.data["beta"])),
                                       "probes": 0}
    state = next(e for e in seen if e.type == "grid").arrays["state"]
    assert state.dtype == np.uint8 and set(np.unique(state)) <= {0, 1, 2}
    assert np.count_nonzero(state == 0) == res.design_map.n
    checks = [e for e in seen if e.type == "check"]
    assert len(checks) == len(res.checks)
    for e, c in zip(checks, res.checks):
        assert e.data["shape"] == pytest.approx(c["check"])
        assert grids[e.data["grid"]]["role"] == "check" and grids[e.data["grid"]]["h"] == 2.5
        assert e.data["unsupported_loads"] == c["unsupported_loads"]          # 1.6: load path
        assert (e.data["pieces"], e.data["loose_volume"]) == (c["pieces"], c["loose_volume"])      # 1.18
        assert e.data["buckling"] == c["buckling"] and set(c["buckling"]) >= {"min", "factors", "error"}
    rounds = [e for e in seen if e.type == "round.started"]
    assert rounds[0].data["retargeted"] == [] and len(rounds) == len(checks)
    np.testing.assert_allclose(seen[-1].arrays["rho"], res.rho)


def test_generate_with_load_cases_streams_the_stress_envelope():
    """1.2: with several load cases ``von_mises`` is the element-wise largest
    over the cases, and case responses carry the case in their label."""
    part = stress_part()
    part.interfaces[1].force = {"down": (0.0, 0.0, -100.0), "side": (0.0, 40.0, 0.0)}
    part.constraints.append(jig.MaxVonMises(name="s_side", case="side") <= 60.0)
    part.monitor = [jig.Compliance(case="side")]
    seen = []
    res = jig.generate(part, maxiter=3, beta_every=4, check_voxel=2.5, shape_stage=False, check_rounds=1,
                       refine_iters=1, verbose=False, on_event=seen.append, validate=False)
    check_stream(seen, res.history)
    labels = [r["label"] for r in seen[0].data["responses"]]
    assert "compliance[side]" in labels and "s_side" in labels
    an = part.to_study(res.shape).analysis()
    one = {c: dataclasses.replace(part, interfaces=[part.interfaces[0], dataclasses.replace(
        part.interfaces[1], force={c: part.interfaces[1].force[c]})], constraints=[], monitor=[])
        for c in ("down", "side")}
    fields = [o.to_study(res.shape).analysis().run(gradients=False).fields["von_mises"]
              for o in one.values()]
    np.testing.assert_allclose(an.run(gradients=False).fields["von_mises"], np.maximum(*fields),
                               rtol=1e-9)


def test_generate_with_a_shape_stage_streams_both_stages():
    """1.4: the shape stage's rounds, evaluations and checks carry
    ``stage``, on the ``"shape"`` grid.  1.18: the density stage makes its own
    checks first, and the result has those of the stage its design is from."""
    seen = []
    res = jig.generate(stress_part(), maxiter=4, beta_every=4, check_voxel=2.5, check_rounds=1,
                       shape_stage=True, shape_iters=3, shape_voxel=2.5, verbose=False,
                       on_event=seen.append, validate=False)
    grids = check_stream(seen, res.history)
    assert seen[0].data["settings"]["shape_stage"] == {"iters": 3, "voxel": 2.5, "spacing": None}
    stage = [e for e in seen if e.type == "evaluation" and e.data.get("stage") == "shape"]
    assert len(stage) == res.stage["iterations"] >= 1
    assert stage[0].data["index"] == res.stage["first"] >= 4
    assert all("beta" not in e.data and e.data["grid"] == "shape" for e in stage)
    assert grids["shape"]["role"] == "shape" and grids["shape"]["h"] == 2.5
    rounds = [e.data for e in seen if e.type == "round.started"]
    order = [r.get("stage") for r in rounds]
    assert order[0] is None and order[-1] == "shape" and order == sorted(order, key=lambda s: s == "shape")
    checks = [e for e in seen if e.type == "check"]
    ours = [e for e in checks if e.data.get("stage") == "shape"]
    assert len(ours) == len(res.checks) >= 1 and checks[0].data.get("stage") is None
    assert all("level" not in e.data for e in ours)
    fin = seen[-1]
    assert fin.data["grid"] == "shape" and fin.data["result"]["stage"]["iterations"] == len(stage)
    np.testing.assert_allclose(fin.arrays["rho"], res.final.fields["rho"])


def test_a_build_direction_puts_the_print_check_in_the_result(generated):
    assert "print_check" not in generated[1][-1].data["result"]        # no build direction
    part, seen = stress_part(), []
    part.process = jig.Process(build="+z", max_overhang=45.0)
    res = jig.generate(part, maxiter=2, verbose=False, on_event=seen.append, validate=False)
    check_stream(seen, res.history)
    process = seen[0].data["definition"]["process"]
    assert (process["build"], process["max_overhang"]) == ("+z", 45.0)
    got = seen[-1].data["result"]["print_check"]
    assert set(got) == {"build", "max_overhang", "tolerance", "area", "plate_area", "patches", "islands",
                        "unsupportable"}
    assert all(set(p) == {"area", "center", "steepest", "reach", "island"} for p in got["patches"])
    assert got["area"] == pytest.approx(sum(p["area"] for p in got["patches"]))


def test_generate_with_a_body_fitted_check_streams_its_surface():
    """1.5: ``generate(validate=...)`` ends with one ``validation`` event,
    after the checks: its numbers are the result's, its arrays are the
    analysed mesh's surface, and the result judges the design on it."""
    seen = []
    res = jig.generate(stress_part(), maxiter=4, beta_every=4, check_voxel=2.5, shape_stage=False, check_rounds=0,
                       verbose=False, on_event=seen.append, validate=2.0)
    check_stream(seen, res.history)
    assert seen[0].data["settings"]["validate"] == 2.0
    types = [e.type for e in seen]
    assert types.count("validation") == 1
    assert types.index("validation") > max(i for i, t in enumerate(types) if t == "check")
    assert types.index("validation") == len(types) - 2
    v = seen[types.index("validation")]
    assert v.data["size"] == 2.0 and v.data["iterations"] == len(res.history)
    assert v.data["responses"] == pytest.approx(res.validated)
    assert set(v.data["unaveraged"]) == {"s"}
    # 1.12: the buckling factor of the only load case, and what then is left unlooked at.
    assert v.data["buckling"] == {"min": 1.0, "factors": E.jsonable(res.validation.buckling)}
    assert set(v.data["buckling"]["factors"]) == {""}
    assert seen[-1].data["result"]["not_modelled"] == ["creep", "fatigue", "vibration"]
    assert v.data["mesh"]["elements"] == res.validation.mesh.n_elements
    x, tri, vm = v.arrays["vertices"], v.arrays["triangles"], v.arrays["von_mises"]
    assert x.dtype == np.float64 and x.shape[1] == 3 and tri.dtype == np.uint32
    assert tri.max() == len(x) - 1 and vm.shape == (len(x),)
    assert np.all(vm >= 0) and np.isfinite(vm).all()            # no inclusions here
    # A closed surface wound outward: its enclosed volume (divergence
    # theorem) is the mesh's, up to the flat triangles standing in for
    # the curved faces.
    a, b, c = x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]]
    enclosed = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
    assert enclosed == pytest.approx(res.validation.mesh.volumes().sum(), rel=1e-2)
    fin = seen[-1].data["result"]["validation"]
    assert fin["feasible"] == v.data["feasible"] and "iterations" not in fin
    values, source = res.judged()
    assert values == res.validated and source.startswith("the body-fitted check at 2 mm")
    assert "Constraints, on the body-fitted check at 2 mm" in res.report()
    from jig.sweep import judge
    assert judge(res.part, res, check_voxel=2.5)["judged_on"] == "body-fitted check at 2 mm"


def heat_part():
    """A plate that takes 5 W from a pad in one corner to a cold edge: heat
    alone, so no supports, loads or stress."""
    pad, edge = G.box_between((0, 0, 0), (6, 6, 6)), G.box_between((21, 0, 0), (24, 24, 6))
    mat = jig.Material("alloy", 70_000.0, 0.3, 2700.0, 200.0, thermal=jig.Thermal(167.0, 23e-6))
    hot, cold = jig.Region("pad", pad), jig.Region("edge", edge)
    return jig.Part(
        name="spreader", domain=jig.Domain((0, 0, 0), (24, 24, 6), voxel=3.0), material=mat,
        interfaces=[jig.KeepIn("pad", pad), jig.KeepIn("edge", edge)],
        conditions=[jig.HeatSource(hot, 5.0), jig.FixedTemperature(cold, 20.0)],
        objective=jig.Minimize(jig.MeanTemperature(hot, name="hot")),
        constraints=[jig.Volume() <= 1700.0], monitor=[jig.MaxTemperature()])


def test_a_heat_study_streams_temperature_and_no_stress():
    """1.7: the fields are those of the study's physics."""
    seen = []
    res = jig.generate(heat_part(), maxiter=15, check_voxel=1.5, check_rounds=1, validate=2.0,
                       verbose=False, on_event=seen.append)
    by = {t: [e for e in seen if e.type == t] for t in E.EVENT_TYPES}
    for e in by["evaluation"] + by["check"] + by["run.finished"]:
        assert set(e.arrays) == {"rho", "temperature"}
    assert all(e.data["unsupported_loads"] == 0 for e in by["check"])
    (v,) = by["validation"]
    assert set(v.arrays) == {"vertices", "triangles", "temperature"}
    assert "buckling" not in v.data
    assert "not_checked" not in v.data and v.data["feasible"] == res.validation_data()["feasible"]
    assert len(v.arrays["temperature"]) == len(v.arrays["vertices"])
    T = v.arrays["temperature"]
    assert 19.95 <= T.min() and T.max() == pytest.approx(v.data["responses"]["max_temperature"])


def test_validate_takes_true_or_a_size(monkeypatch):
    """On by default, at half the analysis voxel (2.5 mm here)."""
    import inspect
    from jig.topology import validation_size
    part = stress_part()
    assert inspect.signature(jig.generate).parameters["validate"].default is True
    assert validation_size(True, part) == 1.25 and validation_size(1.5, part) == 1.5
    # A design too big for half a voxel is coarsened to about as many elements
    # as the solver on this machine can factor.
    assert validation_size(True, part, volume=2000.0) == 1.25
    for solver, most in (("pardiso", jig.topology.DEFAULT_TETRAHEDRA), ("superlu", jig.topology.SUPERLU_TETRAHEDRA)):
        monkeypatch.setattr(jig.topology, "default_sparse_solver", lambda: solver)
        assert validation_size(True, part, volume=1e6) == pytest.approx(
            (jig.topology.TETRAHEDRA_PER_EDGE_CUBE * 1e6 / most) ** (1 / 3))
    assert validation_size(False, part) is None and validation_size(None, part) is None
    for bad in (0, -1.0, "1"):
        with pytest.raises(jig.ModelError):
            validation_size(bad, part)


def test_refine_streams_a_run_that_continues_the_history(generated):
    res, _ = generated
    seen = []
    out = jig.refine(res, iters=2, voxel=2.5, verbose=False, on_event=seen.append, run_id="r")
    grids = check_stream(seen, out.history, first=len(res.history))
    start = seen[0].data
    assert start["kind"] == "refine" and start["settings"]["iters"] == 2
    assert start["design"]["internal"] == res.internal
    assert set(grids) == {"shape"} and seen[-1].data["grid"] == "shape"
    assert all(e.data.get("stage") == "shape" for e in seen if e.type in ("evaluation", "round.started"))


def test_grid_helpers_match_the_solver_grid(generated):
    res, seen = generated
    g = next(e for e in seen if e.type == "grid").data
    np.testing.assert_allclose(E.element_centers(g), res.final.grid.element_centers())
    vol = E.as_volume(g, np.arange(np.prod(g["shape"])))
    assert vol[1, 0, 0] == 1 and vol[0, 1, 0] == g["shape"][0]


def test_messages_round_trip():
    a = np.arange(7, dtype=np.float64)
    ev = E.Event("evaluation", "r", 3, 1.5, E.jsonable({"x": np.float32(2.0), "bad": float("nan"),
                                                       "t": (1, 2)}),
                 {"a": a, "m": np.array([True, False, True]), "i": np.arange(3, dtype=np.int32)})
    msg = E.encode(ev)
    out = E.decode(msg)
    assert out.header() == ev.header() and out.data == {"x": 2.0, "bad": None, "t": [1, 2]}
    for k in ev.arrays:
        np.testing.assert_array_equal(out.arrays[k], ev.arrays[k])
    assert out.arrays["m"].dtype == np.uint8
    head = json.loads(msg[8:8 + int.from_bytes(msg[4:8], "little")])
    assert all(r["offset"] % 8 == 0 for r in head["arrays"].values())
    with pytest.raises(TypeError):
        E.wire_array(np.array(["text"]))
    with pytest.raises(ValueError):
        E.decode(b"nope" + msg[4:])


def test_recorder_writes_a_run_the_reader_reads_back(tmp_path):
    rec = jig.Recorder(tmp_path, fields_every=2)
    res, seen = run_optimize(extra=[rec])
    reader = jig.RunReader(rec.path)
    m = reader.manifest
    assert m["status"] == seen[-1].data["status"] and m["events"] == len(seen) and reader.finished
    back = reader.events()
    assert len(back) == len(seen)
    assert [(e.type, e.run, e.seq, e.t, e.data) for e in back] == \
        [(f.type, f.run, f.seq, f.t, f.data) for f in seen]
    for e, f in zip(back, seen):
        if e.type == "evaluation" and e.data["index"] % 2:
            assert e.arrays == {}                       # thinned by fields_every
        else:
            assert set(e.arrays) == set(f.arrays)
            for k in f.arrays:
                np.testing.assert_allclose(e.arrays[k], f.arrays[k], rtol=1e-6)
                assert e.arrays[k].dtype.str == ("<f4" if f.arrays[k].dtype.str == "<f8"
                                                  else f.arrays[k].dtype.str)
    assert [r["run"] for r in jig.list_runs(tmp_path)] == [seen[0].run]


def test_reader_follows_a_run_while_it_is_written(tmp_path):
    rec = jig.Recorder(tmp_path)
    worker = threading.Thread(target=run_optimize, kwargs={"run_id": "live", "extra": [rec]})
    worker.start()
    path = tmp_path / "live"
    for _ in range(400):
        if (path / "run.json").exists():
            break
        threading.Event().wait(0.05)
    got = list(jig.RunReader(path).follow(poll=0.05, timeout=60))
    worker.join()
    assert got[0].type == "run.started" and got[-1].type == "run.finished"
    assert [e.seq for e in got] == list(range(len(got)))


def test_a_listener_can_cancel_a_run(tmp_path):
    rec = jig.Recorder(tmp_path)

    def stop_at_second(e):
        if e.type == "evaluation" and e.data["index"] == 1:
            raise jig.CancelRun("user pressed stop")

    seen = []
    with pytest.raises(jig.CancelRun):
        jig.optimize(build_study(voxel=8.0), rounds=1, maxiter=5, verbose=False,
                     on_event=[seen.append, rec, stop_at_second])
    assert seen[-1].type == "run.finished"
    assert seen[-1].data["status"] == "cancelled" and seen[-1].data["message"] == "user pressed stop"
    assert jig.RunReader(rec.path).manifest["status"] == "cancelled"


def test_a_failing_listener_fails_the_run_and_others_hear_it():
    seen = []

    def broken(e):
        if e.type == "evaluation":
            raise RuntimeError("viewer crashed")

    with pytest.raises(RuntimeError, match="viewer crashed"):
        jig.optimize(build_study(voxel=8.0), rounds=1, maxiter=2, verbose=False,
                     on_event=[seen.append, broken])
    assert seen[-1].data["status"] == "failed" and "viewer crashed" in seen[-1].data["message"]


def test_on_event_is_validated():
    with pytest.raises(TypeError):
        jig.optimize(build_study(voxel=8.0), verbose=False, on_event=3)
    with pytest.raises(TypeError):
        jig.optimize(build_study(voxel=8.0), verbose=False, on_event=[print, 3])
