"""benchmarks/optimizers.py: metrics read from recorded runs, and the report built from them."""

import json
import sys
from pathlib import Path

import pytest

import jig
from jig.events import Event
from test_generative import small_part

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import optimizers as B  # noqa: E402


def record(runs, run_id, optimizer):
    return jig.generate(small_part(), optimizer=optimizer, shape_stage=False, maxiter=14, beta_every=5,
                        check_voxel=2.5, check_rounds=1, refine_iters=3, verbose=False,
                        run_id=run_id, on_event=jig.Recorder(runs, fields_every=5), validate=False)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("bench")
    runs = root / "runs"
    results = {opt: record(runs, f"cantilever-stiffness.{opt}.default", opt)
               for opt in ("mma", "gcmma")}
    return root, results


def test_metrics_from_a_run_folder_match_the_result(runs):
    root, results = runs
    for opt, res in results.items():
        m = B.run_metrics(root / "runs" / f"cantilever-stiffness.{opt}.default")
        assert m["optimizer"] == opt and m["iterations"] == len(res.history)
        c = res.checks[res.chosen_round]
        assert m["shape_obj"] == pytest.approx(c["check"]["compliance"])
        assert m["feasible"] == c["feasible"] and m["checks"] == len(res.checks)
        assert m["model_obj"] == pytest.approx(res.final.responses["compliance"])
        if opt == "mma":
            assert m["analyses"] == m["iterations"]
        else:                                           # every inner analysis counted
            assert m["analyses"] > m["iterations"]


def test_the_report_rebuilds_from_the_runs_alone(runs):
    root, _ = runs
    out = B.main(["--from-runs", str(root)])
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert sorted(r["optimizer"] for r in data["rows"]) == ["gcmma", "mma"]
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "## cantilever-stiffness" in report and "Performance profile" in report
    if any(r.get("feasible") for r in data["rows"]):
        assert "| 1.000 |" in report                    # the best one scores 1.000


def synthetic(values, betas, rounds=None):
    """A run's events with one constraint ``s <= 1`` taking ``values``."""
    rounds = rounds or [0] * len(values)
    ev = [Event("run.started", "r", 0, 0.0, {
        "objective": {"label": "f", "sense": "min", "unit": ""},
        "constraints": [{"label": "s", "sense": "<=", "limit": 1.0, "unit": ""}],
        "settings": {"optimizer": {"name": "mma", "move": 0.2}}})]
    for r in sorted(set(rounds)):
        ev.append(Event("round.started", "r", len(ev), 0.0, {"round": r, "targets": {"s": 1.0}}))
    for i, (v, b, r) in enumerate(zip(values, betas, rounds)):
        ev.append(Event("evaluation", "r", len(ev), 0.0, {
            "index": i, "round": r, "beta": b, "responses": {"f": 1.0, "s": v},
            "optimizer": {"probes": 0}}))
    ev.append(Event("run.finished", "r", len(ev), 0.0, {"status": "stopped", "seconds": 1.0}))
    return ev


def test_overshoot_and_flips_leave_out_the_start_and_the_beta_steps():
    flat = [0.9] * 12
    # a spike of 50% in the first 10 iterations does not count
    m = B.metrics_from_events(synthetic([1.5] + flat[1:] + [1.0] * 8, [1.0] * 20))
    assert m["overshoot"] == pytest.approx(0.0) and m["flips"] == 0
    # nor does one at a beta step, which is reported as a beta jump instead
    vals = [1.0] * 12 + [1.4, 1.2, 1.1] + [1.0] * 5
    m = B.metrics_from_events(synthetic(vals, [1.0] * 12 + [2.0] * 8))
    assert m["overshoot"] == pytest.approx(0.0) and m["beta_jump"] == pytest.approx(0.4)
    # but an oscillation between them does: out, in, out, in
    vals = [1.0] * 12 + [1.2, 0.9, 1.2, 0.9] + [1.0] * 4
    m = B.metrics_from_events(synthetic(vals, [1.0] * 20))
    assert m["overshoot"] == pytest.approx(0.2) and m["flips"] == 3
    # and a later round's start, far from its new target, is not overshoot
    vals = [1.0] * 15 + [3.0] * 5
    m = B.metrics_from_events(synthetic(vals, [1.0] * 20, [0] * 15 + [1] * 5))
    assert m["overshoot"] == pytest.approx(0.0)
