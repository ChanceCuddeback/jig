"""Compare the optimizers of ``jig.generate`` (MMA, GCMMA, optimality criteria).

    uv run benchmarks/optimizers.py                  # every case and variant
    uv run benchmarks/optimizers.py --quick          # the two cantilevers, default settings only
    uv run benchmarks/optimizers.py --cases lbracket --optimizers mma gcmma
    uv run benchmarks/optimizers.py --from-runs DIR  # measure nothing: metrics from DIR/runs
    uv run benchmarks/optimizers.py --report-from DIR

Every run is recorded (``jig.Recorder``) to ``<out>/runs/<case>.<optimizer>.<variant>``,
so ``jig-view`` can replay it, and every metric is read back from those run
folders, through the run events of ``docs/icd.md``, not from the result
objects.  Designs are judged on the **shape check** (the generated shape
re-analysed on a finer grid), never on the density model's own numbers.

Per run:

result       ``shape_obj``: the objective on the returned design's shape check;
             ``shape_viol``: its largest constraint violation, (value - limit)
             / limit, so <= 0 meets every limit; ``feasible`` within
             ``check_tol``.  ``model_obj``: the density model's final objective.
cost         ``iterations``, ``analyses`` (iterations plus the optimizer's
             probes), ``checks`` (shape checks), ``seconds``.
behaviour    ``settle``: analyses in round 0 until the objective stays within
             1% of round 0's final value with every constraint within 1% of its
             target; ``flips``: how often a constraint crosses its target
             (a 1% band ignored), summed; ``overshoot``: the largest violation
             of a target.  Both are measured in round 0 after its first 10
             iterations, leaving out the 3 evaluations from each beta step;
             later rounds start away from their targets by design (a check
             has just re-aimed them).  ``beta_jump``: the largest violation
             at a beta step, where a sharper projection moves the density
             without the optimizer.  ``grey``: final grey level; ``status``.

Across runs (default settings only): the ratio of each optimizer's shape
objective to the best feasible one on each case (infeasible: no ratio), and
the performance profile rho(tau), the share of cases on which an optimizer
is within a factor tau of the best (Dolan & Moré 2002).  Variants with half
and double the default move limit show how sensitive each optimizer is to it.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

import jig
from jig import geometry as G

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import Report, markdown_table  # noqa: E402

TITLE = "Optimizers for generate: MMA, GCMMA, optimality criteria"
MAT = jig.materials.AL6061_T6
TAUS = (1.0, 1.02, 1.05, 1.1, 1.25)


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

def _cantilever(goal: str) -> jig.Part:
    """60 x 20 x 20 mm, an M4 bolt on the wall, 400 N down at the tip."""
    tip = jig.LoadPad("tip", at=(57, 10, 20), normal="+z", size=(6, 8), force=(0, 0, -400),
                      thickness=2.5)
    if goal == "stiffness":
        objective, constraints = jig.Minimize(jig.Compliance()), [jig.Volume() <= 6000.0]
    else:
        objective = jig.Minimize(jig.Mass())
        constraints = [jig.MaxVonMises(ignore_near_bcs=2.5) <= 184.0,
                       jig.Displacement(tip.region, direction=(0, 0, -1), name="tip") <= 1.3]
    return jig.Part(name=f"cantilever_{goal}", domain=jig.Domain((0, 0, 0), (60, 20, 20), voxel=2.5),
                    material=MAT,
                    interfaces=[jig.BoltHole("wall", at=(0, 10, 10), axis="-x", size="M4", boss=2.5,
                                             depth=5.0, head_access=False), tip],
                    objective=objective, constraints=constraints)


def _lbracket() -> jig.Part:
    """The classic stress benchmark: an L of 60 x 60 mm, 10 mm thick, 24 mm legs,
    bolted at the top of the upright, 300 N down on the end of the foot.  The
    re-entrant corner is a stress concentration the optimizer must round off."""
    tip = jig.LoadPad("tip", at=(60, 5, 12), normal="+x", size=(8, 10), force=(0, 0, -300),
                      thickness=2.5)
    corner = jig.KeepOut("corner", G.box_between((24, -1, 24), (61, 11, 61)))
    return jig.Part(name="lbracket", domain=jig.Domain((0, 0, 0), (60, 10, 60), voxel=2.5),
                    material=MAT,
                    interfaces=[jig.BoltHole("top", at=(12, 5, 60), axis="+z", size="M4", boss=2.5,
                                             depth=5.0, head_access=False), tip, corner],
                    objective=jig.Minimize(jig.Mass()),
                    constraints=[jig.MaxVonMises(ignore_near_bcs=2.5) <= 120.0])


def _bracket(goal: str) -> jig.Part:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "bracket_generative"))
    from bracket_generative import build_part
    return build_part(5.0, goal)


SMALL = dict(maxiter=100, beta_every=20, check_voxel=1.25, check_rounds=2, refine_iters=30)
BRACKET = dict(maxiter=120, beta_every=20, check_voxel=2.0)       # the example's --quick

CASES = {
    # name: (part builder, generate settings, optimizers, move variants?)
    "cantilever-stiffness": (lambda: _cantilever("stiffness"), SMALL, ("mma", "gcmma", "oc"), True),
    "cantilever-stress": (lambda: _cantilever("stress"), SMALL, ("mma", "gcmma"), True),
    "lbracket": (_lbracket, SMALL, ("mma", "gcmma"), True),
    "bracket-stiffness": (lambda: _bracket("stiffness"), BRACKET, ("mma", "gcmma", "oc"), False),
    "bracket-mass": (lambda: _bracket("mass"), BRACKET, ("mma", "gcmma"), False),
}
QUICK = ("cantilever-stiffness", "cantilever-stress")


def default_move(case: str) -> float:
    """The move limit each optimizer uses by default on this case."""
    part = CASES[case][0]()
    return 0.05 if any(isinstance(c.response, jig.MaxVonMises) for c in part.constraints) else 0.2


def variants(case: str, quick: bool) -> list[tuple[str, float | None]]:
    if quick or not CASES[case][3]:
        return [("default", None)]
    m = default_move(case)
    return [("default", None), ("move-half", m / 2), ("move-double", m * 2)]


# ---------------------------------------------------------------------------
# Metrics, from a recorded run
# ---------------------------------------------------------------------------

def _violation(value, limit, sense) -> float:
    return (value - limit) / abs(limit) if sense == "<=" else (limit - value) / abs(limit)


def run_metrics(path: Path) -> dict:
    """Every metric of one run, read from its run folder (``docs/icd.md``)."""
    return metrics_from_events(jig.RunReader(path).events())


def metrics_from_events(events) -> dict:
    """Every metric of one run, from its events in order."""
    start = events[0].data
    fin = events[-1].data
    obj = start["objective"]["label"]
    cons = start["constraints"]
    evals = [e.data for e in events if e.type == "evaluation"]
    checks = [e.data for e in events if e.type == "check"]
    rounds = [e.data for e in events if e.type == "round.started"]
    result = fin.get("result") or {}
    row = {"status": fin["status"], "seconds": fin["seconds"], "iterations": len(evals),
           "analyses": len(evals) + sum(e.get("optimizer", {}).get("probes", 0) for e in evals),
           "checks": len(checks), "optimizer": start["settings"]["optimizer"]["name"],
           "move": start["settings"]["optimizer"].get("move")}

    chosen = result.get("chosen_round")
    if checks and chosen is not None:
        c = checks[chosen]
        row["shape_obj"] = c["shape"][obj]
        row["shape_viol"] = max(_violation(c["shape"][k["label"]], k["limit"], k["sense"])
                                for k in cons)
        row["feasible"] = c["feasible"]
    row["model_obj"] = (result.get("final_responses") or {}).get(obj)
    row["grey"] = result.get("grey")

    # Targets in force at each evaluation: the round it belongs to.
    targets = {r["round"]: r["targets"] for r in rounds}
    sense = {k["label"]: k["sense"] for k in cons}

    def viol(e):
        t = targets[e["round"]]
        return {k: _violation(e["responses"][k], t[k], sense[k]) for k in t}

    # Round 0 past its first 10 iterations.  Later rounds start away from
    # their targets by design (a check has just re-aimed them) and need more
    # than 10 small steps to get there, which is not overshoot.  The three
    # evaluations from each beta step on are left out too: a sharper
    # projection moves the density without the optimizer (``beta_jump``).
    r0 = [e for e in evals if e["round"] == 0]
    jump_at = {i for i in range(1, len(r0)) if r0[i]["beta"] != r0[i - 1]["beta"]}
    near_jump = {i + k for i in jump_at for k in range(3)}
    late = [e for i, e in enumerate(r0) if i >= 10 and i not in near_jump]
    row["beta_jump"] = max((max(viol(r0[i]).values()) for i in jump_at), default=None)
    row["overshoot"] = max((max(viol(e).values()) for e in late), default=None)
    flips = 0
    for k in sense:
        state = None
        for e in late:
            v = viol(e)[k]
            now = 1 if v > 0.01 else (-1 if v < -0.01 else state)
            if state is not None and now is not None and now != state:
                flips += 1
            state = now
    row["flips"] = flips

    # Settling, in round 0: first analysis after which it stays settled.
    if r0:
        final = r0[-1]["responses"][obj]
        cost = np.cumsum([1 + e.get("optimizer", {}).get("probes", 0) for e in r0])
        ok = [abs(e["responses"][obj] / final - 1) <= 0.01 and max(viol(e).values()) <= 0.01
              for e in r0]
        settle = None
        for i in range(len(r0) - 1, -1, -1):
            if not ok[i]:
                break
            settle = int(cost[i])
        row["settle"] = settle
    return row


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def run_one(case: str, optimizer: str, variant: str, move: float | None, runs: Path) -> Path:
    build, settings, _, _ = CASES[case]
    opt = jig.get_optimizer(optimizer, **({} if move is None else {"move": move}))
    run_id = f"{case}.{optimizer}.{variant}"
    t = time.perf_counter()
    # The optimizers are compared on the voxel shape check; the body-fitted
    # check would add the same cost to every run and judge nothing new here.
    jig.generate(build(), optimizer=opt, verbose=False, run_id=run_id, validate=False,
                 on_event=jig.Recorder(runs, fields_every=10), **settings)
    print(f"{case:21} {optimizer:6} {variant:8} {time.perf_counter() - t:6.0f} s", flush=True)
    return runs / run_id


def collect(runs: Path) -> list[dict]:
    rows = []
    for path in sorted(p for p in runs.iterdir() if (p / "run.json").exists()):
        case, optimizer, variant = path.name.split(".")
        rows.append({"case": case, "variant": variant, **run_metrics(path)})
    return rows


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

RUN_COLUMNS = [("optimizer", "optimizer"), ("variant", "variant"), ("move", "move", ".3g"),
               ("shape objective", "shape_obj", ".4g"), ("shape violation %", "viol_pct", "+.1f"),
               ("feasible", "feasible"), ("model objective", "model_obj", ".4g"),
               ("iterations", "iterations"), ("analyses", "analyses"), ("checks", "checks"),
               ("settle (analyses)", "settle"), ("flips", "flips"),
               ("overshoot %", "over_pct", "+.1f"), ("beta jump %", "jump_pct", "+.1f"),
               ("grey", "grey", ".3f"),
               ("time s", "seconds", ".0f"), ("status", "status")]


def write_report(report: Report) -> None:
    rows = report.rows
    for r in rows:
        r["viol_pct"] = None if r.get("shape_viol") is None else 100 * r["shape_viol"]
        r["over_pct"] = None if r.get("overshoot") is None else 100 * r["overshoot"]
        r["jump_pct"] = None if r.get("beta_jump") is None else 100 * r["beta_jump"]
    cases = [c for c in CASES if any(r["case"] == c for r in rows)]
    opts = [o for o in ("mma", "gcmma", "oc") if any(r["optimizer"] == o for r in rows)]
    base = [r for r in rows if r["variant"] == "default"]

    # Ratio to the best feasible shape objective, per case (default settings).
    ratio_rows, ratios = [], {o: [] for o in opts}
    for c in cases:
        rs = [r for r in base if r["case"] == c]
        best = min((r["shape_obj"] for r in rs if r.get("feasible")), default=None)
        row = {"case": c}
        for o in opts:
            r = next((r for r in rs if r["optimizer"] == o), None)
            if r is None:
                row[o] = "n/a"
                continue
            ok = best is not None and r.get("feasible")
            ratio = r["shape_obj"] / best if ok else None
            row[o] = f"{ratio:.3f}" if ok else "infeasible"
            row[o + "_analyses"] = r["analyses"]
            ratios[o].append(ratio if ok else np.inf)
        ratio_rows.append(row)
    profile = [{"tau": t, **{o: (f"{np.mean(np.array(ratios[o]) <= t + 1e-12):.2f} "
                                 f"of {len(ratios[o])}" if ratios[o] else "—") for o in opts}}
               for t in TAUS]

    report.section(
        "## Summary\n\nShape objective relative to the best feasible run on each case "
        "(default settings; 1.000 is the best, lower is better), with the analyses "
        "each run took.\n\n" + markdown_table(
            ratio_rows, [("case", "case"), *[(o, o) for o in opts],
                         *[(f"{o} analyses", f"{o}_analyses") for o in opts]])
        + "\n\nPerformance profile: the share of the cases an optimizer ran on where "
        "it is within a factor tau of the best.\n\n"
        + markdown_table(profile, [("tau", "tau", "g"), *[(o, o) for o in opts]]))
    for c in cases:
        rs = sorted((r for r in rows if r["case"] == c),
                    key=lambda r: (opts.index(r["optimizer"]), r["variant"] != "default",
                                   r["variant"]))
        report.section(f"## {c}\n\n" + markdown_table(rs, RUN_COLUMNS))


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help=f"only {', '.join(QUICK)}; no variants")
    ap.add_argument("--cases", nargs="+", choices=list(CASES))
    ap.add_argument("--optimizers", nargs="+", choices=["mma", "gcmma", "oc"])
    ap.add_argument("--out", help="output folder (default: reports/benchmarks/optimizers-<time>/)")
    ap.add_argument("--from-runs", metavar="DIR",
                    help="measure nothing: metrics from the runs recorded in DIR/runs")
    ap.add_argument("--report-from", metavar="DIR",
                    help="measure nothing: rebuild DIR/report.md from DIR/results.json")
    args = ap.parse_args(argv)

    if args.report_from:
        report = Report.load(args.report_from)
        write_report(report)
        return report.write(TITLE)
    if args.from_runs:
        report = Report("optimizers", args.from_runs, config={"from_runs": True})
        report.rows = collect(Path(args.from_runs) / "runs")
        write_report(report)
        return report.write(TITLE)

    cases = args.cases or list(QUICK if args.quick else CASES)
    report = Report("optimizers", args.out, config={"cases": cases, "quick": args.quick,
                                                    "optimizers": args.optimizers})
    runs = report.path / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    for case in cases:
        for optimizer in CASES[case][2]:
            if args.optimizers and optimizer not in args.optimizers:
                continue
            for variant, move in variants(case, args.quick):
                run_one(case, optimizer, variant, move, runs)
    report.rows = collect(runs)
    write_report(report)
    path = report.write(TITLE)
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()
