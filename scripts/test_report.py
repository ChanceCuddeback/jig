"""Run jig's test suite and write a report of the run.

    uv run scripts/test_report.py                        # full suite
    uv run scripts/test_report.py --profile              # + cProfile hotspots (runs slower)
    uv run scripts/test_report.py -- -k generative -x    # pytest arguments after --

Each run writes ``reports/tests/<time>_<commit>/`` (gitignored) in the main
checkout, also when run from a worktree, so all branches share one history:

``report.md``      what ran where, failures, skips and why, the slowest tests,
                   time per file, and changes since the previous report;
``results.json``   per-test outcome and duration, read by the next run's comparison;
``junit.xml``      the standard machine-readable form (CI, IDEs);
``profile.pstats`` with ``--profile``: open with ``python -m pstats`` or snakeviz.

The exit code is pytest's, so the script can gate CI or a pre-merge check.
Sync the extras first (``uv sync --extra jax --extra view``): without them
the JAX and viewer tests are skipped, and the report says so at the top.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import platform
import pstats
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from importlib import metadata
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _reports_dir() -> Path:
    """``reports/tests`` in the main checkout, so runs from every worktree
    share one history and outlive the worktree that made them."""
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
        return Path(common).parent / "reports" / "tests"
    except (OSError, subprocess.CalledProcessError):
        return REPO / "reports" / "tests"


REPORTS = _reports_dir()
PACKAGES = ["jig", "numpy", "scipy", "scikit-image", "jax", "jaxlib", "pyvista", "pypardiso", "mkl", "pytest"]
SLOW_DELTA_S, SLOW_DELTA_FRAC = 1.0, 0.20  # a test is "slower" past both thresholds


class Collector:
    """pytest plugin: outcome and duration of every test."""

    def __init__(self):
        self.tests: dict[str, dict] = {}
        self.collect_errors: list[dict] = []

    def pytest_runtest_logreport(self, report):
        t = self.tests.setdefault(report.nodeid, {"outcome": "passed", "duration": 0.0})
        t["duration"] += report.duration
        if report.skipped:
            t["outcome"] = "xfailed" if hasattr(report, "wasxfail") else "skipped"
            if isinstance(report.longrepr, tuple):  # (file, line, "Skipped: reason")
                t["reason"] = str(report.longrepr[2]).removeprefix("Skipped: ")
        elif report.failed:
            t["outcome"] = "failed" if report.when == "call" else "error"
            t["message"] = _first_lines(report.longreprtext)

    def pytest_collectreport(self, report):
        if report.failed:
            self.collect_errors.append({"node": report.nodeid, "message": _first_lines(report.longreprtext)})


def _first_lines(text: str, n: int = 6) -> str:
    """The end of a traceback: the assertion or exception, not the frames."""
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    return "\n".join(lines[-n:])


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def environment() -> dict:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    try:
        import jig
        backends = jig.available_backends()
    except Exception as e:  # report it rather than fail before the tests run
        backends = {"error": repr(e)}
    try:
        from jig.physics.sparse import default_sparse_solver
        backends["sparse_solver"] = default_sparse_solver()
    except Exception as e:  # checkouts from before the sparse module
        backends["sparse_solver"] = repr(e)
    return {
        "commit": _git("rev-parse", "--short", "HEAD"),
        "branch": _git("branch", "--show-current"),
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpus": os.cpu_count(),
        "packages": versions,
        "backends": backends,
    }


def previous_results(current: Path, pytest_args: list[str], profile: bool) -> tuple[Path, dict] | None:
    """The latest earlier report of the same kind: same pytest arguments,
    and profiled or not (profiling slows every test)."""
    for path in sorted(REPORTS.glob("*/results.json"), reverse=True):
        if path.parent == current:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("pytest_args") == pytest_args and data.get("profile", False) == profile:
            return path.parent, data
    return None


def profile_summary(profiler: cProfile.Profile, wall: float) -> str:
    """Hotspots by own time, and jig's functions by cumulative time.

    cProfile sometimes miscounts a recursive function (seen with
    matplotlib's cached text metrics): it books minutes of "own" time that
    exceed the function's cumulative time, which no real entry can.  Such
    entries are dropped and named, so they do not top the table."""
    stats = pstats.Stats(profiler)
    broken = []
    for func, (cc, nc, tt, ct, callers) in list(stats.stats.items()):
        if tt > ct + 1e-3 * max(ct, 1.0):
            broken.append(f"{pstats.func_std_string(func)}: own {tt:.1f} s > cumulative {ct:.1f} s")
            stats.total_tt -= tt
            del stats.stats[func]
    parts = []
    if broken:
        big = [b for b in broken if not b.split(": own ")[1].startswith("0.0 s")]
        parts.append(f"Dropped {len(broken)} entries as miscounted by cProfile (own time above "
                     "cumulative time)" + (":\n  " + "\n  ".join(big) if big else ".") + "\n")
    parts.append(f"Profiled time {stats.total_tt:.1f} s, wall time {wall:.1f} s.\n")
    for title, sort, restrict in [("Top 25 by own time", "tottime", (25,)),
                                  ("jig functions, top 25 by cumulative time", "cumulative",
                                   (r"[\\/]jig[\\/]", 25))]:
        stats.stream = buf = io.StringIO()
        stats.sort_stats(sort).print_stats(*restrict)
        body = buf.getvalue()
        table = body[body.index("ncalls"):] if "ncalls" in body else body
        parts.append(f"{title}:\n\n{table.rstrip()}\n")
    return "\n".join(parts)


def fmt_s(s: float) -> str:
    return f"{s:.1f} s" if s < 120 else f"{s / 60:.1f} min"


def write_report(out: Path, results: dict, prev: tuple[Path, dict] | None, profile_text: str | None) -> str:
    env, tests = results["environment"], results["tests"]
    by_outcome = defaultdict(list)
    for node, t in tests.items():
        by_outcome[t["outcome"]].append(node)
    counts = ", ".join(f"{len(v)} {k}" for k, v in sorted(by_outcome.items()))
    status = "PASSED" if results["exit_code"] == 0 else f"FAILED (pytest exit code {results['exit_code']})"

    md = [f"# Test report: {status}", ""]
    md += [f"{counts} in {fmt_s(results['wall_s'])}. "
           f"Commit `{env['commit']}`{' with uncommitted changes' if env['dirty'] else ''} "
           f"on `{env['branch'] or 'detached HEAD'}`, {results['started']}.", ""]
    if results["pytest_args"]:
        md += [f"pytest arguments: `{' '.join(results['pytest_args'])}` (not the full suite).", ""]

    missing = [k for k, ok in env["backends"].get("analysis", {}).items() if not ok]
    if by_outcome["skipped"]:
        md += [f"**{len(by_outcome['skipped'])} tests were skipped and did not run** (reasons below)."
               + (f" Analysis backends not installed: {', '.join(missing)}." if missing else "")
               + " `uv sync --extra jax --extra view` installs the optional extras.", ""]

    md += ["## Environment", "",
           f"Python {env['python']} on {env['platform']}, {env['cpus']} CPUs.", "",
           "| Package | Version |", "|---|---|"]
    md += [f"| {k} | {v or 'not installed'} |" for k, v in env["packages"].items()]
    md += ["", f"Backends: `{json.dumps(env['backends'])}`", ""]

    problems = [(n, tests[n]) for k in ("failed", "error") for n in sorted(by_outcome[k])]
    if problems or results["collect_errors"]:
        md += ["## Failures", ""]
        for e in results["collect_errors"]:
            md += [f"* collection error in `{e['node']}`", "", "```", e["message"], "```", ""]
        for node, t in problems:
            md += [f"* **{t['outcome']}** `{node}` ({fmt_s(t['duration'])})", "", "```", t.get("message", ""), "```", ""]

    if by_outcome["skipped"]:
        reasons = defaultdict(list)
        for n in by_outcome["skipped"]:
            reasons[tests[n].get("reason", "no reason given")].append(n)
        md += ["## Skipped", "", "| Tests | Reason |", "|---|---|"]
        md += [f"| {len(v)} | {r} |" for r, v in sorted(reasons.items(), key=lambda kv: -len(kv[1]))]
        md += [""]

    ranked = sorted(tests.items(), key=lambda kv: -kv[1]["duration"])
    md += ["## Slowest tests", "", "| Time | Test |", "|---|---|"]
    md += [f"| {fmt_s(t['duration'])} | `{n}` |" for n, t in ranked[:15]]
    per_file = defaultdict(float)
    for n, t in tests.items():
        per_file[n.split("::")[0]] += t["duration"]
    md += ["", "## Time per file", "", "| Time | Tests | File |", "|---|---|---|"]
    md += [f"| {fmt_s(s)} | {sum(n.startswith(f + '::') for n in tests)} | `{f}` |"
           for f, s in sorted(per_file.items(), key=lambda kv: -kv[1])]
    md += [""]

    md += ["## Since the previous report", ""]
    if prev is None:
        md += ["No previous report in `reports/tests/` with the same pytest arguments "
               "and profiling setting.", ""]
    else:
        pdir, p = prev
        pt = p["tests"]
        md += [f"Compared with `{pdir.name}` (commit `{p['environment']['commit']}`): "
               f"wall time {fmt_s(p['wall_s'])} → {fmt_s(results['wall_s'])} "
               f"({results['wall_s'] / p['wall_s'] - 1:+.0%}).", ""]
        bad = ("failed", "error")
        newly_bad = [n for n, t in tests.items() if t["outcome"] in bad and pt.get(n, {}).get("outcome") not in bad]
        fixed = [n for n, t in tests.items() if t["outcome"] == "passed" and pt.get(n, {}).get("outcome") in bad]
        added = sorted(set(tests) - set(pt))
        removed = sorted(set(pt) - set(tests))
        for label, nodes in [("Newly failing", newly_bad), ("Fixed", fixed), ("New tests", added), ("Gone", removed)]:
            if nodes:
                md += [f"{label} ({len(nodes)}):", ""] + [f"* `{n}`" for n in nodes] + [""]
        slower = []
        for n, t in tests.items():
            if n in pt and t["outcome"] == "passed" == pt[n]["outcome"]:
                d, b = t["duration"], pt[n]["duration"]
                if d - b > SLOW_DELTA_S and d > b * (1 + SLOW_DELTA_FRAC):
                    slower.append((d - b, n, b, d))
        if slower:
            md += [f"Slower by more than {SLOW_DELTA_S:.0f} s and {SLOW_DELTA_FRAC:.0%}:", "",
                   "| Before | Now | Test |", "|---|---|---|"]
            md += [f"| {fmt_s(b)} | {fmt_s(d)} | `{n}` |" for _, n, b, d in sorted(slower, reverse=True)]
            md += [""]
        if not any([newly_bad, fixed, added, removed, slower]):
            md += ["No tests changed outcome, and none got notably slower.", ""]

    if profile_text:
        md += ["## Profile", "",
               "cProfile of the whole run, main thread only (JAX and BLAS threads are not seen). "
               "Profiling slows the run, so compare timings only between profiled runs. "
               "Full data: `profile.pstats`.", "", "```", profile_text.rstrip(), "```", ""]

    text = "\n".join(md)
    (out / "report.md").write_text(text, encoding="utf-8")
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", action="store_true", help="profile the run with cProfile")
    ap.add_argument("pytest_args", nargs="*", help="arguments for pytest (put them after --)")
    args = ap.parse_args()

    os.chdir(REPO)  # pytest finds its config and testpaths from here
    env = environment()
    started = datetime.now()
    out = REPORTS / f"{started:%Y%m%d-%H%M%S}_{env['commit'] or 'nogit'}{'-dirty' if env['dirty'] else ''}"
    out.mkdir(parents=True)

    collector = Collector()
    pytest_args = ["-q", f"--rootdir={REPO}", f"--junitxml={out / 'junit.xml'}", *args.pytest_args]
    profiler = cProfile.Profile() if args.profile else None
    t0 = time.perf_counter()
    if profiler:
        profiler.enable()
    exit_code = int(pytest.main(pytest_args, plugins=[collector]))
    if profiler:
        profiler.disable()
    wall = time.perf_counter() - t0

    profile_text = None
    if profiler:
        profiler.dump_stats(out / "profile.pstats")
        profile_text = profile_summary(profiler, wall)

    results = {
        "started": started.isoformat(timespec="seconds"),
        "wall_s": wall,
        "exit_code": exit_code,
        "pytest_args": args.pytest_args,
        "profile": args.profile,
        "environment": env,
        "collect_errors": collector.collect_errors,
        "tests": collector.tests,
    }
    prev = previous_results(out, args.pytest_args, args.profile)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    report = write_report(out, results, prev, profile_text)

    print("\n" + "\n".join(report.split("\n## ")[0].splitlines()[:6]))
    print(f"report: {out / 'report.md'}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
