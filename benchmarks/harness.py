"""Shared plumbing for jig's benchmark studies.

A study script defines its cases, measures them, and hands rows (plain
dicts) to a ``Report``, which writes::

    <out>/results.json   environment, configuration and every row
    <out>/report.md      the tables the study chooses to print

``<out>`` defaults to ``reports/benchmarks/<study>-<UTC time>/`` in the
checkout (gitignored, like the test reports).  Keep timings honest: a
study run alongside other CPU-heavy jobs (another session's profile, an
example) measures the contention, not the code.
"""

from __future__ import annotations

import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def environment() -> dict:
    """What a timing depends on: versions, machine, commit."""
    import scipy

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    return {
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "platform": platform.platform(),
        "processor": platform.processor(), "cpus": os.cpu_count(),
        "commit": git("rev-parse", "--short", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
    }


def best_time(fn, repeats: int = 3):
    """``(result of the last call, best wall time in s, median in s)``."""
    times, out = [], None
    for _ in range(max(repeats, 1)):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return out, min(times), statistics.median(times)


def peak_memory(fn) -> float:
    """Peak Python-tracked allocation of one call, in MB (NumPy arrays included;
    a separate call from the timed ones, since tracing slows allocation)."""
    tracemalloc.start()
    try:
        fn()
        return tracemalloc.get_traced_memory()[1] / 2**20
    finally:
        tracemalloc.stop()


def observed_order(h, err, floor: float = 0.0) -> float | None:
    """Least-squares slope of log(err) against log(h): ``err ~ C h^order``.
    Errors at or below ``floor`` (already exact, so their slope is noise)
    are left out; ``None`` with fewer than two usable points."""
    pts = [(math.log(a), math.log(b)) for a, b in zip(h, err)
           if a and b and a > 0 and b > floor and b > 0 and math.isfinite(b)]
    if len(pts) < 2:
        return None
    x, y = np.array(pts).T
    return float(np.polyfit(x, y, 1)[0])


def fmt(v, spec: str = ".3g") -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "**no**"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return format(float(v), spec)
    return str(v)


def markdown_table(rows: list[dict], columns: list[tuple]) -> str:
    """``columns`` are ``(header, key)`` or ``(header, key, format spec)``."""
    head = "| " + " | ".join(c[0] for c in columns) + " |"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    body = ["| " + " | ".join(fmt(r.get(c[1]), *c[2:]) for c in columns) + " |" for r in rows]
    return "\n".join([head, rule, *body])


def _plain(v):
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


class Report:
    """Collects a study's rows and writes ``results.json`` and ``report.md``."""

    def __init__(self, study: str, out: str | Path | None = None, config: dict | None = None):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.study = study
        self.path = Path(out) if out else ROOT / "reports" / "benchmarks" / f"{study}-{stamp}"
        self.config = config or {}
        self.env = environment()
        self.rows: list[dict] = []
        self.sections: list[str] = []

    @classmethod
    def load(cls, path: str | Path) -> "Report":
        """A written report's rows, environment and configuration, to render
        again (``write`` then overwrites its ``report.md`` and ``results.json``)."""
        data = json.loads((Path(path) / "results.json").read_text(encoding="utf-8"))
        rep = cls(data["study"], path, data["config"])
        rep.env, rep.rows = data["environment"], data["rows"]
        return rep

    def add(self, row: dict) -> dict:
        self.rows.append(row)
        return row

    def section(self, text: str) -> None:
        self.sections.append(text.strip())

    def write(self, title: str) -> Path:
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "results.json").write_text(json.dumps(_plain(
            {"study": self.study, "environment": self.env, "config": self.config,
             "rows": self.rows}), indent=1, allow_nan=False), encoding="utf-8")
        env = self.env
        head = (f"# {title}\n\n"
                f"`{env.get('command', '')}` at {env['commit']}{' (dirty)' if env['dirty'] else ''}, "
                f"{env['time']}; Python {env['python']}, NumPy {env['numpy']}, "
                f"{env['cpus']} CPUs, {env['platform']}.")
        (self.path / "report.md").write_text("\n\n".join([head, *self.sections]) + "\n",
                                             encoding="utf-8")
        return self.path
