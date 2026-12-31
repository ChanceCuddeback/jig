"""Sweeps: run one part or study at many points, in parallel.

A sweep crosses values of a builder's arguments (a material, a limit, a
voxel size) and of the driver's options (``optimizer``, ``move``,
``check_voxel``), builds each point's Part or Study, and runs every point
with ``generate`` or ``optimize`` in its own process::

    def build(limit=0.6, material="alsi10mg"):
        ...
        return jig.Part(...)

    result = jig.sweep(build, {"limit": [0.4, 0.5, 0.6], "material": ["alsi10mg", "ti64"]},
                       out="out/trade", check_voxel=1.0)
    print(result.table())
    best = result.best()          # the best feasible point, judged on its (body-fitted) check

Each point is a pure declaration, so it travels to its worker as JSON and
its results are cached by content: a point whose Part or Study, options,
backend and check grid are unchanged, and with them jig's own code, is read
back from ``out``, not run again.  Extend a sweep and only the new points run.

``out`` holds ``sweep.json`` and ``summary.csv`` (one row per point), each
point's results in ``points/<key>/`` (what ``jig-run`` writes for one
target) and every run's events in ``runs/``, so ``jig-view out/runs``
replays any of them.  A point is judged where the rest of jig judges a
design: on its shape check (``check_voxel``) when there is one.
"""

from __future__ import annotations

import csv
import functools
import hashlib
import inspect
import itertools
import json
import os
import threading
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path

from .errors import ModelError
from .interfaces import Part
from .errorbars import stands, worst_case
from .limits import over_limit
from .responses import Maximize
from .study import Study

#: The thread pools a sweep sizes for its workers, which read these
#: variables when they start.  MKL, which runs PARDISO, gets the worker's
#: share of the cores; PARDISO's results do not depend on its thread count.
#: The drivers already run NumPy's OpenBLAS on one thread (``threads.py``
#: says why); starting each worker's OpenBLAS (which also reads
#: OMP_NUM_THREADS) with one thread spares it a pool of idle threads.
THREAD_VARS = ("MKL_NUM_THREADS",)
SERIAL_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")

#: Driver arguments a sweep sets itself; they cannot be swept as options.
_RESERVED = {"part", "study", "backend", "verbose", "on_event", "run_id"}

_TOL = 0.02   # feasibility tolerance, as OptResult.feasible and generate's check_tol


def _driver(kind: str):
    from .optimize import optimize
    from .topology import generate
    return generate if kind == "part" else optimize


def driver_options(kind: str) -> set[str]:
    """Names a sweep routes to the driver of ``kind`` ("part": ``generate``,
    "study": ``optimize``) rather than to the builder."""
    names = set(inspect.signature(_driver(kind)).parameters) - _RESERVED
    return names | {"check_voxel"}


# ---------------------------------------------------------------------------
# Points
# ---------------------------------------------------------------------------

def points_of(over: Mapping[str, Sequence] | Sequence[Mapping]) -> list[dict]:
    """The points of a sweep: the cross product of a mapping of lists, or an
    explicit list of mappings."""
    if isinstance(over, Mapping):
        keys = list(over)
        for k in keys:
            if isinstance(over[k], (str, bytes)) or not isinstance(over[k], Sequence):
                raise TypeError(f"sweep values of {k!r} must be a list, got {over[k]!r}")
        return [dict(zip(keys, combo)) for combo in itertools.product(*(over[k] for k in keys))]
    return [dict(p) for p in over]


def label_of(value) -> str:
    """How a point's value appears in tables and file names."""
    if isinstance(value, float):
        return f"{value:g}"
    name = getattr(value, "name", None)
    return name if isinstance(name, str) else str(value)


def _split(build: Callable, point: dict) -> tuple[dict, dict]:
    """(builder arguments, driver options) of a point."""
    params = inspect.signature(build).parameters
    takes_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
    known = driver_options("part") | driver_options("study")
    args, options = {}, {}
    for k, v in point.items():
        if k in params and k in known:
            raise ModelError(f"{k!r} is both a builder argument and a driver option; rename the "
                             "builder's argument")
        if k in params or (takes_any and k not in known):
            args[k] = v
        elif k in known:
            options[k] = v
        else:
            raise ModelError(f"cannot sweep {k!r}: the builder takes "
                             f"{sorted(n for n in params) or 'no arguments'}, and it is no "
                             "option of generate or optimize")
    return args, options


#: Modules that only draw results: changing them leaves cached points valid.
_DISPLAY_ONLY = {"view.py", "viz.py"}


def _digest_of(package: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(package.rglob("*.py")):
        if f.name not in _DISPLAY_ONLY:
            h.update(f.relative_to(package).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()[:16]


@functools.cache
def code_digest() -> str:
    """A hash of jig's source, so that a fix to the physics or an optimizer
    is never answered with a result from before it.  The version number
    would not do: it stays the same between releases."""
    return _digest_of(Path(__file__).parent)


def point_key(obj: Part | Study, options: dict, backend: str) -> str:
    """Content key of one run: the declaration, the driver options, the
    backend and jig's code (``code_digest``).  Two points with the same key
    give the same result."""
    blob = json.dumps({"target": obj.content_hash(), "options": options, "backend": backend,
                       "code": code_digest()},
                      sort_keys=True, default=repr)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Running one point (in a worker process)
# ---------------------------------------------------------------------------

def _value(ev, label):
    return ev.peaks.get(label, ev.responses[label])


def judge(obj: Part | Study, result, check=None, check_voxel: float | None = None) -> dict:
    """What a point is judged on: its responses, where they were measured,
    each constrained response's violation (> 0 is over; a fraction of its
    limit, or in the response's unit if the limit is 0; the worst one if it
    has several limits) and whether the point is feasible.  A Part is judged
    on its body-fitted check (``validate``) when it has one, else on the
    returned shape's check; a Study with ``check`` on that ``verify``."""
    if isinstance(obj, Part):
        tol = result.check_tol
        unread = []
        if result.validation is not None:
            values = result.judged()[0]
            if not result.checks:      # nothing has checked these on the shape
                unread = list(result.validation.not_checked)
            judged_on = f"body-fitted check at {result.validation.mesh_info['size']:g} mm"
        elif result.checks:
            values = dict(result.checked)
            judged_on = f"shape check at {check_voxel:g} mm"
        else:
            values = {k: _value(result.final, k) for k in result.final.responses
                      if k not in result.internal}
            judged_on = "density model (no shape check)"
    else:
        tol, unread = _TOL, []
        ev = check if check is not None else result.final
        values = {k: _value(ev, k) for k in ev.responses}
        judged_on = (f"verify at {check_voxel:g} mm" if check is not None
                     else f"analysis grid ({obj.domain.voxel:g} mm)")
    violations: dict[str, float] = {}
    worst = values
    if isinstance(obj, Part) and result.validation is None and result.checks:      # with its error bar
        worst = worst_case(obj.constraints, values, result.checks[result.chosen_round].get("error"))
    for c in obj.constraints:
        lab = c.response.label
        violations[lab] = max(over_limit(c, worst[lab]), violations.get(lab, -float("inf")))
    # A shape in two pieces, or that drops a load or buckles, fails whatever
    # its numbers say (the body-fitted check refuses a dropped load outright).
    validation = result.validation if isinstance(obj, Part) else None
    row = result.checks[result.chosen_round] if isinstance(obj, Part) and result.checks else {}
    if validation is not None:
        sound = validation.one_piece and validation.buckling_met(tol)
    else:
        looked = obj.min_buckling_factor <= 1 or bool((row.get("buckling") or {}).get("factors"))
        sound = looked and stands(row, tol) and not (isinstance(obj, Part) and result.validation_failure)
    objective = obj.objective.response.label
    return {"objective": {"label": objective, "value": values[objective],
                          "sense": "max" if isinstance(obj.objective, Maximize) else "min"},
            "responses": values, "violations": violations,
            "feasible": sound and all(v <= tol and k not in unread
                                          for k, v in violations.items()),
            "judged_on": judged_on}


def run_point(task: dict) -> dict:
    """Run one point and write its directory.  ``task`` is plain data (the
    declaration as JSON), so this runs in any process.  Never raises: an
    error is reported in the returned row, and that point runs again in
    the next sweep."""
    from .expr import from_dict
    from .recorder import Recorder
    from .run import execute

    out = Path(task["dir"])
    row = {"status": "error", "seconds": 0.0, "run": None}
    t0 = time.time()
    recorder = Recorder(task["runs"])
    try:
        obj = from_dict(json.loads(task["target"]))
        options = dict(task["options"])
        check_voxel = options.pop("check_voxel", None)
        result, check, _ = execute(obj, out, task["backend"], check_voxel, options, recorder,
                                   stl=task["stl"])
        row.update(judge(obj, result, check, check_voxel))
        row["status"] = "converged" if result.converged else "stopped"
        row["message"] = result.message
    except Exception as e:   # one bad point must not end the sweep
        row["message"] = f"{type(e).__name__}: {e}"
        row["traceback"] = traceback.format_exc()
    row["seconds"] = time.time() - t0
    row["run"] = str(recorder.path) if recorder.path else None
    out.mkdir(parents=True, exist_ok=True)
    (out / "point.json").write_text(json.dumps(row, indent=2, default=str))
    return row


def _add_stl(obj: Part | Study, out: Path) -> bool:
    """Write the STL that ``execute`` would have, from the design a cached
    point left in ``out``; False if the design is not there."""
    from . import realize
    from .expr import load

    stl, design = out / f"{obj.name}.stl", out / ("shape.json" if isinstance(obj, Part) else "values.json")
    if stl.exists():
        return True
    if not design.exists():
        return False
    shape, values = ((load(design), {}) if isinstance(obj, Part)
                     else (obj.geometry, json.loads(design.read_text())))
    realize(shape, values, obj.domain, resolution=1.0).save_stl(stl)
    return True


class _Workers:
    """``n`` worker processes, each a pool of its own.  In one shared pool a
    process that dies (killed for want of memory, say) fails every point
    still waiting; here it fails the point it was running, and the next one
    gets a new process."""

    def __init__(self, n: int):
        self._threads = ThreadPoolExecutor(n)     # each waits on one process
        self._local = threading.local()
        self._pools: list[ProcessPoolExecutor] = []

    def submit(self, task: dict):
        return self._threads.submit(self._run, task)

    def _run(self, task: dict) -> dict:
        pool = getattr(self._local, "pool", None)
        if pool is None:
            pool = self._local.pool = ProcessPoolExecutor(1, mp_context=get_context("spawn"))
            self._pools.append(pool)
        try:
            return pool.submit(run_point, task).result()
        except BrokenProcessPool:
            self._local.pool = None
            message = ("the worker process died.  If the machine ran out of memory, use fewer "
                       "workers (--workers) or a coarser grid: every worker holds its own factorization")
        except Exception as e:     # the task or its row could not cross to the process
            message = f"worker failed: {type(e).__name__}: {e}"
        return {"status": "error", "seconds": 0.0, "run": None, "message": message}

    def close(self) -> None:
        self._threads.shutdown(wait=True, cancel_futures=True)
        for pool in self._pools:
            pool.shutdown(wait=True)


# ---------------------------------------------------------------------------
# The sweep
# ---------------------------------------------------------------------------

@dataclass
class SweepResult:
    """Rows of a sweep, one per point, in the order the points were given."""

    out: Path
    keys: list[str]                        # the swept names, in order
    rows: list[dict] = field(default_factory=list)
    seconds: float = 0.0

    def ok(self) -> list[dict]:
        """Rows whose run finished (converged or stopped), not errors."""
        return [r for r in self.rows if r["status"] != "error"]

    def best(self) -> dict | None:
        """The feasible row with the best objective, or None."""
        rows = [r for r in self.ok() if r["feasible"]]
        if not rows:
            return None
        sign = -1.0 if rows[0]["objective"]["sense"] == "max" else 1.0
        return min(rows, key=lambda r: sign * r["objective"]["value"])

    def columns(self) -> list[str]:
        """Response labels in the rows, objective first."""
        labels: list[str] = []
        for r in self.ok():
            for k in [r["objective"]["label"], *r["responses"]]:
                if k not in labels:
                    labels.append(k)
        return labels

    def table(self) -> str:
        """A Markdown table of the sweep: point, judged responses, status."""
        labels = self.columns()
        head = [*self.keys, *labels, "feasible", "status", "s"]
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for r in self.rows:
            vals = [f"{r['responses'][k]:.4g}" if k in r.get("responses", {}) else ""
                    for k in labels]
            feas = "" if r["status"] == "error" else ("yes" if r["feasible"] else "**no**")
            status = r["status"] + (" (cached)" if r.get("cached") else "")
            if r["status"] == "error":
                status += f": {r['message']}"
            lines.append("| " + " | ".join([*r["labels"].values(), *vals, feas, status,
                                            f"{r['seconds']:.0f}"]) + " |")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"keys": self.keys, "seconds": self.seconds,
                "rows": [{k: v for k, v in r.items() if k != "traceback"} for r in self.rows]}

    def save(self) -> None:
        """Write ``sweep.json`` and ``summary.csv`` to ``out``."""
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "sweep.json").write_text(json.dumps(self.to_dict(), indent=2, default=str))
        labels = self.columns()
        with open(self.out / "summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([*self.keys, *labels, "feasible", "status", "judged_on", "seconds",
                        "key", "dir"])
            for r in self.rows:
                w.writerow([*r["labels"].values(),
                            *[r.get("responses", {}).get(k, "") for k in labels],
                            r.get("feasible", ""), r["status"], r.get("judged_on", ""),
                            f"{r['seconds']:.1f}", r["key"], r["dir"]])


def budget(n: int, workers: int | None = None, threads: int | None = None,
           cores: int | None = None) -> tuple[int, int]:
    """(workers, threads per worker) for ``n`` runs: by default as many
    workers as runs, up to the cores, and the cores shared among them.
    Workers x threads never exceeds the cores unless both are given."""
    cores = cores or os.cpu_count() or 1
    if workers is None:
        workers = min(max(n, 1), cores if threads is None else max(1, cores // threads))
    workers = max(1, int(workers))
    if threads is None:
        threads = max(1, cores // workers)
    return workers, max(1, int(threads))


@contextmanager
def _thread_env(threads: int):
    """Set the thread-pool sizes in this process's environment, which the
    workers inherit when they start, and restore it afterwards."""
    old = {k: os.environ.get(k) for k in (*THREAD_VARS, *SERIAL_VARS)}
    os.environ.update({k: str(threads) for k in THREAD_VARS})
    os.environ.update({k: "1" for k in SERIAL_VARS})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def sweep(build: Callable[..., Part | Study], over: Mapping[str, Sequence] | Sequence[Mapping],
          out, *, check_voxel: float | None = None, backend: str = "auto",
          options: dict | None = None, workers: int | None = None, threads: int | None = None,
          stl: bool = True, rerun: bool = False,
          on_point: Callable[[dict], None] | None = None) -> SweepResult:
    """Run ``build(**point)`` at every point of ``over`` and collect the results.

    ``over`` maps names to lists of values, crossed (``{"limit": [0.4, 0.6],
    "material": ["alsi10mg", "pla"]}`` is four points), or is an explicit
    list of points.  A name the builder takes goes to the builder; a
    keyword of ``generate`` (for a Part) or ``optimize`` (for a Study), such
    as ``optimizer``, ``move`` or ``maxiter``, or ``check_voxel``, goes to
    the driver.  ``options`` and ``check_voxel`` are the same for every
    point unless swept.

    The builder runs here, in this process; the runs go to ``workers``
    processes with ``threads`` MKL (PARDISO) threads each (``budget``: by
    default the cores are shared out, and workers x threads stays within
    them) and one NumPy BLAS thread (``jig.threads`` says why).  Every
    point runs in a worker, even with ``workers=1``, so a sweep never
    changes this process's state.  Lower ``workers`` for fine
    grids, whose factorizations need gigabytes each.

    On Windows and macOS workers are started by importing the calling
    script again, so a script that calls ``sweep`` must do so under
    ``if __name__ == "__main__":``.

    Points already in ``out`` with the same key (``point_key``) are read
    back, not run, unless ``rerun``; with ``stl``, one cached without its STL
    gets it from the stored design.  Points that failed are always run again,
    also one whose process was killed, which costs no other point its result.  ``on_point`` is called here with each row as its point finishes
    (cached ones first)."""
    t0 = time.time()
    out = Path(out)
    points = points_of(over)
    if not points:
        raise ModelError("a sweep needs at least one point")
    keys = list(dict.fromkeys(k for p in points for k in p))
    base = dict(options or {})
    if check_voxel is not None:
        base["check_voxel"] = check_voxel

    rows, tasks = [], {}
    for i, point in enumerate(points):
        args, opts = _split(build, point)
        obj = build(**args)
        if not isinstance(obj, (Part, Study)):
            raise TypeError(f"the builder returned a {type(obj).__name__}, not a Part or Study")
        kind = "part" if isinstance(obj, Part) else "study"
        opts = {**base, **opts}
        if kind == "study" and opts.get("validate") is False:
            del opts["validate"]           # --no-validate: nothing to skip for a Study
        if kind == "part":                 # explicit, so points run before it was on by
            opts.setdefault("validate", True)   # default do not count as cached
        bad = set(opts) - driver_options(kind)
        if bad:
            raise ModelError(f"{sorted(bad)} are not options of "
                             f"{'generate' if kind == 'part' else 'optimize'}")
        key = point_key(obj, opts, backend)
        pdir = out / "points" / key
        row = {"index": i, "point": point, "labels": {k: label_of(point.get(k, "")) for k in keys},
               "key": key, "dir": str(pdir), "kind": kind, "status": "pending", "seconds": 0.0}
        rows.append(row)
        cached = pdir / "point.json"
        if not rerun and cached.exists():
            prev = json.loads(cached.read_text())
            if prev.get("status") != "error" and (not stl or _add_stl(obj, pdir)):
                row.update(prev, cached=True)
                continue
        tasks.setdefault(key, {"target": obj.to_json(), "options": opts, "backend": backend,
                               "dir": str(pdir), "runs": str(out / "runs"), "stl": stl})

    def finish(key, result):
        for row in rows:
            if row["key"] == key and row["status"] == "pending":
                row.update(result, cached=False)
                if on_point:
                    on_point(row)

    if on_point:
        for row in rows:
            if row.get("cached"):
                on_point(row)
    n_workers, n_threads = budget(len(tasks), workers, threads)
    if tasks:
        with _thread_env(n_threads):
            pool = _Workers(n_workers)
            try:
                futures = {pool.submit(task): key for key, task in tasks.items()}
                for f in as_completed(futures):
                    finish(futures[f], f.result())
            finally:
                pool.close()

    result = SweepResult(out, keys, rows, time.time() - t0)
    result.save()
    return result
