"""Time the analysis backends against each other on the wall-bracket study.

    uv sync --extra jax
    uv run benchmarks/profile_backends.py                 # all backends, default grids
    uv run benchmarks/profile_backends.py --voxels 8 5     # pick grid sizes (mm)
    uv run benchmarks/profile_backends.py --profile jax    # cProfile hotspots of one backend
    uv run benchmarks/profile_backends.py --json out.json  # keep the numbers

For each backend and grid it measures what an optimization loop pays:

``prepare``      discretize the study (grid, supports, loads) and build the analysis;
``first``        first run with gradients, which includes JAX's tracing and compilation;
``shape``        a warm run with gradients, as ``jig.optimize`` makes each iteration;
``shape-nograd`` a warm run without gradients, as a line search or ``verify`` makes;
``density``      a warm ``run_density`` with gradients, as ``jig.generate`` makes;
                 its first call (another compilation on JAX) is left out.

Warm times are the median of ``--repeats`` runs.  Every repeat moves the
design slightly, so a backend that caches its factorization by design (the
JAX direct solver does) still solves each time, as it would in a real loop.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import os
import platform
import pstats
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import jig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "bracket"))
from bracket import build_study  # noqa: E402

BACKENDS = {
    "numpy": lambda: jig.NumpyBackend(),
    "jax": lambda: jig.JaxBackend(solver="direct"),
    "jax-cg": lambda: jig.JaxBackend(solver="cg"),
}
PHASES = ("prepare", "first", "shape", "shape-nograd", "density")


def _available(name: str) -> bool:
    return name == "numpy" or jig.JaxBackend.is_available()


def _designs(study, n: int):
    """``n`` distinct designs near the defaults, inside the bounds."""
    params = [p for p in study.geometry.params() if p.bounds is not None]
    base = study.initial_values()
    out = []
    for i in range(n):
        vals = dict(base)
        for j, p in enumerate(params):
            lo, hi = p.bounds
            step = 1e-3 * (hi - lo) * (1 + i) * (1 if j % 2 == 0 else -1)
            vals[p.name] = float(np.clip(base[p.name] + step, lo, hi))
        out.append(vals)
    return out


def _densities(rho: np.ndarray, n: int):
    rng = np.random.default_rng(0)
    return [np.clip(rho + 1e-3 * rng.standard_normal(rho.shape), 0.0, 1.0) for _ in range(n)]


def _clock(fn) -> float:
    t = time.perf_counter()
    fn()
    return time.perf_counter() - t


def bench(name: str, voxel: float, repeats: int, phases=PHASES) -> dict:
    """Seconds per phase for one backend on one grid.  ``prepare`` and
    ``first`` always run; a phase that runs out of memory is recorded as
    ``None`` (shown as OOM) and the rest still run."""
    study = build_study(voxel=voxel)
    backend = BACKENDS[name]()
    t: dict[str, float | None] = {p: None for p in PHASES}
    out = {"backend": name, "voxel": voxel, "seconds": t, "oom": [], "responses": {}, "peaks": {}}

    holder = {}
    t["prepare"] = _clock(lambda: holder.update(an=study.analysis(backend)))
    an = holder["an"]
    out["elements"] = int(an.discretization.grid.n_elements)
    out["dofs"] = int(an.discretization.ndof)
    designs = _designs(study, repeats + 1)
    try:
        t["first"] = _clock(lambda: holder.update(ev=an.run(designs[0])))
    except MemoryError:
        out["oom"].append("first")
        return out
    ev = holder["ev"]
    out["responses"] = {k: float(v) for k, v in ev.responses.items()}
    out["peaks"] = {k: float(v) for k, v in ev.peaks.items()}

    def phase(p, warmup, runs):
        if p not in phases:
            return
        try:
            warmup()
            t[p] = statistics.median(_clock(f) for f in runs)
        except MemoryError:
            out["oom"].append(p)

    phase("shape", lambda: None, [lambda v=v: an.run(v) for v in designs[1:]])
    phase("shape-nograd", lambda: an.run(designs[0], gradients=False),   # compiles that path
          [lambda v=v: an.run(v, gradients=False) for v in designs[1:]])
    dens = _densities(ev.rho, repeats + 1)
    phase("density", lambda: an.run_density(dens[0]),                     # compiles that path
          [lambda r=r: an.run_density(r) for r in dens[1:]])
    return out


def max_rel_diff(r: dict, ref: dict) -> float:
    """Largest relative difference of responses and peaks from ``ref``'s."""
    out = 0.0
    for key in ("responses", "peaks"):
        for k, v in ref[key].items():
            out = max(out, abs(r[key][k] - v) / max(abs(v), 1e-300))
    return out


def profile(name: str, voxel: float, repeats: int, top: int, mode: str) -> str:
    """cProfile of warm runs of one backend; the report as text."""
    study = build_study(voxel=voxel)
    an = study.analysis(BACKENDS[name]())
    designs = _designs(study, repeats + 1)
    ev = an.run(designs[0])
    if mode == "density":
        dens = _densities(ev.rho, repeats + 1)
        an.run_density(dens[0])
        work = lambda: [an.run_density(r) for r in dens[1:]]  # noqa: E731
    else:
        work = lambda: [an.run(v) for v in designs[1:]]       # noqa: E731
    pr = cProfile.Profile()
    pr.enable()
    work()
    pr.disable()
    buf = io.StringIO()
    st = pstats.Stats(pr, stream=buf).strip_dirs()
    buf.write(f"--- {name}, {mode}, voxel {voxel} mm, {repeats} warm runs: by own time ---\n")
    st.sort_stats("tottime").print_stats(top)
    buf.write(f"--- by cumulative time ---\n")
    st.sort_stats("cumulative").print_stats(top)
    return buf.getvalue()


def table(rows: list[dict]) -> str:
    head = (f"{'voxel':>6} {'elements':>9} {'backend':<8}" + "".join(f"{p:>13}" for p in PHASES)
            + f"{'vs numpy':>10}")
    lines = [head, "-" * len(head)]
    by_grid: dict[float, list[dict]] = {}
    for r in rows:
        by_grid.setdefault(r["voxel"], []).append(r)
    for voxel, group in by_grid.items():
        ref = next((r for r in group if r["backend"] == "numpy"), None)
        for r in group:
            cells = ""
            for p in PHASES:
                s = r["seconds"][p]
                r0 = ref["seconds"][p] if ref else None
                rel = f" {s / r0:.1f}x" if s and r0 and r is not ref else ""
                cells += f"{_fmt(s, p in r['oom']) + rel:>13}"
            same = ref and r is not ref and ref["responses"] and r["responses"]
            diff = f"{max_rel_diff(r, ref):.1e}" if same else ""
            cells += f"{diff:>10}"
            lines.append(f"{voxel:>6g} {r['elements']:>9d} {r['backend']:<8}{cells}")
        lines.append("")
    lines.append("Times are seconds (ms below 1 s); 'Nx' is the time relative to numpy;\n"
                 "OOM: out of memory; '-': phase not run.\n"
                 "'vs numpy': largest relative difference of any response or peak from numpy's.")
    return "\n".join(lines)


def _fmt(s: float | None, oom: bool = False) -> str:
    if s is None:
        return "OOM" if oom else "-"
    return f"{s * 1e3:.0f}ms" if s < 1 else f"{s:.2f}s"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backends", nargs="+", default=list(BACKENDS), choices=list(BACKENDS))
    ap.add_argument("--voxels", nargs="+", type=float, default=[8.0, 5.0, 4.0, 2.5],
                    help="element sizes in mm, coarse to fine")
    ap.add_argument("--repeats", type=int, default=3, help="warm runs per phase (median)")
    ap.add_argument("--profile", choices=list(BACKENDS),
                    help="print cProfile hotspots of this backend instead of the comparison")
    ap.add_argument("--mode", choices=["shape", "density"], default="shape",
                    help="what --profile runs")
    ap.add_argument("--top", type=int, default=25, help="rows in the --profile report")
    ap.add_argument("--phases", nargs="+", default=list(PHASES), choices=list(PHASES),
                    help="phases to time (prepare and first always run)")
    ap.add_argument("--json", type=Path, help="also write the results here, after every run")
    args = ap.parse_args(argv)

    if args.profile:
        if not _available(args.profile):
            sys.exit(f"{args.profile} is not installed (try: uv sync --extra jax)")
        print(profile(args.profile, args.voxels[0], args.repeats, args.top, args.mode))
        return

    names = [b for b in args.backends if _available(b)]
    skipped = sorted(set(args.backends) - set(names))
    print(f"{platform.processor() or platform.machine()}, {os.cpu_count()} cores, "
          f"Python {platform.python_version()}, NumPy {np.__version__}"
          + (f", JAX {__import__('jax').__version__}" if jig.JaxBackend.is_available() else ""))
    if skipped:
        print(f"skipped (not installed): {', '.join(skipped)}")
    rows = []
    for voxel in args.voxels:
        for name in names:
            r = bench(name, voxel, args.repeats, args.phases)
            rows.append(r)
            print(f"  {name:<7} voxel {voxel:g} ({r['elements']} elements): "
                  + ", ".join(f"{p} {_fmt(s, p in r['oom'])}" for p, s in r["seconds"].items()),
                  flush=True)
            if args.json:
                args.json.write_text(json.dumps({"python": platform.python_version(),
                                                 "cores": os.cpu_count(), "runs": rows}, indent=2))
    print()
    print(table(rows))


if __name__ == "__main__":
    main()
