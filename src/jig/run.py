"""``jig-run``: run a part or study from the command line, and watch it.

    uv run jig-run part.json                      # a Part: jig.generate
    uv run jig-run study.json                     # a Study: jig.optimize
    uv run jig-run examples/bracket/bracket.py    # a script with build_part() or build_study()
    uv run jig-run part.json --view               # open jig-view on the run as it goes
    uv run jig-run bracket_generative.py --sweep material=alsi10mg,pla --sweep move=0.025,0.05
                                                  # a sweep: every point, in parallel (jig.sweep)

Every run is recorded (``jig.Recorder``) to ``<out>/runs/<run id>/``, so it
can be replayed later with ``uv run jig-view <out>/runs``.  The results go
to ``<out>`` (default ``out/<name>`` in the current directory): the design
(``shape.json`` or ``values.json``), ``result.json`` and an STL.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from .errors import JigError, ModelError
from .expr import load, load_plugins
from .interfaces import Part
from .study import Study


def load_builder(target):
    """A function of keyword arguments that returns the target's Part or
    Study: a Python file's ``build_part`` or ``build_study``, or, for a JSON
    file, a function whose only argument, ``voxel``, replaces the loaded
    domain's voxel size."""
    path = Path(target)
    if not path.exists():
        raise FileNotFoundError(f"no such file: {path}")
    if path.suffix == ".py":
        return _script_builder(path)

    def build(voxel: float | None = None):
        return load_target(path, voxel)
    return build


def _script_builder(path: Path):
    spec = importlib.util.spec_from_file_location(f"_jig_target_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    # Registered as an import would be: dataclasses (and pickling) look
    # a class's module up in sys.modules.
    sys.modules[spec.name] = module
    sys.path.insert(0, str(path.parent.resolve()))   # let the script import its neighbours
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    build = getattr(module, "build_part", None) or getattr(module, "build_study", None)
    if build is None:
        raise ModelError(f"{path} defines neither build_part() nor build_study()")
    return build


def load_target(target, voxel: float | None = None) -> "Part | Study":
    """A Part or Study from a JSON file (``to_json`` / ``save``) or from a
    Python file defining ``build_part`` or ``build_study``.  ``voxel``
    overrides the analysis grid: it is passed to the builder, or replaces
    the loaded domain's voxel (the loaded object itself is not changed)."""
    path = Path(target)
    if not path.exists():
        raise FileNotFoundError(f"no such file: {path}")
    if path.suffix == ".py":
        build = _script_builder(path)
        obj = build() if voxel is None else build(voxel=voxel)
    else:
        obj = load(path)
        if voxel is not None:
            obj = dataclasses.replace(obj, domain=dataclasses.replace(obj.domain, voxel=voxel))
    if not isinstance(obj, (Part, Study)):
        raise ModelError(f"{path} holds a {type(obj).__name__}, not a Part or Study")
    return obj


def start_viewer(runs: Path) -> subprocess.Popen:
    """``jig-view --next`` on ``runs`` in its own process (its window needs a
    main thread of its own).  Started before the run, it shows that run."""
    try:
        import pyvista  # noqa: F401
    except ImportError:
        raise ImportError("--view needs PyVista, a core dependency: uv sync") from None
    runs.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([sys.executable, "-m", "jig.view", str(runs), "--next"])


def execute(obj, out: Path, backend: str = "auto", check_voxel: float | None = None,
            options: dict | None = None, on_event=None, stl: bool = True):
    """Generate a Part or optimize a Study and write the results to ``out``,
    printing nothing.  ``options`` are keyword arguments of the driver
    (``generate`` or ``optimize``), such as ``maxiter``.  With
    ``check_voxel`` the design is re-analysed on that grid: ``generate``'s
    shape check, or ``verify`` for a Study.

    Returns ``(result, check, mesh)``: ``check`` is the ``verify``
    evaluation of a Study (``None`` for a Part, whose checks are on the
    result, or without ``check_voxel``); ``mesh`` is ``None`` without ``stl``."""
    from .optimize import optimize, verify
    from .topology import generate
    from . import realize

    out.mkdir(parents=True, exist_ok=True)
    (out / ("part.json" if isinstance(obj, Part) else "study.json")).write_text(obj.to_json(indent=2))
    options = dict(options or {})
    check, mesh = None, None
    if isinstance(obj, Part):
        result = generate(obj, backend=backend, check_voxel=check_voxel, on_event=on_event,
                          verbose=False, **options)
        result.shape.save(out / "shape.json")
        if stl:
            mesh = realize(result.shape, {}, obj.domain, resolution=1.0)
    else:
        result = optimize(obj, backend=backend, on_event=on_event, verbose=False, **options)
        (out / "values.json").write_text(json.dumps(result.values, indent=2))
        if check_voxel is not None:
            check = verify(obj, result.values, voxel=check_voxel, backend=backend)
        if stl:
            mesh = realize(obj.geometry, result.values, obj.domain, resolution=1.0)
    (out / "result.json").write_text(json.dumps(result.to_dict(), indent=2))
    if mesh is not None:
        mesh.save_stl(out / f"{obj.name}.stl")
    return result, check, mesh


def run(obj, out: Path, backend: str = "auto", check_voxel: float | None = None,
        maxiter: int | None = None, on_event=None, validate: "float | bool | None" = None):
    """``execute``, printing the run's progress and report: what ``jig-run``
    does for one target.  ``validate``: a Part's body-fitted check
    (``generate(validate=...)``): ``None`` keeps generate's default (on),
    ``False`` skips it, a number is the element size in mm.  Returns the
    result."""
    from .events import ConsoleListener, listeners_from

    listeners = [ConsoleListener(), *listeners_from(on_event, verbose=False)]
    options = {} if maxiter is None else {"maxiter": maxiter}
    if validate is False:
        if isinstance(obj, Part):
            options["validate"] = False
    elif validate is not None:
        if not isinstance(obj, Part):
            raise ModelError("--validate runs generate's body-fitted check, so it needs a Part; "
                             "for a Study, call jig.validate(study, result.values) after optimize")
        options["validate"] = validate
    result, check, mesh = execute(obj, out, backend, check_voxel, options, listeners)
    print(result.report())
    if check is not None:
        print(f"\nCheck on a {check_voxel:g} mm grid:")
        print(check.summary())
    print(f"mesh: {mesh.volume():,.0f} mm^3 -> {out / f'{obj.name}.stl'}")
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="jig-run", description=(
        "Run a Part (jig.generate) or a Study (jig.optimize) from a JSON file or from a "
        "Python file defining build_part() or build_study(); record it and optionally watch it."))
    ap.add_argument("target", help="part.json / study.json, or a .py file with build_part() or build_study()")
    ap.add_argument("--voxel", type=float, metavar="MM", help="analysis grid (default: the target's own)")
    ap.add_argument("--check-voxel", type=float, metavar="MM",
                    help="re-analyse the result on this (finer) grid")
    ap.add_argument("--validate", type=float, metavar="MM",
                    help="a Part: the element size of the body-fitted check, which analyses the "
                         "returned shape on 10-node tetrahedra and judges it on that "
                         "(default: on, at half the analysis voxel)")
    ap.add_argument("--no-validate", action="store_true",
                    help="a Part: skip the body-fitted check")
    ap.add_argument("--backend", default="auto",
                    help="auto | numpy | jax | jax-cg (default: auto, see jig.default_analysis_backend)")
    ap.add_argument("--maxiter", type=int, help="optimizer iterations (default: the driver's own)")
    ap.add_argument("--out", type=Path, help="output directory (default: out/<name>)")
    ap.add_argument("--view", action="store_true", help="watch the run live in jig-view")
    sw = ap.add_argument_group("sweeps", "run the target at many points, in parallel (jig.sweep)")
    sw.add_argument("--sweep", action="append", metavar="NAME=V1,V2,...", default=[],
                    help="sweep a builder argument (a script's, or voxel) or a driver option "
                         "(optimizer, move, check_voxel, ...); repeat to cross several")
    sw.add_argument("--workers", type=int, help="worker processes (default: shared out over the cores)")
    sw.add_argument("--threads", type=int, help="BLAS/MKL threads per worker (default: cores / workers)")
    sw.add_argument("--rerun", action="store_true", help="run points even if their results are in --out")
    args = ap.parse_args(argv)

    try:
        load_plugins()
        return _main_sweep(args) if args.sweep else _main_run(args)
    except USER_ERRORS as e:          # the input is wrong: say what, not where in jig
        print(f"jig-run: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("jig-run: interrupted", file=sys.stderr)
        return 130


# Errors about the input, shown as one line.  Anything else is a bug in jig
# or in the user's script, and keeps its traceback.
USER_ERRORS = (JigError, FileNotFoundError, ImportError)


def _validate_arg(args):
    """``--validate MM`` / ``--no-validate`` as ``run``'s ``validate``."""
    if args.no_validate and args.validate is not None:
        raise ModelError("give --validate MM or --no-validate, not both")
    return False if args.no_validate else args.validate


def _main_run(args) -> int:
    from .recorder import Recorder

    obj = load_target(args.target, args.voxel)
    out = args.out or Path("out") / obj.name
    viewer = start_viewer(out / "runs") if args.view else None
    recorder = Recorder(out / "runs")
    run(obj, out, backend=args.backend, check_voxel=args.check_voxel, maxiter=args.maxiter,
        on_event=recorder, validate=_validate_arg(args))
    print(f"run recorded to {recorder.path}; replay: uv run jig-view {recorder.path}")
    if viewer is not None:
        viewer.wait()                 # keep the window until the user closes it
    return 0


def parse_values(text: str) -> list:
    """``"0.4,0.5,mma"`` -> ``[0.4, 0.5, "mma"]``: ints, floats, else strings."""
    out = []
    for item in text.split(","):
        item = item.strip()
        for cast in (int, float):
            try:
                out.append(cast(item))
                break
            except ValueError:
                pass
        else:
            out.append(item)
    return out


def _main_sweep(args) -> int:
    from .sweep import sweep

    if args.view:
        raise ModelError("--view watches one run; replay a sweep's runs with jig-view <out>/runs")
    over = {}
    for spec in args.sweep:
        name, sep, values = spec.partition("=")
        if not sep or not name.strip() or not values.strip():
            raise ModelError(f"--sweep takes NAME=V1,V2,..., got {spec!r}")
        over[name.strip()] = parse_values(values)
    build = load_builder(args.target)
    if args.voxel is not None and "voxel" not in over:
        over["voxel"] = [args.voxel]
    out = args.out or Path("out") / f"{Path(args.target).stem}_sweep"

    def show(row):
        point = ", ".join(f"{k}={v}" for k, v in row["labels"].items())
        if row["status"] == "error":
            print(f"[{point}] error: {row['message']}", flush=True)
            return
        o = row["objective"]
        took = " (cached)" if row.get("cached") else f", {row['seconds']:.0f} s"
        print(f"[{point}] {o['label']} {o['value']:.4g}, "
              f"{'feasible' if row['feasible'] else 'INFEASIBLE'} on the {row['judged_on']}"
              f"{took}", flush=True)

    options = {} if args.maxiter is None else {"maxiter": args.maxiter}
    validate = _validate_arg(args)
    if validate is not None:
        options["validate"] = validate   # generate's; a Study's point reports the error
    result = sweep(build, over, out, check_voxel=args.check_voxel, backend=args.backend,
                   options=options, workers=args.workers, threads=args.threads,
                   rerun=args.rerun, on_point=show)
    print()
    print(result.table())
    best = result.best()
    if best is not None:
        point = ", ".join(f"{k}={v}" for k, v in best["labels"].items())
        print(f"\nbest feasible: {point} ({best['objective']['label']} "
              f"{best['objective']['value']:.4g}) -> {best['dir']}")
    print(f"\n{len(result.rows)} points in {result.seconds:.0f} s; summary: {out / 'summary.csv'}; "
          f"replay any run: uv run jig-view {out / 'runs'}")
    return 0 if all(r["status"] != "error" for r in result.rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
