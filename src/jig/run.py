"""``jig-run``: run a part or study from the command line, and watch it.

    uv run jig-run part.json                      # a Part: jig.generate
    uv run jig-run study.json                     # a Study: jig.optimize
    uv run jig-run examples/bracket/bracket.py    # a script with build_part() or build_study()
    uv run jig-run part.json --view               # open jig-view on the run as it goes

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

from .expr import load
from .interfaces import Part
from .study import Study


def load_target(target, voxel: float | None = None) -> "Part | Study":
    """A Part or Study from a JSON file (``to_json`` / ``save``) or from a
    Python file defining ``build_part`` or ``build_study``.  ``voxel``
    overrides the analysis grid: it is passed to the builder, or replaces
    the loaded domain's voxel (the loaded object itself is not changed)."""
    path = Path(target)
    if not path.exists():
        raise FileNotFoundError(f"no such file: {path}")
    if path.suffix == ".py":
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
            raise ValueError(f"{path} defines neither build_part() nor build_study()")
        obj = build() if voxel is None else build(voxel=voxel)
    else:
        obj = load(path)
        if voxel is not None:
            obj = dataclasses.replace(obj, domain=dataclasses.replace(obj.domain, voxel=voxel))
    if not isinstance(obj, (Part, Study)):
        raise ValueError(f"{path} holds a {type(obj).__name__}, not a Part or Study")
    return obj


def start_viewer(runs: Path) -> subprocess.Popen:
    """``jig-view --next`` on ``runs`` in its own process (its window needs a
    main thread of its own).  Started before the run, it shows that run."""
    try:
        import pyvista  # noqa: F401
    except ImportError:
        raise ImportError("--view needs the viewer: uv sync --extra view") from None
    runs.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen([sys.executable, "-m", "jig.view", str(runs), "--next"])


def run(obj, out: Path, backend: str = "auto", check_voxel: float | None = None,
        maxiter: int | None = None, on_event=None):
    """Generate a Part or optimize a Study, write the results to ``out`` and
    return the result.  With ``check_voxel`` the design is re-analysed on that
    grid (``generate``'s shape check, or ``verify`` for a Study)."""
    from .optimize import optimize, verify
    from .topology import generate
    from . import realize

    out.mkdir(parents=True, exist_ok=True)
    (out / ("part.json" if isinstance(obj, Part) else "study.json")).write_text(obj.to_json(indent=2))
    extra = {} if maxiter is None else {"maxiter": maxiter}

    if isinstance(obj, Part):
        result = generate(obj, backend=backend, check_voxel=check_voxel, on_event=on_event, **extra)
        print(result.report())
        result.shape.save(out / "shape.json")
        mesh = realize(result.shape, {}, obj.domain, resolution=1.0)
    else:
        result = optimize(obj, backend=backend, on_event=on_event, **extra)
        print(result.report())
        (out / "values.json").write_text(json.dumps(result.values, indent=2))
        if check_voxel is not None:
            fine = verify(obj, result.values, voxel=check_voxel, backend=backend)
            print(f"\nCheck on a {check_voxel:g} mm grid:")
            print(fine.summary())
        mesh = realize(obj.geometry, result.values, obj.domain, resolution=1.0)
    (out / "result.json").write_text(json.dumps(result.to_dict(), indent=2))
    mesh.save_stl(out / f"{obj.name}.stl")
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
    ap.add_argument("--backend", default="auto",
                    help="auto | numpy | jax | jax-cg (default: auto, see jig.default_analysis_backend)")
    ap.add_argument("--maxiter", type=int, help="optimizer iterations (default: the driver's own)")
    ap.add_argument("--out", type=Path, help="output directory (default: out/<name>)")
    ap.add_argument("--view", action="store_true", help="watch the run live in jig-view")
    args = ap.parse_args(argv)

    from .recorder import Recorder

    try:
        obj = load_target(args.target, args.voxel)
        out = args.out or Path("out") / obj.name
        viewer = start_viewer(out / "runs") if args.view else None
    except (FileNotFoundError, ValueError, ImportError) as e:
        print(f"jig-run: {e}", file=sys.stderr)
        return 1

    recorder = Recorder(out / "runs")
    run(obj, out, backend=args.backend, check_voxel=args.check_voxel, maxiter=args.maxiter,
        on_event=recorder)
    print(f"run recorded to {recorder.path}; replay: uv run jig-view {recorder.path}")
    if viewer is not None:
        viewer.wait()                 # keep the window until the user closes it
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
