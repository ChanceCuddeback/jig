"""The wall bracket again, but defined only by what it must do.

examples/bracket/bracket.py draws a plate, an arm and a strut and lets the optimizer
size them.  Here nothing is drawn.  The part is four M6 bolt holes on the
wall, a pad that carries 3 kN at the far end, and a cable run that must stay
clear.  ``jig.generate`` decides where material goes.

The default goal matches examples/bracket/bracket.py: least mass with peak stress
under yield / 1.5 and tip deflection under 0.6 mm, checked on the generated
shape itself (not just the coarse density model).  ``--goal stiffness``
instead makes it as stiff as possible for at most 100 g.

Outputs go to examples/bracket_generative/out/<goal>/ (or --out): part.json (the requirements), shape.json (the generated
design), result.json (responses and history), an STL and plots.  The shape
reloads without re-running the optimization:

    shape = jig.load("examples/bracket_generative/out/mass/shape.json")
    jig.realize(shape, {}, part.domain, resolution=0.5).save_stl("fine.stl")
    jig.verify(part.to_study(shape), {}, voxel=1.0)

Run:  uv run examples/bracket_generative/bracket_generative.py                  (2.5 mm grid, 1 mm check,
                                                                                 about 13 minutes with PARDISO)
      uv run examples/bracket_generative/bracket_generative.py --quick          (5 mm grid, under a minute)
      uv run examples/bracket_generative/bracket_generative.py --goal stiffness (about 5 minutes)
      uv run examples/bracket_generative/bracket_generative.py --backend jax-cg
      uv run examples/bracket_generative/bracket_generative.py --record runs    (watch: uv run jig-view runs)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jig
from jig import geometry as G

L, W, H = 120.0, 40.0, 80.0          # design space: reach, width, height (mm)
LOAD_N = 3_000.0
MATERIAL = jig.materials.ALSI10MG_AM
SAFETY_FACTOR = 1.5
MASS_BUDGET = 0.10                    # kg, for --goal stiffness


def build_part(voxel: float = 2.5, goal: str = "mass") -> jig.Part:
    bolts = [jig.BoltHole(f"bolt_{tag}", at=(0.0, y, z), axis="-x", size="M6", boss=4.0, depth=8.0)
             for tag, y, z in [("ll", 8, 12), ("lr", 32, 12), ("ul", 8, 68), ("ur", 32, 68)]]
    pad = jig.LoadPad("load_pad", at=(114.0, W / 2, H), normal="+z", size=(12.0, 14.0),
                     force=(0.0, 0.0, -LOAD_N), thickness=4.0)
    cable = jig.KeepOut("cable_run", G.Cylinder((60.0, W / 2, 30.0), 10.0, 2 * W, "y"))

    tip_deflection = jig.Displacement(pad.region, direction=(0, 0, -1), name="tip_deflection")
    # The bolt faces are modelled as rigid clamps, whose edges are stress
    # singularities: leave 10/3 mm (at least one voxel) round supports and
    # loads out.  A fixed distance, so the check grid sees the same constraint.
    stress = jig.MaxVonMises(ignore_near_bcs=max(voxel, 10.0 / 3.0))
    if goal == "mass":
        objective = jig.Minimize(jig.Mass())
        constraints = [stress <= MATERIAL.yield_strength / SAFETY_FACTOR, tip_deflection <= 0.6]
        monitor = [jig.Compliance()]
    elif goal == "stiffness":
        objective = jig.Minimize(jig.Compliance())
        constraints = [jig.Mass() <= MASS_BUDGET]
        monitor = [tip_deflection, stress]
    else:
        raise ValueError(f"goal must be 'mass' or 'stiffness', not {goal!r}")
    return jig.Part(
        name=f"generative_bracket_{goal}",
        domain=jig.Domain(lo=(0, 0, 0), hi=(L, W, H), voxel=voxel, symmetry="y"),
        material=MATERIAL,
        interfaces=[*bolts, pad, cable],
        process=jig.Process(min_feature=2.5 * voxel),
        objective=objective,
        constraints=constraints,
        monitor=monitor,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--backend", default="auto",
                    help="auto (numpy + PARDISO, else jax-cg, else numpy) | numpy | jax | jax-cg")
    ap.add_argument("--goal", default="mass", help="mass (stress + deflection limits) | stiffness")
    ap.add_argument("--out", default=None, help="output directory (default: out/<goal> next to this script)")
    ap.add_argument("--record", metavar="DIR", help="record the run's events to DIR/<run id>")
    args = ap.parse_args()
    out = Path(args.out) if args.out else Path(__file__).parent / "out" / args.goal
    out.mkdir(parents=True, exist_ok=True)

    # A 2.5 mm density grid makes the thinnest member 6.25 mm (2.5 voxels),
    # about the parametric bracket's 6 mm lower bound.
    voxel = 5.0 if args.quick else 2.5
    part = build_part(voxel, args.goal)
    (out / "part.json").write_text(part.to_json(indent=2))

    # The density model is not the part: re-analyse the generated shape on a
    # finer grid, and re-aim the model until the shape meets the limits.
    result = jig.generate(part, backend=args.backend,
                         maxiter=120 if args.quick else 200, beta_every=20 if args.quick else 40,
                         # 1.0 mm puts 6 voxels through the thinnest member, where the
                         # validation cases read stress within a few percent.
                         check_voxel=2.5 if args.quick else 1.0,
                         on_event=jig.Recorder(args.record) if args.record else None)
    print(result.report())
    shape_path = result.shape.save(out / "shape.json")
    print(f"shape: {shape_path.stat().st_size / 1e6:.1f} MB -> {shape_path}")
    (out / "result.json").write_text(json.dumps(result.to_dict(), indent=2))

    mesh = jig.realize(result.shape, {}, part.domain, resolution=1.0)
    mesh.save_stl(out / "bracket_generative.stl")
    print(f"mesh: {mesh.volume():,.0f} mm^3 -> {out / 'bracket_generative.stl'}")

    try:
        from jig import viz
        viz.render_generated(result, out / "bracket_generative.png", mesh=mesh)
        viz.plot_generation_history(result, out / "bracket_generative_history.png")
    except ImportError as e:
        print("skipping plots:", e)


if __name__ == "__main__":
    main()
