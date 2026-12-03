"""The wall bracket again, but defined only by what it must do.

examples/bracket.py draws a plate, an arm and a strut and lets the optimizer
size them.  Here nothing is drawn.  The part is four M6 bolt holes on the
wall, a pad that carries 3 kN at the far end, and a cable run that must stay
clear.  ``fw.generate`` decides where material goes.

Outputs (in --out): part.json (the requirements), shape.json (the generated
design), result.json (responses and history), an STL and plots.  The shape
reloads without re-running the optimization:

    shape = fw.load("out/bracket_generative/shape.json")
    fw.realize(shape, {}, part.domain, resolution=0.5).save_stl("fine.stl")
    fw.verify(part.to_study(shape), {}, voxel=2.0)

Run:  uv run examples/bracket_generative.py               (about 12 minutes)
      uv run examples/bracket_generative.py --quick       (coarse grid, about 40 s)
      uv run examples/bracket_generative.py --backend jax
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import formwork as fw
from formwork import geometry as G

L, W, H = 120.0, 40.0, 80.0          # design space: reach, width, height (mm)
LOAD_N = 3_000.0
MATERIAL = fw.materials.ALSI10MG_AM
MASS_BUDGET = 0.10                    # kg (the sized parametric bracket is 0.135 kg)


def build_part(voxel: float = 10.0 / 3.0) -> fw.Part:
    bolts = [fw.BoltHole(f"bolt_{tag}", at=(0.0, y, z), axis="-x", size="M6", boss=4.0, depth=8.0)
             for tag, y, z in [("ll", 8, 12), ("lr", 32, 12), ("ul", 8, 68), ("ur", 32, 68)]]
    pad = fw.LoadPad("load_pad", at=(114.0, W / 2, H), normal="+z", size=(12.0, 14.0),
                     force=(0.0, 0.0, -LOAD_N), thickness=4.0)
    cable = fw.KeepOut("cable_run", G.Cylinder((60.0, W / 2, 30.0), 10.0, 2 * W, "y"))

    tip_deflection = fw.Displacement(pad.region, direction=(0, 0, -1), name="tip_deflection")
    return fw.Part(
        name="generative_bracket",
        domain=fw.Domain(lo=(0, 0, 0), hi=(L, W, H), voxel=voxel, symmetry="y"),
        material=MATERIAL,
        interfaces=[*bolts, pad, cable],
        process=fw.Process(min_feature=2.5 * voxel),
        objective=fw.Minimize(fw.Compliance()),
        constraints=[fw.Mass() <= MASS_BUDGET],
        monitor=[tip_deflection, fw.MaxVonMises()],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--backend", default="numpy", help="numpy | jax")
    ap.add_argument("--out", default="out/bracket_generative")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    voxel = 5.0 if args.quick else 10.0 / 3.0
    part = build_part(voxel)
    (out / "part.json").write_text(part.to_json(indent=2))

    result = fw.generate(part, backend=args.backend,
                         maxiter=80 if args.quick else 200, beta_every=20 if args.quick else 40)
    print(result.report())
    shape_path = result.shape.save(out / "shape.json")
    print(f"shape: {shape_path.stat().st_size / 1e6:.1f} MB -> {shape_path}")

    # The density field is not the part: re-analyse the generated shape.
    check = result.check(voxel=2.5)
    print("\nRe-analysis of the generated shape at 2.5 mm:")
    print(check.summary())
    (out / "result.json").write_text(json.dumps(
        {**result.to_dict(), "check": check.responses}, indent=2))

    mesh = fw.realize(result.shape, {}, part.domain, resolution=1.0)
    mesh.save_stl(out / "bracket_generative.stl")
    print(f"mesh: {mesh.volume():,.0f} mm^3 -> {out / 'bracket_generative.stl'}")

    try:
        from formwork import viz
        viz.render_generated(result, out / "bracket_generative.png", mesh=mesh)
        viz.plot_generation_history(result, out / "bracket_generative_history.png")
    except ImportError as e:
        print("skipping plots:", e)


if __name__ == "__main__":
    main()
