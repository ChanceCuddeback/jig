"""Wall-mounted cantilever bracket.

A vertical plate bolts to a wall (x = 0).  A horizontal arm carries a
downward load at its tip.  A diagonal strut (gusset) runs from the plate to
the underside of the arm.  The optimizer chooses six dimensions to minimise
mass, subject to a stress limit and a tip-deflection limit.

Everything below the imports is a *declaration*: there are no modelling
steps, only a description of the part and what it must do.

Outputs go to examples/bracket/out/ (or --out): study.json, result.json,
STLs of the initial and optimized designs, and plots.

Run:  uv run examples/bracket/bracket.py                   (1.5 mm grid, checked and corrected at 1 mm: 10 to 30 minutes
                                                            with PARDISO)
      uv run examples/bracket/bracket.py --quick           (coarse grid, under a minute)
      uv run examples/bracket/bracket.py --backend jax-cg  (same study on the JAX CG backend)
      uv run examples/bracket/bracket.py --record runs     (also record the run; watch it with
                                                            `uv run jig-view runs`)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jig
from jig import geometry as G

# --- fixed envelope (mm) -----------------------------------------------------
L, W, H = 120.0, 40.0, 80.0          # arm reach, bracket width, plate height
LOAD_N = 3_000.0                      # downward tip load
MATERIAL = jig.materials.ALSI10MG_AM
SAFETY_FACTOR = 1.5


def build_study(voxel: float = 10.0 / 3.0, blend: float = 8.0) -> jig.Study:
    # --- design parameters: value, bounds, meaning ---------------------------
    # Lower bounds stay >= 1.5 voxels so every feature is resolved by the FE grid.
    t_plate = jig.Param("plate_thickness", 8.0, (6.0, 16.0), description="wall plate thickness")
    t_arm = jig.Param("arm_thickness", 12.0, (6.0, 20.0), description="arm depth")
    w_arm = jig.Param("arm_width", 30.0, (12.0, 40.0), description="arm width")
    r_strut = jig.Param("strut_radius", 7.0, (4.0, 14.0), description="gusset radius")
    z_strut = jig.Param("strut_wall_height", 25.0, (10.0, 60.0), description="gusset foot height on plate")
    x_strut = jig.Param("strut_arm_reach", 80.0, (30.0, 112.0), description="gusset head position on arm")

    # --- geometry --------------------------------------------------------------
    plate = G.box_between((0, 0, 0), (t_plate, W, H))
    arm = G.box_between((0, W / 2 - w_arm / 2, H - t_arm), (L, W / 2 + w_arm / 2, H))
    strut = G.Capsule(a=(t_plate * 0.5, W / 2, z_strut),
                      b=(x_strut, W / 2, H - t_arm * 0.5),
                      radius=r_strut)
    # An 8 mm blend: with 4 mm the peak sat in the concave blend at the arm
    # root and scattered from 132 to 167 MPa between grids, never converging.
    bracket = G.union(plate, arm, strut, blend=blend)
    # The strut's rounded ends reach past the wall face and the arm's top: trim
    # them flush, so the part bolts flat and the load pad is level.
    bracket = G.Intersection(bracket, G.box_between((0, 0, 0), (L, W, H)))

    # --- where it is held and loaded (regions are shapes, not faces) -------------
    # Four M6 bolts at y = W/2 +/- 12, z = 12 and 68: clamped pads on the back face.
    # The plate must carry load from the strut and arm out to these pads.
    # Both pads of a row are declared: the study describes the whole part, and
    # symmetry="y" only lets the solver analyse half of it.
    def bolt_pad(name, z):
        return jig.Region(name, G.union(
            G.box_between((-1, W / 2 + 7, z - 5), (0.5, W / 2 + 17, z + 5)),
            G.box_between((-1, W / 2 - 17, z - 5), (0.5, W / 2 - 7, z + 5))))

    bolts_low, bolts_high = bolt_pad("bolts_low", 12.0), bolt_pad("bolts_high", 68.0)
    tip = jig.Region("tip", G.box_between((L - 10, W / 2 - 6, H - 0.5), (L + 1, W / 2 + 6, H + 1)))

    deflection = jig.Displacement(region=tip, direction=(0, 0, -1), name="tip_deflection")

    return jig.Study(
        name="wall_bracket",
        geometry=bracket,
        material=MATERIAL,
        domain=jig.Domain(lo=(0, 0, 0), hi=(L, W, H), voxel=voxel, symmetry="y"),
        supports=[jig.Fixed(bolts_low), jig.Fixed(bolts_high)],
        loads=[jig.Force(tip, (0, 0, -LOAD_N))],
        objective=jig.Minimize(jig.Mass()),
        constraints=[
            # The bolt pads are rigid clamps, whose edges are stress
            # singularities: leave 10/3 mm round supports and loads out (a
            # fixed distance, so the 2 mm check means the same thing).
            jig.MaxVonMises(ignore_near_bcs=10 / 3) <= MATERIAL.yield_strength / SAFETY_FACTOR,
            deflection <= 0.6,
        ],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="coarse grid, few iterations")
    ap.add_argument("--out", default=Path(__file__).parent / "out")
    ap.add_argument("--backend", default="auto",
                    help="analysis backend: auto (numpy + PARDISO, else jax-cg, else numpy) | numpy | jax | jax-cg")
    ap.add_argument("--record", metavar="DIR", help="record the run's events to DIR/<run id>")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1.5 mm puts 4 voxels through the thinnest member the bounds allow (6 mm)
    # and 5 across the 8 mm blend: the resolution at which the validation
    # cases read within a few percent (README, "Analysis model").  The check
    # at 1.0 mm puts 6 voxels through that member and 8 across the blend.
    study = build_study(voxel=4.0 if args.quick else 1.5)
    (out / "study.json").write_text(study.to_json(indent=2))

    # Optimizers drive a design onto its limits, where the optimization
    # grid's few percent of error decide pass or fail: check each optimum on a
    # finer grid, and tighten any limit it reads over before optimizing on.
    backend = args.backend
    result = jig.optimize(study, rounds=1 if args.quick else 3,
                         maxiter=15 if args.quick else 40, verbose=True, backend=backend,
                         check_voxel=2.5 if args.quick else 1.0, check_rounds=2,
                         on_event=jig.Recorder(args.record) if args.record else None)
    print(result.report())
    (out / "result.json").write_text(json.dumps(result.to_dict(), indent=2))

    # Realize initial and optimized designs as watertight meshes.
    for tag, vals in [("initial", study.initial_values()), ("optimized", result.values)]:
        mesh = jig.realize(study.geometry, vals, study.domain, resolution=1.0)
        mesh.save_stl(out / f"bracket_{tag}.stl")
        print(f"{tag}: {mesh.volume():,.0f} mm^3 -> {out / f'bracket_{tag}.stl'}")

    try:
        from jig import viz
        viz.render_comparison(study, result, out / "bracket_comparison.png")
        viz.plot_history(result, out / "bracket_history.png")
        viz.plot_stress(study, result, out / "bracket_stress.png")
    except ImportError as e:  # matplotlib missing
        print("skipping plots:", e)


if __name__ == "__main__":
    main()
