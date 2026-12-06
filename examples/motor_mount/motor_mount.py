"""A mount for a geared servo motor on a vehicle: four load cases at once.

A 10 kg servo motor (90 mm frame) with a planetary gearbox bolts by its
90 mm square flange to the outside face of the mount.  The mount bolts to a
frame rail below it with four M8 bolts.  The motor and gearbox reach 110 mm
past the flange to their centre of mass, so every load reaches the mount as
a force *and* a moment at the flange: ``LoadPad(about=...)`` carries each
case as a remote load at the centre of mass (theory manual §3.4).

The mount is sized the way vehicle equipment is: for load factors at the
centre of mass, one case per direction, plus the gearbox's peak torque
reaction (an emergency stop) about the motor axis:

    vertical   5 g down (bumps)
    fore_aft   3 g along the motor axis (braking), plus 1 g down
    lateral    3 g sideways (cornering), plus 1 g down
    torque     150 N*m about the motor axis, plus 1 g down

The stress limit holds in the worst case.  The motor's centre of mass may
move at most 0.1 mm in the direction of each of the three translational
cases (gear and belt alignment): ``Displacement(point=CG)`` reads it as if
the motor were rigid, so the flange's rotation counts, times the 110 mm arm.
``--cases vertical`` generates the same mount for the vertical case alone,
the usual single-load setup, and then checks it against all four.

The lateral and torque cases are not mirror-symmetric, so the whole mount
is analysed (no ``symmetry``).

Outputs go to examples/motor_mount/out/<cases>/ (or --out): part.json,
shape.json, result.json, cases.json (every case on the shape), an STL and
plots.

Run:  uv run examples/motor_mount/motor_mount.py                  (3.3 mm grid, 2 mm check, about 40 min)
      uv run examples/motor_mount/motor_mount.py --quick          (5 mm grid, 2.5 mm check, about 12 min)
      uv run examples/motor_mount/motor_mount.py --cases vertical (designed for gravity alone, about 15 min)
      uv run examples/motor_mount/motor_mount.py --record runs    (watch: uv run jig-view runs)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jig

L, W, H = 75.0, 100.0, 110.0         # design space: reach from the rail, width, height (mm)
FLANGE = (L, W / 2, 60.0)            # centre of the motor flange on the outside face
CG = (L + 110.0, W / 2, 60.0)       # motor + gearbox centre of mass, 110 mm out
MOTOR_KG = 10.0
G = 9.81 * MOTOR_KG                  # N per g
PEAK_TORQUE = 150_000.0              # N*mm, gearbox emergency-stop torque about the motor axis
SAFETY_FACTOR = 1.5
MAX_MOTOR_MOVE = 0.10               # mm, in each translational case

FORCES = {
    "vertical": (0.0, 0.0, -5 * G),
    "fore_aft": (3 * G, 0.0, -G),
    "lateral": (0.0, 3 * G, -G),
    "torque": (0.0, 0.0, -G),
}
MOMENTS = {"torque": (PEAK_TORQUE, 0.0, 0.0)}
# The direction each translational case moves the motor.
MOVES = {"vertical": (0, 0, -1), "fore_aft": (1, 0, 0), "lateral": (0, 1, 0)}


def flange(cases) -> jig.LoadPad:
    """The motor flange: a 90 mm square pad on the outside face."""
    return jig.LoadPad("flange", at=FLANGE, normal="+x", size=(90.0, 90.0), thickness=4.0,
                       force={c: FORCES[c] for c in cases},
                       moment={c: MOMENTS[c] for c in cases if c in MOMENTS}, about=CG)


def per_case_responses(pad: jig.LoadPad, cases, margin: float) -> tuple[list, list]:
    """Each case's peak stress and motor movement."""
    stress = [jig.MaxVonMises(ignore_near_bcs=margin, case=c) for c in cases]
    moves = [jig.Displacement(pad.region, MOVES[c], case=c, name=f"motor_move[{c}]", point=CG)
             for c in cases if c in MOVES]
    return stress, moves


def build_part(voxel: float = 10.0 / 3.0, cases=tuple(FORCES), monitor_all: bool = False) -> jig.Part:
    """The mount, designed for ``cases``.  With ``monitor_all`` every case's
    stress and motor movement is reported too (for checking a design)."""
    cases = tuple(cases)
    bolts = [jig.BoltHole(f"bolt_{i}", at=(x, y, 0.0), axis="-z", size="M8", boss=4.0, depth=8.0)
             for i, (x, y) in enumerate([(12, 12), (12, 88), (52, 12), (52, 88)])]
    pad = flange(FORCES if monitor_all else cases)
    # Leave 10/3 mm round the bolt faces and the flange out of the stress
    # responses: rigid clamps and nodal loads are singular at their edges.
    margin = max(voxel, 10.0 / 3.0)
    material = jig.materials.ALSI10MG_AM
    stress = jig.MaxVonMises(ignore_near_bcs=margin, name="peak_stress")    # worst case
    _, moves = per_case_responses(pad, cases, margin)
    monitor = [jig.Compliance()]
    if monitor_all:
        s, m = per_case_responses(pad, FORCES, margin)
        monitor += s + [r for r in m if r.label not in {x.label for x in moves}]
    return jig.Part(
        name="motor_mount_" + ("all" if set(cases) == set(FORCES) else "_".join(cases)),
        domain=jig.Domain(lo=(0, 0, 0), hi=(L, W, H), voxel=voxel),
        material=material,
        interfaces=[*bolts, pad],
        process=jig.Process(min_feature=2.5 * voxel),
        objective=jig.Minimize(jig.Mass()),
        constraints=[stress <= material.yield_strength / SAFETY_FACTOR,
                     *[m <= MAX_MOTOR_MOVE for m in moves]],
        monitor=monitor,
    )


def check_every_case(shape, voxel: float, check: float, backend: str) -> dict:
    """The generated shape under all four cases, whatever it was designed
    for, on the ``check`` grid.  The part is built at the design ``voxel`` so
    its stress responses leave out the same zone as ``generate``'s check."""
    ev = jig.verify(build_part(voxel, monitor_all=True).to_study(shape), {}, voxel=check,
                    backend=backend)
    rows = {}
    for c in FORCES:
        rows[c] = {"peak_stress": ev.responses[f"max_von_mises[{c}]"],
                   "motor_move": ev.responses.get(f"motor_move[{c}]")}
    rows["mass"] = ev.responses["mass"]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--cases", default="all", choices=["all", "vertical"],
                    help="all four load cases (default) | vertical alone")
    ap.add_argument("--backend", default="auto",
                    help="auto (numpy + PARDISO, else jax-cg, else numpy) | numpy | jax | jax-cg")
    ap.add_argument("--out", default=None, help="output directory (default: out/<cases> next to this script)")
    ap.add_argument("--record", metavar="DIR", help="record the run's events to DIR/<run id>")
    args = ap.parse_args()
    out = Path(args.out) if args.out else Path(__file__).parent / "out" / args.cases
    out.mkdir(parents=True, exist_ok=True)

    voxel, check = (5.0, 2.5) if args.quick else (10.0 / 3.0, 2.0)
    cases = tuple(FORCES) if args.cases == "all" else ("vertical",)
    part = build_part(voxel, cases)
    (out / "part.json").write_text(part.to_json(indent=2))

    result = jig.generate(part, backend=args.backend,
                          maxiter=120 if args.quick else 200, beta_every=20 if args.quick else 40,
                          check_voxel=check,
                          on_event=jig.Recorder(args.record) if args.record else None)
    print(result.report())
    result.shape.save(out / "shape.json")
    (out / "result.json").write_text(json.dumps(result.to_dict(), indent=2))

    rows = check_every_case(result.shape, voxel, check, args.backend)
    limit = jig.materials.ALSI10MG_AM.yield_strength / SAFETY_FACTOR
    print(f"\nEvery load case, on the generated shape at {check:g} mm "
          f"(mass {rows['mass'] * 1000:.0f} g):")
    print(f"  {'case':10s} {'peak stress':>16s} {'motor move':>18s}")
    for c in FORCES:
        r = rows[c]
        s_ok = "ok" if r["peak_stress"] <= limit else "FAILS"
        move = "" if r["motor_move"] is None else (
            f"{r['motor_move']:.3f} mm " + ("ok" if r["motor_move"] <= MAX_MOTOR_MOVE else "FAILS"))
        print(f"  {c:10s} {r['peak_stress']:9.1f} MPa {s_ok:5s} {move:>18s}")
    print(f"  limits: {limit:.0f} MPa, {MAX_MOTOR_MOVE} mm")
    (out / "cases.json").write_text(json.dumps(rows, indent=2))

    mesh = jig.realize(result.shape, {}, part.domain, resolution=1.0)
    mesh.save_stl(out / "motor_mount.stl")
    print(f"mesh: {mesh.volume():,.0f} mm^3 -> {out / 'motor_mount.stl'}")
    try:
        from jig import viz
        viz.render_generated(result, out / "motor_mount.png", mesh=mesh)
        viz.plot_generation_history(result, out / "motor_mount_history.png")
    except ImportError as e:
        print("skipping plots:", e)


if __name__ == "__main__":
    main()
