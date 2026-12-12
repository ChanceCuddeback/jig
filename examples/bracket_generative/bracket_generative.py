"""The wall bracket again, but defined only by what it must do.

examples/bracket/bracket.py draws a plate, an arm and a strut and lets the optimizer
size them.  Here nothing is drawn.  The part is four M6 bolt holes on the
wall, a pad that carries 3 kN at the far end, and a cable run that must stay
clear.  ``jig.generate`` decides where material goes.

The default goal matches examples/bracket/bracket.py: least mass with peak stress
under yield / 1.5 and tip deflection under 0.6 mm, checked on the generated
shape itself (not just the coarse density model).  ``--goal stiffness``
instead makes it as stiff as possible for at most 100 g.

``--mount`` says how the part is held on the wall:

* ``clamped`` (default): the four bolt faces are rigid clamps.
* ``bolts``: each M6 bolt is a spring of its own axial stiffness (VDI 2230),
  tightened to a preload, holding the face against the wall.  Each bolt's
  tension must stay under its proof load / 1.5, and each face must still
  press on the wall with a residual clamp force, so the joint stays shut.
* ``inserts`` (``--material pla`` only): the screws come through the wall
  into brass heat-set inserts in the part, whose pull-out is limited.

Outputs go to examples/bracket_generative/out/<goal>/ (or --out): part.json (the requirements), shape.json (the generated
design), result.json (responses and history), an STL and plots.  The shape
reloads without re-running the optimization:

    shape = jig.load("examples/bracket_generative/out/mass/shape.json")
    jig.realize(shape, {}, part.domain, resolution=0.5).save_stl("fine.stl")
    jig.verify(part.to_study(shape), {}, voxel=1.0)

Run:  uv run examples/bracket_generative/bracket_generative.py                  (2.5 mm grid, 1 mm check,
                                                                                 about 12 minutes with PARDISO)
      uv run examples/bracket_generative/bracket_generative.py --quick          (5 mm grid, about 1.5 minutes)
      uv run examples/bracket_generative/bracket_generative.py --goal stiffness (about 7 minutes)
      uv run examples/bracket_generative/bracket_generative.py --material pla   (printed PLA, 300 N, about 12 minutes)
      uv run examples/bracket_generative/bracket_generative.py --mount bolts    (bolt springs, preload)
      uv run examples/bracket_generative/bracket_generative.py --material pla --mount inserts
      uv run examples/bracket_generative/bracket_generative.py --backend jax-cg
      uv run examples/bracket_generative/bracket_generative.py --record runs    (watch: uv run jig-view runs)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import jig
from jig import geometry as G

L, W, H = 120.0, 40.0, 80.0          # design space: reach, width, height (mm)
SAFETY_FACTOR = 1.5
MASS_BUDGET = 0.10                    # kg, for --goal stiffness
BOLT = jig.Fastener("M6")             # ISO 4762 socket head, property class 8.8
BOLT_GRADE = "8.8"
# A generic M6 heat-set insert (8 mm across, 12.7 mm long) and a pull-out
# rating to match.  Placeholders: use your insert's datasheet and a test of
# it in your print.
INSERT = dict(size="M6", diameter=8.0, length=12.7)
INSERT_PULL_OUT = 1_500.0             # N
MOUNTS = ("clamped", "bolts", "inserts")


@dataclass(frozen=True)
class Variant:
    """A material and the requirements that suit it."""
    material: jig.ElasticMaterial
    load: float                       # N, down on the pad
    max_deflection: float             # mm at the pad, for --goal mass
    preload: float                    # N per bolt, for --mount bolts
    min_clamp: float                  # N each bolt face must still press with


VARIANTS = {
    # Laser powder-bed aluminium: the reference example.
    # Bolts tightened to about half their proof load (into a tapped wall).
    "alsi10mg": Variant(jig.materials.ALSI10MG_AM, load=3_000.0, max_deflection=0.6,
                        preload=6_000.0, min_clamp=1_000.0),
    # FFF PLA, printed lying on its side (build along y): the layers lie in
    # the xz plane the arm bends in, the rasters run along the arm, and the
    # material stays mirror-symmetric about y.  PLA is ~1/19 as stiff and
    # ~1/5 as strong as AlSi10Mg, so the load is a tenth and the deflection
    # limit looser.  The card is provisional (see materials.py).
    "pla": Variant(jig.materials.PLA_FFF_UNIDIRECTIONAL.oriented(raster="x", build="y"),
                   load=300.0, max_deflection=1.0, preload=600.0, min_clamp=100.0),
}


def mounts(mount: str, v: Variant) -> tuple[list, list]:
    """The four fixings on the wall, and the limits they bring.  The model
    analyses the half y >= 20, so the fixings there (``lr``, ``ur``) stand
    for their mirror images."""
    at = {tag: (0.0, y, z) for tag, y, z in [("ll", 8, 12), ("lr", 32, 12), ("ul", 8, 68),
                                             ("ur", 32, 68)]}
    if mount == "inserts":
        inserts = {tag: jig.HeatSetInsert(f"insert_{tag}", at=p, axis="-x", **INSERT)
                   for tag, p in at.items()}
        return list(inserts.values()), [inserts[t].pull_out() <= INSERT_PULL_OUT / SAFETY_FACTOR
                                        for t in ("lr", "ur")]
    bolt = dict(axis="-x", fastener=BOLT, boss=4.0, depth=8.0)
    if mount == "bolts":
        bolt.update(stiffness=BOLT.axial_stiffness(grip=8.0), preload=v.preload)
    bolts = {tag: jig.BoltHole(f"bolt_{tag}", at=p, **bolt) for tag, p in at.items()}
    limits = []
    if mount == "bolts":
        for t in ("lr", "ur"):
            limits += [bolts[t].tension() <= BOLT.proof_load(BOLT_GRADE) / SAFETY_FACTOR,
                       bolts[t].clamp() >= v.min_clamp]
    return list(bolts.values()), limits


def build_part(voxel: float = 2.5, goal: str = "mass", material: str = "alsi10mg",
               mount: str = "clamped") -> jig.Part:
    v = VARIANTS[material]
    if mount not in MOUNTS:
        raise ValueError(f"mount must be one of {MOUNTS}, not {mount!r}")
    if mount == "inserts" and isinstance(v.material, jig.Material):
        raise ValueError("heat-set inserts go in printed plastic: use --material pla")
    fixings, fixing_limits = mounts(mount, v)
    pad = jig.LoadPad("load_pad", at=(114.0, W / 2, H), normal="+z", size=(12.0, 14.0),
                     force=(0.0, 0.0, -v.load), thickness=4.0)
    cable = jig.KeepOut("cable_run", G.Cylinder((60.0, W / 2, 30.0), 10.0, 2 * W, "y"))

    tip_deflection = jig.Displacement(pad.region, direction=(0, 0, -1), name="tip_deflection")
    # The bolt faces are modelled as clamps, whose edges are stress
    # singularities: leave 10/3 mm (at least one voxel) round supports and
    # loads out.  A fixed distance, so the check grid sees the same constraint.
    # A metal is limited by von Mises stress against its yield strength; a
    # print by its failure index, which knows it is weaker across its layers.
    margin = max(voxel, 10.0 / 3.0)
    if isinstance(v.material, jig.Material):
        stress = jig.MaxVonMises(ignore_near_bcs=margin)
        stress_limit = v.material.yield_strength / SAFETY_FACTOR
    else:
        stress = jig.MaxFailureIndex(ignore_near_bcs=margin)
        stress_limit = 1.0 / SAFETY_FACTOR
    if goal == "mass":
        objective = jig.Minimize(jig.Mass())
        constraints = [stress <= stress_limit, tip_deflection <= v.max_deflection, *fixing_limits]
        monitor = [jig.Compliance()]
    elif goal == "stiffness":
        objective = jig.Minimize(jig.Compliance())
        constraints = [jig.Mass() <= MASS_BUDGET, *fixing_limits]
        monitor = [tip_deflection, stress]
    else:
        raise ValueError(f"goal must be 'mass' or 'stiffness', not {goal!r}")
    return jig.Part(
        name=f"generative_bracket_{goal}" + ("" if material == "alsi10mg" else f"_{material}")
             + ("" if mount == "clamped" else f"_{mount}"),
        domain=jig.Domain(lo=(0, 0, 0), hi=(L, W, H), voxel=voxel, symmetry="y"),
        material=v.material,
        interfaces=[*fixings, pad, cable],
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
    ap.add_argument("--material", default="alsi10mg", choices=sorted(VARIANTS),
                    help="alsi10mg (3 kN, 0.6 mm) | pla (printed on its side, 300 N, 1 mm)")
    ap.add_argument("--mount", default="clamped", choices=MOUNTS,
                    help="clamped (rigid bolt faces) | bolts (bolt springs, preload) | "
                         "inserts (heat-set inserts, pla only)")
    ap.add_argument("--out", default=None,
                    help="output directory (default: out/<goal>, or out/<goal>_<material>, next to this script)")
    ap.add_argument("--record", metavar="DIR", help="record the run's events to DIR/<run id>")
    args = ap.parse_args()
    name = args.goal if args.material == "alsi10mg" else f"{args.goal}_{args.material}"
    name += "" if args.mount == "clamped" else f"_{args.mount}"
    out = Path(args.out) if args.out else Path(__file__).parent / "out" / name
    out.mkdir(parents=True, exist_ok=True)

    # A 2.5 mm density grid makes the thinnest member 6.25 mm (2.5 voxels),
    # about the parametric bracket's 6 mm lower bound.
    voxel = 5.0 if args.quick else 2.5
    part = build_part(voxel, args.goal, args.material, args.mount)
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
