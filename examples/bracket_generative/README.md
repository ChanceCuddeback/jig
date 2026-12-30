# Generative bracket

The [wall bracket](../bracket/) again, but defined only by what it must do.
Nothing is drawn: the part is four M6 `BoltHole`s on the wall, a `LoadPad`
that carries 3 kN at the far end, and a cable-run `KeepOut`. `jig.generate`
decides where material goes, then checks the generated shape on a finer grid.

## Run

```bash
uv run examples/bracket_generative/bracket_generative.py                   # 2.5 mm grid, checked at 1 mm, about 12 min
uv run examples/bracket_generative/bracket_generative.py --quick           # 5 mm grid, checked at 2.5 mm, about 1.5 min
uv run examples/bracket_generative/bracket_generative.py --goal stiffness  # stiffest part for at most 100 g, about 7 min
uv run examples/bracket_generative/bracket_generative.py --material pla    # printed PLA, 300 N, about 12 min
uv run examples/bracket_generative/bracket_generative.py --mount bolts     # bolt springs and preload, about 18 min
uv run examples/bracket_generative/bracket_generative.py --material pla --mount inserts  # heat-set inserts, about 15 min
```

The times are for the default backend with the `pardiso` extra installed
(`uv sync --extra pardiso`): `numpy` with PARDISO. Without it, `numpy`
falls back to SuperLU, whose factor of the 1 mm check grid (192,000
elements) may not fit in memory; pass `check_voxel=1.5` or coarser there.

Outputs go to `out/<goal>/` next to the script (`out/<goal>_pla/` for PLA, with `_bolts` or `_inserts` after it for a mount;
`--out` to change it). They
are not committed; run the example to get them.

| File | Contents |
|---|---|
| `part.json` | The requirements: interfaces, goal, limits |
| `shape.json` | The generated design, reloadable with `jig.load` |
| `result.json` | Responses on the shape and the run history |
| `bracket_generative.stl` | The shape as a watertight mesh, holes exact |
| `bracket_generative.png` | A render of the shape |
| `bracket_generative_history.png` | Objective and constraints per iteration and round |

The shape reloads without re-running the optimization:

```python
shape = jig.load("examples/bracket_generative/out/mass/shape.json")
jig.realize(shape, {}, part.domain, resolution=0.5).save_stl("fine.stl")
jig.verify(part.to_study(shape), {}, voxel=1.0)
```

## Result

Same load case and limits as the [parametric bracket](../bracket/) (AlSi10Mg, 3 kN at
the arm tip, four M6 bolts on the wall, peak von Mises ≤ 133 MPa = yield / 1.5,
tip deflection ≤ 0.6 mm, least mass), but nothing is drawn: four
`BoltHole`s, a `LoadPad` and a cable-run `KeepOut`. 2.5 mm density grid
(thinnest member `min_feature` = 6.25 mm), 380 MMA iterations with the shape
checked at 1 mm in four rounds, then the body-fitted check: 12 minutes on
`numpy` with PARDISO, 7.2 of them in the optimization and 4.8 in the
body-fitted check.

The 1 mm check puts 6 voxels through the thinnest member, the resolution at
which the validation cases read stress within a few percent (README,
"Analysis model"). The body-fitted check (`generate(validate=...)`, on by
default) then meshes the shape with 10-node tetrahedra and solves it again;
at its default size, 1.38 mm here, it is about 100,000 elements.

| | Generated shape, checked at 1 mm | Same shape, body-fitted at 1.38 mm | Parametric optimum, checked at 1 mm |
|---|---|---|---|
| Mass | **70 g** | 69.8 g | 119 g |
| Peak surface von Mises | 122 MPa (≤ 133) | 108 MPa (138 unaveraged) | 134 MPa (0.8% over 133, accepted) |
| Tip deflection | 0.308 mm (≤ 0.6) | 0.307 mm | 0.373 mm (≤ 0.6) |

The run renders this shape to `out/mass/bracket_generative.png` and writes it
as `out/mass/bracket_generative.stl`.

It found a truss on its own: a top chord from the upper bolts to the pad, a
lower chord that turns into a long diagonal passing under the cable run, and
an X brace between them crossing at about x = 40 mm, z = 38 mm. It is 41%
lighter than the sized parametric design, whose 1 mm check is 0.8% over the
stress limit, within `optimize`'s 2% tolerance. The holes in the exported STL are the exact
cylinders, not voxels.

In v0.3 the same example returned 74.9 g (124 MPa, 0.284 mm at 1 mm). The
difference is the reinitialization of the generated shape to a signed
distance (theory (11.1b)), which this release added: the correction rounds
see slightly different shapes and take a different path, here to a lighter
part.

**Mass and deflection converge; peak stress does not.** The same shape on
other grids:

| Check grid | 2 mm | 1.25 mm | 1 mm | 0.8 mm |
|---|---|---|---|---|
| Mass | 69.8 g | 69.7 g | 69.8 g | 69.8 g |
| Peak von Mises | 104 MPa | 121 MPa | 122 MPa | 127 MPa |
| Tip deflection | 0.308 mm | 0.309 mm | 0.308 mm | 0.309 mm |

The peak sits at the bolt bosses (x ≈ 8.4 mm, 8.4 mm from the clamped
faces): the upper ones at 1.25 and 1 mm (z ≈ 73 mm), the lower ones at
0.8 mm (z ≈ 14 mm). It climbs each time the grid refines, which is what a
sharp re-entrant edge does: elastic stress there has no finite limit, so
the reading is set by the grid. That is likely the junction of the boss and
the member it feeds. At 0.8 mm the shape reads 127 MPa, 4.5% under the
limit, and the body-fitted check's unaveraged peak is 138 MPa, over it. Treat the
stress at the bosses as unresolved: round that edge (a larger `boss`, or a
fillet on the generated shape) before relying on it.

## How stress is constrained

* **Aggregate.** Peak stress is a p-norm (P = 8) of relaxed element stress
  `rho^0.5 * von_mises`, rescaled every iteration so it tracks the true
  peak. One aggregate over the whole part is too blunt, so `generate`
  splits each stress limit into 8 regional ones (boxes holding equal
  numbers of elements) and keeps the original as a monitored response.
* **Singularities.** Bolt faces are rigid clamps, whose edges have
  unbounded stress at any mesh size. `MaxVonMises(ignore_near_bcs=mm)`
  leaves elements that close to a support or load out of the response;
  `within=shape` restricts it to a region.
* **Check and correct.** The density model is not the part. With
  `check_voxel`, `generate` builds the shape, re-analyses it on that grid,
  and re-aims the model's targets by the ratio of shape to model
  (tightening when the shape fails, loosening a little when it has more
  than 10% slack), then refines. It returns the lightest round that passed,
  marked `OK*` in the report if it is within `check_tol` (2%) of a limit.
  The density model reads stress well below the shape (its element-centre
  stress has no surface recovery yet; roadmap item 2), so the first
  correction tightens the target, and the next two loosen it again from
  the slack, checked at 1 mm:

  | Round | Model target | Shape mass | Shape stress | Shape deflection |
  |---|---|---|---|---|
  | 0 | 133 MPa | 50.2 g | 313 MPa (fails) | 0.495 mm |
  | 1 | 57.0 MPa | 88.0 g | 98.9 MPa | 0.235 mm |
  | 2 | 66.3 MPa | 75.3 g | 107 MPa | 0.281 mm |
  | 3 (returned) | 74.0 MPa | 69.8 g | 122 MPa | 0.308 mm |

  `out/mass/bracket_generative_history.png` plots the rounds.

Caveats:

* **Resolve the members.** The model reads stress faithfully only when
  members are at least about 3 voxels thick; set
  `Process(min_feature=...)` to 2.5 to 3 voxels. Thinner members read 3 to 9
  times low on the shape, and the corrections then oscillate.
* **The result is conservative, not optimal.** The correction works on
  ratios, so it lands below the limit (122 of 133 MPa here), and here
  deflection ends well inside its limit (0.308 of 0.6 mm) because stress
  governs. More `check_rounds` narrow the gap, each at the cost of 60 more
  iterations and a 1 mm check (the optimization here, 380 iterations and
  four checks, took 7.2 minutes).
* **The design is sensitive to rounding.** A run is bitwise repeatable,
  but hundreds of iterations amplify last-bit differences: on the earlier
  3.3 mm setup, the same code with the solver rounding differently returned
  shapes that check at 125 to 130 MPa. Expect a few percent on other hardware or library
  versions, and more where a correction round lands near a limit.
* The voxel check is a finite-cell analysis with surface recovery (see
  [Analysis model](../../README.md#analysis-model)). The body-fitted check
  after it is a second, independent model of the same shape. Neither is a
  sign-off for a stress at a sharp edge: the two agree on deflection
  (0.308 and 0.307 mm) but not on the boss peak (122 and 108 MPa, 138
  unaveraged), because neither resolves it. The body-fitted readings
  also scatter from one meshing to the next: 104 MPa (131) before dual
  contouring's crossings were made exact, 108 MPa (138) after, on the
  same shape at the same size (theory §13.2 item 14).

`--goal stiffness` (least compliance for at most 100 g; stress monitored,
not constrained; 200 iterations, 6.5 minutes, 3.2 of them in the
body-fitted check) writes to `out/stiffness/`. Checked at 1 mm it reaches
0.242 mm at 99.4 g, stiffer than the stress-limited part, but peaks at
136 MPa, over the 133 MPa limit: a stiffness optimum is not a strength
optimum. The body-fitted check (1.55 mm) agrees on deflection, 0.246 mm,
and reads the peak at 107 MPa (132 unaveraged). That peak was not
grid-studied; read it with the boss-edge caveat above.

## How it is held: `--mount`

By default the four bolt faces are rigid clamps. `--mount` changes that:

* `--mount bolts`: each M6 socket-head bolt (8.8) is a spring of its own
  axial stiffness, 273 kN/mm over the 8 mm boss
  (`Fastener.axial_stiffness`, VDI 2230), holding the seat. Each bolt is
  tightened to 6 kN, about half its 11.7 kN proof load. The face still
  bears on the wall. Two limits per bolt join the stress and deflection
  ones: tension ≤ proof load / 1.5 = 7.78 kN, and a residual clamp force
  of at least 1 kN, so the joint stays shut.
* `--mount inserts` (PLA only): the screws come through the wall into M6
  brass heat-set inserts in the part (a generic 8 × 12.7 mm insert), and
  each insert's pull-out is limited to 1000 N (a placeholder 1500 N rating
  / 1.5; use your insert's).

The model analyses half the bracket, so the limits are on the two fixings
in that half (`lr` lower, `ur` upper). Every number is the returned shape's,
checked at 1 mm, with the body-fitted check's stress below it. The clamped
columns are the runs above and in "Printed in PLA" below.

| | Clamped (AlSi10Mg) | `--mount bolts` (AlSi10Mg) | Clamped (PLA) | `--mount inserts` (PLA) |
|---|---|---|---|---|
| Mass | 70 g | 70 g | 25 g | 30 g |
| Stress, voxel check at 1 mm | 122 MPa | 117 MPa (≤ 133) | index 0.610 | index 0.663 (≤ 0.667) |
| Stress, body-fitted (unaveraged) | 108 MPa (138) | 122 MPa (126) | index 0.538 (0.628) | index **0.776 (0.815): fails** |
| Tip deflection | 0.308 mm | 0.308 mm | 0.804 mm | 0.576 mm |
| Fixings, upper | — | tension 6.13 kN (≤ 7.78), clamp 3.73 kN (≥ 1) | — | pull-out 181 N (≤ 1000) |
| Fixings, lower | — | tension 5.85 kN, clamp 8.25 kN | — | pushed in, 182 N |
| Iterations, time | 380, 12 min | 380, 18 min | 380, 12 min | 320, 15 min |

None of the fixing limits binds: stress and deflection size this bracket.
The 3 kN at the tip pulls the upper bolts by only 0.13 kN over their
preload and takes 2.27 kN off the upper faces' clamp: a load factor
$\Phi$ = 0.13 / (0.13 + 2.27) = 0.054. The inserts see about 180 N each.
**The PLA bracket with inserts fails its body-fitted check.** The voxel
check passes it at 0.663, 0.6% under the limit, but every meshing of the
same shape reads the failure index over 0.667: 0.776 (unaveraged 0.815)
at 1.35 mm with the current surface; 0.891, 0.785 and 0.765 at 1.35 mm
before dual contouring's crossings were made exact; and 0.753 to 0.808
at 1.25 to 1.45 mm with either. fTetWild's mesh differs from run to run,
so the reading scatters by about 15%. In one meshing the peak is not at an
insert but on the top face of the top chord, mid-span (x ≈ 41 to 46 mm,
1.2 mm below the top of the design space at z = 80 mm), a smooth surface
where the voxel check reads 13 to 26% lower. That is likely the domain
boundary, where a face loses half its fill ramp (theory §13.2).
`generate` reports the design as `[VIOLATED]`. The correction rounds
retarget from the voxel check only, so they cannot see this; until they
can retarget from the body-fitted check, tighten the limit by the ratio
(about 0.667 × 0.663 / 0.891 = 0.50, from the highest reading) and run
again, and treat the 30 g as
unproven.

The bolted version comes out at 69.5 g against the clamped 69.8 g: the
same within the scatter of the correction rounds (in v0.3 it was 4.8%
lighter, 71.3 g against 74.9 g). Bolt springs cost 15% per solve, and the
four reaction limits another 13% (measured in v0.3).

**The PLA bracket on bolts (`--material pla --mount bolts`) slips by jig's joint checks**, which the
example does not run. At `--quick` size its 600 N preload is taken to creep
to 300 N, and `jig.Joint(bolts).checks(material)` reads 380 N needed
per bolt against 300 / 1.5 = 200 N (friction 0.2, voxel check at 2.5 mm).
The seats (15 MPa of 31 allowed) and the bolts (33 MPa of 387) are fine. The
upper faces keep 128 N of the 100 N asked for, but the body-fitted check
reads 75 N, so they fail too. Tightening to 1200 N passes every check without a washer
(380 N of 400, seats 28.6 MPa of 31.3), but only just; 1500 N on ISO 7089
washers passes with room (365 N of 500, seats 19.7 MPa).

## Printed in PLA

`--material pla` makes the same bracket in FFF PLA
(`jig.materials.PLA_FFF_UNIDIRECTIONAL`), printed lying on its side: build
direction y, rasters along the arm (x). The layers then lie in the xz plane
the arm bends in, so bending does not pull them apart, and the material
stays mirror-symmetric about y. PLA here is about 1/19 as stiff and 1/4 to
1/7 as strong as AlSi10Mg, so the requirements change with it:

| | AlSi10Mg (default) | PLA |
|---|---|---|
| Load on the pad | 3 kN | 300 N |
| Stress limit | von Mises ≤ 200 / 1.5 = 133 MPa | `MaxFailureIndex` ≤ 1 / 1.5 |
| Tip deflection limit | 0.6 mm | 1.0 mm |

The failure index measures stress against the strength in each direction
(47 MPa along the rasters, 30 MPa across them and across the layers), so
it sees that a print is weakest across its layers; von Mises would not.

On the 2.5 mm grid (380 iterations, 12 minutes: 8.0 in the optimization,
4.2 in the body-fitted check), the run returns its first round, checked at
1 mm: 25.0 g, failure index 0.610 (limit 0.667), tip deflection 0.804 mm
(limit 1.0). The body-fitted check at 1.27 mm agrees on deflection
(0.803 mm) and reads the index at 0.538 (unaveraged 0.628), both under
the limit. An earlier meshing of the same shape, before dual
contouring's crossings were made exact, read 0.589 with an unaveraged
peak of 0.722, over it; with mesh scatter of that size, treat the margin
as unresolved. Rounds 1 and 2 checked at 0.965 and
1.04, over the limit, at 23 to 24 g; round 3 over-corrected to 33.0 g at
0.420. The density model read the index 28 to 67% low against the shape.

In v0.3 this run returned round 3 at 33.2 g (index 0.500). The shape is
now reinitialized to a signed distance (theory (11.1b)), which moves the
checks and so the path of the correction rounds.

Treat the PLA result as a demonstration. The PLA card is **provisional**:
its strengths are placeholders until checked against Song et al. (2017) or
coupons from your printer (see `materials.py`). It has no compressive
strengths, so compression is read against the tensile ones, which is
conservative; the body-fitted check looks for buckling of thin compressed
members and the report gives the factor.
