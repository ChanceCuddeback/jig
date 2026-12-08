# Generative bracket

The [wall bracket](../bracket/) again, but defined only by what it must do.
Nothing is drawn: the part is four M6 `BoltHole`s on the wall, a `LoadPad`
that carries 3 kN at the far end, and a cable-run `KeepOut`. `jig.generate`
decides where material goes, then checks the generated shape on a finer grid.

## Run

```bash
uv run examples/bracket_generative/bracket_generative.py                   # 2.5 mm grid, checked at 1 mm, about 6 min
uv run examples/bracket_generative/bracket_generative.py --quick           # 5 mm grid, checked at 2.5 mm, under a minute
uv run examples/bracket_generative/bracket_generative.py --goal stiffness  # stiffest part for at most 100 g, about 4 min
uv run examples/bracket_generative/bracket_generative.py --material pla    # printed PLA, 300 N, about 11 min
uv run examples/bracket_generative/bracket_generative.py --mount bolts     # bolt springs and preload, about 17 min
uv run examples/bracket_generative/bracket_generative.py --material pla --mount inserts  # heat-set inserts, about 14 min
uv run examples/bracket_generative/bracket_generative.py --backend jax-cg  # same part, JAX CG backend
```

The times are for the default backend with the `pardiso` extra installed
(`uv sync --extra pardiso`): `numpy` with PARDISO. Without it the default is
`jax-cg` (with JAX installed), on which the same run took 86 minutes
(stiffness: 24 minutes) and gave the same results. With neither, `numpy`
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
(thinnest member `min_feature` = 6.25 mm), 260 MMA iterations with the shape
checked at 1 mm, 6.1 minutes (6.0 of them in `generate`) on `numpy` with PARDISO.

The 1 mm check puts 6 voxels through the thinnest member, the resolution at
which the validation cases read stress within a few percent (README,
"Analysis model").

| | Generated shape, checked at 1 mm | Parametric optimum, checked at 1 mm |
|---|---|---|
| Mass | **75 g** | 114 g |
| Peak surface von Mises | 124 MPa (≤ 133) | 131 MPa (≤ 133) |
| Tip deflection | 0.284 mm (≤ 0.6) | 0.392 mm (≤ 0.6) |

The run renders this shape to `out/mass/bracket_generative.png` and writes it
as `out/mass/bracket_generative.stl`.

It found a truss on its own: a top chord from the upper bolts to the pad, a
lower chord that turns into a long diagonal passing under the cable run, and
an X brace between them crossing at about x = 40 mm, z = 38 mm. It is 34%
lighter than the sized parametric design, and both pass their 1 mm checks. The holes in the exported STL are the exact
cylinders, not voxels.

**Mass and deflection converge; peak stress does not.** The same shape on
other grids:

| Check grid | 2 mm | 1.25 mm | 1 mm | 0.8 mm |
|---|---|---|---|---|
| Mass | 74.9 g | 74.8 g | 74.9 g | 74.9 g |
| Peak von Mises | 102 MPa | 116 MPa | 124 MPa | 134 MPa |
| Tip deflection | 0.285 mm | 0.286 mm | 0.284 mm | 0.285 mm |

The peak sits at the end face of the lower bolt bosses (x ≈ 8.5 mm, 8 mm
deep bosses, about 5 mm off the bolt axis), with a near-equal one at the
upper bosses, 8.5 mm from the clamped faces. It climbs by a little more each
time the grid refines, which is what a sharp re-entrant edge does: elastic
stress there has no finite limit, so the reading is set by the grid. That
is likely the junction of the boss and the member it feeds. At 0.8 mm the
shape reads 134 MPa, 0.6% over the limit. Treat the stress at the bosses as
unresolved: round that edge (a larger `boss`, or a fillet on the generated
shape) before relying on it. An earlier release reported this check as
converged at 2 mm (128 MPa, 125 at 1.67 mm); that was a different shape,
generated on a 3.3 mm grid.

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
  stress has no surface recovery yet; roadmap item 2), so it takes one
  correction here, checked at 1 mm:

  | Round | Model target | Shape stress | Shape deflection |
  |---|---|---|---|
  | 0 | 133 MPa | 262 MPa (fails) | 0.477 mm |
  | 1 (returned) | 67.8 MPa | 124 MPa | 0.284 mm |

  `out/mass/bracket_generative_history.png` plots the rounds.

Caveats:

* **Resolve the members.** The model reads stress faithfully only when
  members are at least about 3 voxels thick; set
  `Process(min_feature=...)` to 2.5 to 3 voxels. Thinner members read 3 to 9
  times low on the shape, and the corrections then oscillate.
* **The result is conservative, not optimal.** The correction works on
  ratios, so it lands below the limit (124 of 133 MPa here), and here
  deflection ends well inside its limit (0.284 of 0.6 mm) because stress
  governs. More `check_rounds` narrow the gap, each at the cost of 60 more
  iterations and a 1 mm check (the whole run here, 260 iterations and two
  checks, took 6 minutes).
* **The design is sensitive to rounding.** A run is bitwise repeatable,
  but hundreds of iterations amplify last-bit differences: on the earlier
  3.3 mm setup, the same code with the solver rounding differently returned
  shapes that check at 125 to 130 MPa. Here `numpy` with PARDISO and
  `jax-cg` returned the same shape to the printed digits. Expect a few
  percent on other hardware or library versions.
* The check is a finite-cell analysis with surface recovery (see [Analysis
  model](../../README.md#analysis-model)), not a sign-off: confirm with a body-fitted solver.

`--goal stiffness` (least compliance for at most 100 g; stress monitored,
not constrained; 200 iterations, 3.5 minutes) writes to
`out/stiffness/`. Checked at 1 mm it reaches 0.241 mm at 100 g, stiffer
than the stress-limited part, but peaks at 136 MPa, over the 133 MPa limit:
a stiffness optimum is not a strength optimum. That peak was not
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
checked at 1 mm. The clamped AlSi10Mg column is a re-run on the same machine
as the bolted one; the clamped PLA column is from "Printed in PLA" below.

| | Clamped (AlSi10Mg) | `--mount bolts` (AlSi10Mg) | Clamped (PLA) | `--mount inserts` (PLA) |
|---|---|---|---|---|
| Mass | 75 g | 71 g | 33 g | 27 g |
| Stress | 124.8 MPa | 129.5 MPa (≤ 133) | index 0.500 | index 0.644 (≤ 0.667) |
| Tip deflection | 0.284 mm | 0.301 mm | 0.589 mm | 0.603 mm |
| Fixings, upper | — | tension 6.13 kN (≤ 7.78), clamp 3.77 kN (≥ 1) | — | pull-out 191 N (≤ 1000) |
| Fixings, lower | — | tension 5.88 kN, clamp 8.24 kN | — | pushed in, 178 N |
| Iterations, time | 260, 6.6 min | 380, 17 min | 380, 11 min | 380, 14 min |

None of the fixing limits binds: stress and deflection size this bracket.
The 3 kN at the tip pulls the upper bolts by only 0.13 kN over their
preload and takes 2.23 kN off the upper faces' clamp: a load factor
$\Phi$ = 0.13 / (0.13 + 2.23) = 0.055. The
inserts see 190 N each. The bolted version comes out 4.8% lighter
(71.3 g against 74.9 g) because a bolt holding the seat is a second
support beside the clamped face; the
PLA version with inserts, because the brass stiffens the bosses and its
last check round landed closer to the stress limit. Bolt springs cost 15%
per solve, and the four reaction limits another 13%.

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

On the 2.5 mm grid (380 iterations, 656 s), the shape checked at 1 mm is
feasible: 33.2 g, failure index 0.500 (limit 0.667), tip deflection
0.589 mm (limit 1.0). Round 3 is the most sensitive to rounding: changing
how the adjoints are solved, which changes only the last bits of the
gradients, moved its index from 0.493 to 0.500 and left rounds 0 to 2
unchanged. It is conservative, not optimal. Rounds 1 and 2
checked at 0.892 and 0.937, over the limit, at 23 to 25 g. The density model
read the index 37 to 66% low against the shape, so round 3's correction
over-shot to a heavier, safer part. The `--quick` run (5 mm grid, checked
at 2.5 mm, 51 s) is also feasible: 40 g, index 0.635, 0.591 mm.

Treat the PLA result as a demonstration. The PLA card is **provisional**:
its strengths are placeholders until checked against Song et al. (2017) or
coupons from your printer (see `materials.py`). It has no compressive
strengths, so compression is read against the tensile ones, which is
conservative; jig does not model buckling of thin compressed members.
