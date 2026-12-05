# Generative bracket

The [wall bracket](../bracket/) again, but defined only by what it must do.
Nothing is drawn: the part is four M6 `BoltHole`s on the wall, a `LoadPad`
that carries 3 kN at the far end, and a cable-run `KeepOut`. `jig.generate`
decides where material goes, then checks the generated shape on a finer grid.

## Run

```bash
uv run examples/bracket_generative/bracket_generative.py                   # 3.3 mm grid, checked at 2 mm, about 8 min
uv run examples/bracket_generative/bracket_generative.py --quick           # 5 mm grid, about 2 min
uv run examples/bracket_generative/bracket_generative.py --goal stiffness  # stiffest part for at most 100 g, about 3 min
uv run examples/bracket_generative/bracket_generative.py --backend jax     # same part, JAX backend
```

Outputs go to `out/<goal>/` next to the script (`--out` to change it). They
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
jig.verify(part.to_study(shape), {}, voxel=2.0)
```

## Result

Same load case and limits as the [parametric bracket](../bracket/) (AlSi10Mg, 3 kN at
the arm tip, four M6 bolts on the wall, peak von Mises ≤ 133 MPa = yield / 1.5,
tip deflection ≤ 0.6 mm, least mass), but nothing is drawn: four
`BoltHole`s, a `LoadPad` and a cable-run `KeepOut`. 3.3 mm density grid,
380 MMA iterations with the shape checked at 2 mm, 7.5 minutes on the numpy
backend with PARDISO.

| | Generated shape, checked at 2 mm | Parametric optimum, checked at 1.5 mm |
|---|---|---|
| Mass | **74 g** | 119 g |
| Peak surface von Mises | 126 MPa (≤ 133) | 179 MPa (fails) |
| Tip deflection | 0.31 mm (≤ 0.6) | 0.38 mm |

The run renders this shape to `out/mass/bracket_generative.png` and writes it
as `out/mass/bracket_generative.stl`.

It found a truss on its own: a top chord from the upper bolts to the pad, a
long diagonal from the lower bolts that passes under the cable run, and
bracing between them. It is 38% lighter than the sized parametric design and,
unlike it, meets the stress limit on its check grid. At 2.5 mm it reads
149 MPa, because its thinnest members are under four voxels thick there (see
[Validation](../../README.md#validation-teststest_validationpy)), which is
why the example checks at 2 mm. The holes in the exported STL are the exact
cylinders, not voxels.

**Mass and deflection are converged; the peak stress is not.** On grids from
2.5 to 1.25 mm the same shape reads 72.9 to 73.6 g and 0.31 to 0.32 mm, but
its peak stress turns upward below 1.67 mm: 126 MPa at 2 mm, 122 at 1.67,
129 at 1.43, 140 at 1.25. The peak sits where the lower bolt bosses meet the
wall, within about 17 mm of the clamped bolt faces and outside the 3.3 mm
that `ignore_near_bcs` leaves out. Stress there grows without bound as the grid
resolves the clamp's edge, so the 2 mm pass is a pass on that grid, not a
converged strength result. Real bolted joints are not rigid clamps; judge
that corner with a contact model or a test.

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
  stress has no surface recovery yet; roadmap item 2), so it takes three
  corrections here:

  | Round | Model target | Shape stress | Shape deflection |
  |---|---|---|---|
  | 0 | 133 | 173 MPa (fails) | 0.44 mm |
  | 1 | 100 | 161 MPa (fails) | 0.41 mm |
  | 2 | 83 | 152 MPa (fails) | 0.36 mm |
  | 3 (returned) | 74 | 126 MPa | 0.31 mm |

  `out/mass/bracket_generative_history.png` plots the rounds.

Caveats:

* **Resolve the members.** The model reads stress faithfully only when
  members are at least about 3 voxels thick; set
  `Process(min_feature=...)` to 2.5 to 3 voxels. Thinner members read 3 to 9
  times low on the shape, and the corrections then oscillate.
* **The result is conservative, not optimal.** The correction works on
  ratios, so it lands below the limit (126 of 133 MPa here), and here
  deflection ends well inside its limit (0.31 of 0.6 mm) because stress
  governs. More `check_rounds` narrow the gap at about a minute per round.
* **The design is sensitive to rounding.** A run is bitwise repeatable,
  but 380 iterations amplify last-bit differences: the same code with the
  solver rounding differently returned shapes that check at 125 to 130 MPa.
  Expect a few percent on other hardware or library versions.
* The check is a finite-cell analysis with surface recovery (see [Analysis
  model](../../README.md#analysis-model)), not a sign-off: confirm with a body-fitted solver.

`--goal stiffness` (least compliance for at most 100 g; stress monitored,
not constrained, about 3 minutes) writes to `out/stiffness/`. Checked at 2 mm it
reaches 0.25 mm at 100 g, stiffer than the stress-limited part, but
peaks at 167 MPa, over the limit: a stiffness optimum is not a strength
optimum.
