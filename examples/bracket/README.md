# Parametric bracket

A wall-mounted cantilever bracket. A vertical plate bolts to the wall, a
horizontal arm carries a downward load at its tip, and a diagonal strut runs
from the plate to the underside of the arm. The optimizer sizes six
dimensions for least mass under a stress limit and a tip-deflection limit,
checks each optimum on a finer grid, and tightens any limit the check reads
over before optimizing on.

For the same load case with nothing drawn, see the
[generative bracket](../bracket_generative/).

## Run

```bash
uv run examples/bracket/bracket.py --quick                  # 4 mm grid, checked at 2.5 mm, under a minute
uv run examples/bracket/bracket.py --quick --backend jax-cg # same study, JAX CG backend
uv run examples/bracket/bracket.py                          # 1.5 mm grid, checked at 1 mm, 10 to 30 min
```

The times are for the default backend with the `pardiso` extra installed
(`uv sync --extra pardiso`): `numpy` with PARDISO, 20 to 60 s per analysis
on the 1.5 mm grid, depending on what else the machine is doing (README, "Speed"). Without it the default is `jax-cg`
(with JAX installed), on which an earlier version of this run took 76 minutes. With neither,
`numpy` falls back to SuperLU, whose factor of the 1 mm check grid may not
fit in memory; set `check_voxel=1.5` in the script there.

Outputs go to `out/` next to the script (`--out` to change it). They are not
committed; run the example to get them.

| File | Contents |
|---|---|
| `study.json` | The study: geometry, parameters, loads, limits |
| `result.json` | Optimized values, responses, checks and history |
| `bracket_initial.stl`, `bracket_optimized.stl` | Both designs as watertight meshes |
| `bracket_comparison.png` | Initial and optimized designs side by side |
| `bracket_history.png` | Objective and constraints per iteration |
| `bracket_stress.png` | Von Mises stress on the optimized design |

## Result

AlSi10Mg, 3 kN tip load. Stress limit 133 MPa (yield 200 / 1.5), tip
deflection ≤ 0.6 mm. Optimized on a 1.5 mm grid and checked at 1 mm
(`optimize(check_voxel=1.0)`): 29 evaluations and one check on `numpy` with
PARDISO. This run took 30 minutes on a busy machine; a similar one took 23 s
per evaluation on a quieter one, which would make it about 11 minutes.

The grids follow the validation (README, "Analysis model"): 1.5 mm puts 4
voxels through the thinnest member the bounds allow (6 mm) and 5 across the
radius of the 8 mm fillets; the 1 mm check puts 6 through the member and 8
across the radius.

| | Initial | Optimized (1.5 mm grid) | Check (1 mm grid) |
|---|---|---|---|
| Mass | 217 g | 119 g | 119 g |
| Peak surface von Mises | 257 MPa (fails) | 132 MPa | **134 MPa (limit 133: 0.8% over, accepted)** |
| Tip deflection | 0.621 mm | 0.390 mm | 0.373 mm |

`optimize` accepts a check up to 2% over a limit. For a design that must
read under it, lower the limit by that much.

The optimizer turned the bracket into a triangular truss: the strut head
moved to the arm tip (`strut_arm_reach` at its 112 mm bound) and the foot to
the bottom of the plate, the plate thinned to its 6 mm bound, and the arm to
12 by 7.8 mm. Stress governs; deflection ends at 0.37 of 0.6 mm. The
exported part weighs 119.1 g (its mesh at 0.5 mm), 0.2% more than the
analysis reads.

On `jax` the study takes the same 29 evaluations and returns the same
design, with the same readings to the figures given here.

**The peak, on finer grids.** It sits on the underside of the strut near its
head (x ≈ 103-109 mm, z ≈ 63-67 mm, beside the mirror plane), where the
strut bends:

| Check grid | 2 mm | 1.5 mm | 1.25 mm | 1 mm | 0.8 mm | 0.7 mm |
|---|---|---|---|---|---|---|
| Peak von Mises | 131 MPa | 132 MPa | 134 MPa | 134 MPa | 134 MPa | **135 MPa** |
| Tip deflection | 0.385 mm | 0.390 mm | 0.381 mm | 0.373 mm | 0.380 mm | 0.384 mm |

It rises by 3% from 2 mm to 0.7 mm, where it reads 135.5 MPa, 1.6% over the
limit.

**The body-fitted check reads lower.** `jig.validate` meshes the same design
with 10-node tetrahedra that follow its surface:

| Element size | 2 mm | 1.5 mm | 1 mm |
|---|---|---|---|
| Elements | 55,000 | 128,000 | 429,000 |
| Peak von Mises (unaveraged) | 119 MPa (121) | 118 MPa (118) | 117 MPa (117) |
| Tip deflection | 0.385 mm | 0.381 mm | 0.376 mm |
| Mass | 119 g | 119 g | 119 g |

The part passes there with 12% to spare. The two checks agree on mass and
deflection to 1% and 3%; at 1 mm the voxel peak is 15% above the
body-fitted one. The body-fitted check is not part of this example's run:
`optimize` does not run it.

### What changed, and why

**The blend is now a true fillet, and the strut's ends are trimmed.** Until
this version the example returned 114 g at 131 MPa and 0.392 mm on the 1 mm
check.

* `blend=8` now means fillets of 8 mm radius. The old polynomial blend was
  larger where faces meet at a shallow angle, as the strut and the arm do,
  so the initial design's peak rose from 181 to 257 MPa and the optimum
  gained 4 g. The old blend also read the mass 2.4% light; the fillet does
  not.
* The strut's rounded ends used to reach 3 mm past the wall face and the
  arm's top. The voxel grid stops at those faces and never saw them, but the
  exported STL had bumps there, one on the face that bolts to the wall. They
  are now trimmed flush. Before the trim, this version's optimum read
  135 MPa on the 1 mm check but 161 MPa, over the limit, on the body-fitted
  check, which meshed the bumps. That check now cuts a part at the domain
  too, and any run whose shape reaches past it says so.

The versions before that, with the polynomial blend:

An earlier version of this example used a 4 mm blend, ran no check inside
`optimize`, and gave a different answer each time the round-off changed:
137 g, 142 g and 120 g from versions that differed only in the last bits,
reading 119 to 167 MPa on the check grids. Two causes, both fixed:

* **The 4 mm blend never converged.** The peak sat in the concave blend
  where the arm meets the plate and scattered 132-167 MPa from grid to
  grid, so each optimum landed on a different sample of it. With an 8 mm
  blend, that earlier optimum's peak moves to the strut and reads 112-117 MPa
  on every grid from 2 to 0.8 mm.
* **An optimum sits on its limit, so a few percent of grid error decides
  pass or fail.** The check-and-correct rounds measure that error on the
  finer grid and aim the optimization grid's limit to absorb it, as
  `generate` does for its shapes ([theory §10.2](../../docs/theory.md#102-slsqp-parametric),
  (12.2)).

On the 2.5 mm optimization grid of an older version this example came out
at 118 g but read 179 MPa on a 1.5 mm check, 36% over. Before v0.2 it
appeared to pass at 3.3 mm and read 150 MPa at 2 mm; the old element-centre
stress under-read both.
