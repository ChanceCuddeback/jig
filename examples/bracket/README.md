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
uv run examples/bracket/bracket.py                          # 1.5 mm grid, checked at 1 mm, about 8 min
```

The times are for the default backend with the `pardiso` extra installed
(`uv sync --extra pardiso`): `numpy` with PARDISO, about 20 s per analysis
on the 1.5 mm grid (README, "Speed"). Without it the default is `jax-cg`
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
(`optimize(check_voxel=1.0)`): 24 evaluations and one check, 8 minutes on
`numpy` with PARDISO.

The grids follow the validation (README, "Analysis model"): 1.5 mm puts 4
voxels through the thinnest member the bounds allow (6 mm) and 5 across the
8 mm blend; the 1 mm check puts 6 through the member and 8 across the
blend.

| | Initial | Optimized (1.5 mm grid) | Check (1 mm grid) |
|---|---|---|---|
| Mass | 215 g | 115 g | 114 g |
| Peak surface von Mises | 181 MPa (fails) | 131 MPa | **131 MPa (≤ 133)** |
| Tip deflection | 0.577 mm | 0.405 mm | 0.392 mm |

The optimizer turned the bracket into a triangular truss: the strut head
moved to the arm tip (`strut_arm_reach` at its 112 mm bound) and the foot to
the bottom of the plate, the plate thinned to its 6 mm bound, and the arm to
12 by 7.3 mm. Stress governs; deflection ends at 0.39 of 0.6 mm. Mass and
deflection agree between the grids to 1% and 3%. The exported part weighs
117 g (its mesh at 0.5 mm), 2.4% more than the analysis reads: the analysis
reads blends light (README, "Accuracy and limits").

**The same study on another backend lands in the same place.** On `jax`,
whose round-off differs, the first optimum read 139 MPa on the 1 mm check,
4.5% over. The check tightened the stress target on the 1.5 mm grid to
130 MPa, and the second pass returned 116 g reading 129.5 MPa and 0.386 mm
at 1 mm (41 evaluations, two checks, 8.5 minutes). The two optima differ by
1 g.

| Check grid | 2 mm | 1.5 mm | 1.25 mm | 1 mm | 0.8 mm | 0.7 mm |
|---|---|---|---|---|---|---|
| Peak von Mises (`numpy` optimum) | 121 MPa | 131 MPa | 125 MPa | 131 MPa | **140 MPa** | 132 MPa |
| Tip deflection | 0.405 mm | 0.405 mm | 0.401 mm | 0.392 mm | 0.400 mm | 0.400 mm |

**The peak scatters with the grid; it does not climb.** It sits on the
underside of the strut near its head (x ≈ 102-106 mm, z ≈ 63-66 mm, on the
mirror plane), where the strut bends: a convex surface, which should
converge. From 1.5 to 0.7 mm it reads 125 to 140 MPa with no trend. The
0.8 mm grid samples the strut's surface worst: 140 MPa, 4.6% over the limit
(the `jax` optimum: 135.5 MPa, 1.6% over). At 0.7 mm the same design reads
131.6 MPa, 115 g and 0.400 mm, within the limit. That check (1.8 million
unknowns) did not fit in 32 GB until PARDISO learned to factor in single
precision when double does not fit (README, "Accuracy and limits"); it
takes 6-7 minutes. Treat the scatter, −5% to +6% about the mean of
132 MPa on this strut, as the check's resolution: for margin, lower the
limit by 5%.

### What changed, and why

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
