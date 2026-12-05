# Parametric bracket

A wall-mounted cantilever bracket. A vertical plate bolts to the wall, a
horizontal arm carries a downward load at its tip, and a diagonal strut runs
from the plate to the underside of the arm. The optimizer sizes six
dimensions for least mass under a stress limit and a tip-deflection limit,
then the result is checked on a finer grid.

For the same load case with nothing drawn, see the
[generative bracket](../bracket_generative/).

## Run

```bash
uv run examples/bracket/bracket.py --quick                  # 4 mm grid, under a minute
uv run examples/bracket/bracket.py --quick --backend jax-cg # same study, JAX CG backend
uv run examples/bracket/bracket.py                          # 1.5 mm grid, then a check at 1 mm, about 28 min
```

The times are for the default backend with the `pardiso` extra installed
(`uv sync --extra pardiso`): `numpy` with PARDISO, about 20 s per analysis
on the 1.5 mm grid (README, "Speed"). Without it the default is `jax-cg`
(with JAX installed), on which the full run took 76 minutes. With neither,
`numpy` falls back to SuperLU, whose factor of the 1 mm check grid may not
fit in memory; check at 1.5 mm there.

Outputs go to `out/` next to the script (`--out` to change it). They are not
committed; run the example to get them.

| File | Contents |
|---|---|
| `study.json` | The study: geometry, parameters, loads, limits |
| `result.json` | Optimized values, responses and history |
| `bracket_initial.stl`, `bracket_optimized.stl` | Both designs as watertight meshes |
| `bracket_comparison.png` | Initial and optimized designs side by side |
| `bracket_history.png` | Objective and constraints per iteration |
| `bracket_stress.png` | Von Mises stress on the optimized design |

## Result

AlSi10Mg, 3 kN tip load. Stress limit 133 MPa (yield 200 / 1.5), tip
deflection ≤ 0.6 mm. Optimized on a 1.5 mm grid (71 evaluations, 24 minutes
on `numpy` with PARDISO), then checked at 1 mm.

The grids follow the validation (README, "Analysis model"): 1.5 mm puts 4
voxels through the thinnest member the bounds allow (6 mm) and 2.7 across
the 4 mm blend; the 1 mm check puts 6 through the member and 4 across the
blend.

| | Initial | Optimized (1.5 mm grid) | Check (1 mm grid) |
|---|---|---|---|
| Mass | 209 g | 138 g | 137 g |
| Peak surface von Mises | 220 MPa (fails) | 132 MPa | **140 MPa (fails)** |
| Tip deflection | 0.633 mm | 0.295 mm | 0.283 mm |

The optimizer turned the bracket into a triangular truss: the strut head
moved to the arm tip and the foot to the bottom of the plate, and the plate
thinned to 6.1 mm, near its 6 mm bound. Mass and deflection agree between
grids to 0.6% and 4%.

**Peak stress fails the check, and it does not converge.** The peak sits in
the 4 mm blend where the side of the arm meets the plate (x ≈ 7.5-9 mm,
y ≈ 27 mm, z ≈ 72-74 mm), on every grid. It is 7.5-9 mm from the bolt pads, so
`ignore_near_bcs` does not touch it. The optimized design reads, on the
shape:

| Check grid | 2 mm | 1.5 mm | 1.25 mm | 1 mm | 0.8 mm |
|---|---|---|---|---|---|
| Peak von Mises | 125 MPa | 132 MPa | 137 MPa | 140 MPa | 123 MPa |
| Tip deflection | 0.294 mm | 0.295 mm | 0.290 mm | 0.283 mm | 0.289 mm |

The peak climbs from 2 mm to 1 mm and then falls back at 0.8 mm: it
scatters rather than converging. The likely cause is where the voxels fall
across the blend: the peak element's centre lands at a different place in
the fillet on each grid (x from 7.5 to 9.0 mm, y from 26.9 to 27.5 mm). The
solver is not the cause: the direct solve is exact to round-off, and on the
earlier `jax-cg` run a 10-times-larger CG iteration cap gave the same
numbers to every printed digit. A 4 mm concave blend is under-resolved by
this model even at 0.8 mm (5 voxels across it), so the 140 MPa check is one
sample from a band of about 120-150 MPa. Before trusting a stress this close to the limit, enlarge the
blend (or make it a design parameter) and check on two grids.

The same study on `jax-cg` (identical analysis to 1e-10) took a slightly
different path and stopped at 136 g, reading 151 MPa at 1 mm: SLSQP
amplifies round-off once several variables sit on bounds, and the
non-converged blend stress magnifies the difference.

On the earlier 2.5 mm optimization grid this example came out 18 g lighter
(118 g) but read 179 MPa on a 1.5 mm check, 36% over its own 132 MPa:
optimizing on the 1.5 mm grid lets the optimizer see most of the blend
stress, and the gap to the check fell to 6% (14% on the `jax-cg` run). Before v0.2 this example
appeared to pass at 3.3 mm and read 150 MPa at 2 mm; the old element-centre
stress under-read both.
