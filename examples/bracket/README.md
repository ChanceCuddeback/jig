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
uv run examples/bracket/bracket.py                          # 1.5 mm grid, then a check at 1 mm, about 16 min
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
deflection ≤ 0.6 mm. Optimized on a 1.5 mm grid (62 evaluations, 15 minutes
on `numpy` with PARDISO), then checked at 1 mm.

The grids follow the validation (README, "Analysis model"): 1.5 mm puts 4
voxels through the thinnest member the bounds allow (6 mm) and 2.7 across
the 4 mm blend; the 1 mm check puts 6 through the member and 4 across the
blend.

| | Initial | Optimized (1.5 mm grid) | Check (1 mm grid) |
|---|---|---|---|
| Mass | 209 g | 121 g | 120 g |
| Peak surface von Mises | 220 MPa (fails) | **160 MPa (fails)** | 132 MPa (passes, by luck: see below) |
| Tip deflection | 0.633 mm | 0.368 mm | 0.353 mm |

The optimizer turned the bracket into a triangular truss: the strut head
moved to the arm tip and the foot to the bottom of the plate, the plate
thinned to its 6 mm bound and the arm to 12.4 by 9.3 mm. Mass and
deflection agree between grids to 0.6% and 4%.

**The design fails its own stress limit on the optimization grid.** SLSQP
constrains a P-norm of the stress, rescaled to the peak at the start of
each of its three rounds. In the last round the design kept changing (mass
126 → 121 g) after the scale was set, so the constraint read 133 MPa while
the peak reached 160 MPa. A fourth round, or a tighter limit, would close
the gap.

**Peak stress does not converge, and the 1 mm pass is one lucky sample.**
On the 2 to 1 mm grids the peak sits in the 4 mm blend where the side of the
arm meets the plate (x ≈ 7.6-9 mm, y ≈ 26.5-27 mm, z ≈ 73 mm); at 0.8 mm it
moves to the strut's foot on the plate (z ≈ 14 mm). Both are more than
7 mm from the bolt pads, so `ignore_near_bcs` does not touch them. The
optimized design reads, on the shape:

| Check grid | 2 mm | 1.5 mm | 1.25 mm | 1 mm | 0.8 mm |
|---|---|---|---|---|---|
| Peak von Mises | 148 MPa | 160 MPa | 167 MPa | 132 MPa | 151 MPa |
| Tip deflection | 0.366 mm | 0.368 mm | 0.361 mm | 0.353 mm | 0.360 mm |

The peak scatters between 132 and 167 MPa rather than converging, and only
the 1 mm reading is under the 133 MPa limit: by this table the design
**fails**. The likely cause is where the voxels fall across the blend: the
peak element's centre lands at a different place in the fillet on each
grid. The solver is not the cause: the direct solve is exact to round-off.
A 4 mm concave blend is under-resolved by this model even at 0.8 mm
(5 voxels across it). Before trusting a stress this close to the limit,
enlarge the blend (or make it a design parameter) and check on several
grids.

**The optimum depends on round-off.** SLSQP amplifies last-bit differences
once several variables sit on bounds, and the unconverged blend stress
magnifies them. The same study, changed only in how the adjoint solves
round (one solver call for all responses instead of one each), returned
142 g reading 119 MPa and 0.275 mm at 1 mm. An earlier version returned
137 g reading 140 MPa, and the same study on `jax-cg` returned 136 g reading
151 MPa. Treat the parametric result as one point from that band.

On the earlier 2.5 mm optimization grid this example came out at 118 g but
read 179 MPa on a 1.5 mm check, 36% over its own 132 MPa: optimizing on
the 1.5 mm grid lets the optimizer see more of the blend stress. Before v0.2 this example
appeared to pass at 3.3 mm and read 150 MPa at 2 mm; the old element-centre
stress under-read both.
