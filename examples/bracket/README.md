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
uv run examples/bracket/bracket.py --quick                # 4 mm grid, under a minute
uv run examples/bracket/bracket.py --quick --backend jax  # same study, JAX backend
uv run examples/bracket/bracket.py                        # 2.5 mm grid, then a check at 1.5 mm, about 3 min
```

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
deflection ≤ 0.6 mm. Optimized on a 2.5 mm grid (29 evaluations, about 2.5
minutes with PARDISO), then checked at 1.5 mm.

| | Initial | Optimized (2.5 mm grid) | Check (1.5 mm grid) |
|---|---|---|---|
| Mass | 206 g | 118 g | 119 g |
| Peak surface von Mises | 234 MPa (fails) | 132 MPa | **179 MPa (fails)** |
| Tip deflection | 0.63 mm | 0.36 mm | 0.38 mm |

The optimizer turned the bracket into a triangular truss: the strut head
moved to the arm tip and the foot to the bottom of the plate, and the plate
and arm thinned to their bounds or to the stress limit. Deflection and mass
agree between grids to 1-4%.

**Stress does not, and that is the geometry, not noise.** The peak sits in
the 4 mm blend where the arm meets the plate. A fillet that small is a real
stress concentration, and its peak climbs as the grid resolves it: 132 MPa
at 2.5 mm, 167 at 2.0, 179 at 1.5. A 2.5 mm grid cannot see a 4 mm radius.
The design is sized against a concentration it under-reads, so it fails the
check. The fix is in the model, not the solver: a larger blend radius (or
one that is a design parameter), or optimizing on the grid you check on.
Before v0.2 this example appeared to pass at 3.3 mm and read 150 MPa at 2 mm;
the old element-centre stress under-read both.
