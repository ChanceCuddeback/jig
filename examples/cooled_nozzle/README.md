# A water-cooled nozzle

A small thrust chamber: burnt gas at 0.35 MPa and 2900 °C, a copper-alloy
wall, and water in twelve channels. [`cooled_nozzle.py`](cooled_nozzle.py)
finds the lightest wall that stays below 200 °C and elastic, for a limited
pressure drop in the water. Gas, water, temperature and thermal stress are
solved together, and every dimension of the wall and the channels has an exact
gradient through all of them.

```bash
uv run examples/cooled_nozzle/cooled_nozzle.py          # about 8 min at 1 mm
uv run examples/cooled_nozzle/cooled_nozzle.py --once   # the starting design only, about 1 min
```

It prints the report and writes nothing.

## What is modelled

| | |
|---|---|
| Geometry | `Revolve` for the wall and the bore (throat radius 8 mm, 70 mm long), `RectSweep` and `PolarArray` for the channels, which follow the contour |
| Gas | `NozzleHeat` (Bartz) and `NozzlePressure` |
| Water | Three `CoolantChannel`s, 0.10 kg/s each, against the gas. The half model holds six |
| Part modelled | A quarter. `symmetry="y"` mirrors it, and the cut at z = 0 is held in z |

The copper's strength falls with temperature (`Thermal.strength`). Its values
and the gas's are round numbers for illustration, not data for a design.

## Result

On the 1 mm grid, 7 analyses. Masses are for the half chamber.

| | Start | Optimized | Limit |
|---|---|---|---|
| Mass | 0.238 kg | **0.180 kg** | least |
| Hottest wall | 145.8 °C | 136.3 °C | 200 °C |
| Failure index | 0.845 | 0.784 | 0.8 |
| Pressure drop | 0.044 MPa | 0.056 MPa | 0.10 MPa |
| Water at the outlet | 24.3 °C | 24.4 °C | 60 °C |

| Wall, bore to channel | Channel height | Channel width | Channel to outside |
|---|---|---|---|
| 2.0 mm | 2.0 mm | 3.6 mm | 2.5 mm |

All four dimensions end on a bound. The thinnest wall is both the lightest and
the least stressed, because the stress is thermal: a thinner hot wall has less
temperature across it.

## The stress limit is not confirmed

The same design on finer grids:

| Voxel | Hottest wall | Pressure drop | Failure index |
|---|---|---|---|
| 1.0 mm | 136.3 °C | 0.056 MPa | 0.784 |
| 0.8 mm | 136.7 °C | 0.054 MPa | **0.897** |
| 0.625 mm | 137.8 °C | 0.057 MPa | **0.956** |

Temperature, mass and pressure drop hold. The failure index does not, and
it fails the 0.8 limit on both finer grids. The peak is on the smooth hot wall
just past the throat, so it is not a singular corner. The highest readings
there come from voxels that hold only 6 to 12% material, where the stress of a
cut voxel scatters. Over all the cut voxels of that zone the median von Mises
stress is 175, 178 and 185 MPa on the three grids and the 90th percentile 206
to 208 MPa, while the largest goes 215, 248, 262 MPa.

The body-fitted check would normally settle this, but it has no model of a
coolant channel or a nozzle yet. Until it does, read the index as "between 0.8
and 1", not as a pass.

## Other limits

* At 1 MPa the starting wall of an earlier version read a failure index of
  2.7. The gas pressure itself accounted for 0.015 of that. Walls of real
  chambers yield at the throat in the same way, and are then designed for a
  number of firings, which jig cannot compute.
* Bartz's correlation read 21% to 116% above the one measurement it was
  compared with ([README, "Flow models"](../../README.md#flow-models)).
* A channel's region is fixed, and must enclose the channel for every design.
  That is why the bounds are narrow. A run in which the region reaches out of
  the part says so.
* Injection, film cooling, boiling, manifolds and fatigue are not modelled.
