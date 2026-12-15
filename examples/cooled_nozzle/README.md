# A water-cooled nozzle

A small thrust chamber for 100 N at about 16 km altitude: burnt gas at
0.35 MPa and 2900 °C, a copper-alloy wall, and water in twelve channels. You set
the thrust and the pressures, and [`cooled_nozzle.py`](cooled_nozzle.py) does
the rest in two steps:

1. `NozzleContour.for_thrust` works out the bore: the throat, the exit and the
   chamber in closed form, and the bell between throat and exit from the flow
   in it.
2. `optimize` finds the lightest chamber that still gives the thrust and stays
   below 200 °C and elastic, for a limited pressure drop in the water. The
   throat and the exit are free again, beside the wall and the channels.

Gas, water, temperature and thermal stress are solved together, and every
dimension has an exact gradient through all of them.

```bash
uv run examples/cooled_nozzle/cooled_nozzle.py          # about 20 min at 1 mm
uv run examples/cooled_nozzle/cooled_nozzle.py --once   # the starting design only, about 2 min
uv run examples/cooled_nozzle/cooled_nozzle.py --validate 1.4   # and the body-fitted check, 8 min more
```

It prints the report and writes nothing. For another nozzle, change `THRUST`,
`PRESSURE` and `AMBIENT` at the top. The wall, the channels, `LENGTH` and the
domain's `size` are chosen for this one and may need changing too.

## The bore

| | |
|---|---|
| Throat radius | 7.88 mm |
| Exit radius | 18.15 mm: 5.30 times the throat's area, where the gas reaches the pressure outside |
| Throat to exit | 31.0 mm, 80% of a 15° cone's length (chosen) |
| Wall's angle to the axis | 22.5° where the bell starts, 12.6° at the exit |
| Chamber radius | 15.8 mm, 4 times the throat's area (chosen) |
| Chamber cylinder | 239 mm, for a characteristic length of 1 m (chosen, a round number) |

The bell is the wall of most thrust for its length and exit
([theory §3.13](../../docs/theory.md#313-the-bell-the-diverging-wall-of-most-thrust)).
At so small an expansion it saves length, not gas: a full 15° cone, 38.6 mm
long, would give slightly more thrust. The study models the last 70 mm. The
rest is more of the same cylinder.

## What is modelled

| | |
|---|---|
| Geometry | `Revolve` for the wall and the bore, `RectSweep` and `PolarArray` for the channels, all on the contour's `points` |
| Gas | `NozzleHeat` (Bartz), `NozzlePressure`, and `Thrust`, read off the shape |
| Water | Three `CoolantChannel`s, 0.10 kg/s each, against the gas. The half model holds six |
| Part modelled | A quarter. `symmetry="y"` mirrors it, and the cut at z = 0 is held in z |

The copper's strength falls with temperature (`Thermal.strength`). Its values
and the gas's are round numbers for illustration, not data for a design.

## Result

On the 1 mm grid, 9 analyses. Masses are for the half chamber, the thrust for
the whole nozzle.

| | Start | Optimized | Limit |
|---|---|---|---|
| Mass | 0.236 kg | **0.185 kg** | least |
| Thrust | 99.8 N | 100.0 N | 100 N |
| Hottest wall | 142.9 °C | 141.6 °C | 200 °C |
| Failure index | 0.821 | 0.792 | 0.8 |
| Pressure drop | 0.051 MPa | 0.057 MPa | 0.10 MPa |
| Water at the outlet | 24.1 °C | 24.2 °C | 60 °C |

| Throat radius | Exit radius | Wall, bore to channel | Channel height | Channel width | Channel to outside |
|---|---|---|---|---|---|
| 7.89 mm | 17.55 mm | 2.0 mm | 2.0 mm | 3.6 mm | 2.5 mm |

The exit shrinks by 0.6 mm, to its lower bound. Near the matched exit that
costs little thrust, which the throat makes up with 0.01 mm, and it saves
metal. The bell stretches with the two radii and is not worked out again.

The other four dimensions end on a bound too. The thinnest wall is both the
lightest and the least stressed, because the stress is thermal: a thinner hot
wall has less temperature across it.

## The stress limit, checked

The optimized dimensions, rounded to 0.01 mm, on finer grids and on the
body-fitted check (`--validate`), whose elements follow the surface:

| Model | Thrust | Hottest wall | Pressure drop | Failure index |
|---|---|---|---|---|
| Voxels, 1.0 mm | 100.1 N | 141.7 °C | 0.057 MPa | 0.781 |
| Voxels, 0.8 mm | 100.0 N | 143.1 °C | 0.056 MPa | 0.901 |
| Voxels, 0.625 mm | 100.0 N | 143.7 °C | 0.057 MPa | 0.881 |
| Tetrahedra, 1.4 mm | 100.2 N | 144.2 °C | 0.055 MPa | **0.764** (unaveraged 0.789) |
| Tetrahedra, 1.0 mm | 100.2 N | 144.3 °C | 0.055 MPa | **0.763** (unaveraged 0.773) |

The design meets its 0.8 limit. The body-fitted check gives the same index at
both sizes, and averaged and unaveraged stress agree, so the mesh resolves it.
The voxel readings above 0.8 come from voxels on the hot wall at the throat
that hold 5 to 25% material, where the stress of a cut voxel scatters.

Use tetrahedra of 1.4 mm or less here. At 2 mm, one across the wall, the
hottest point read 170 °C.

Both models share the correlations for the gas and the water, so this says
nothing about those.

## Other limits

* The thrust leaves out friction and incomplete combustion, so the real
  nozzle gives less.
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
