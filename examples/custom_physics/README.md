# A physics of your own

jig has no electrical model. [`custom_physics.py`](custom_physics.py) adds
one from outside, without changing jig, and sizes a part with it: a
100 × 24 mm aluminium busbar link that carries 400 A from one end face to a
pad on the other, and a 500 N side load there.

```bash
uv run examples/custom_physics/custom_physics.py            # about 20 s at 2 mm
uv run examples/custom_physics/custom_physics.py --voxel 4  # a few seconds
```

It prints the report and writes nothing.

## What the plug-in is

| Class | Base | Role |
|---|---|---|
| `Ohmic` | `jig.Physics` | The declaration: provides the state `potential`, holds the conductivity |
| `OhmicSolver` | `jig.LinearVoxelSolver` | Names the element matrices and gathers the conditions. The solve, the adjoint and the void model are inherited |
| `Ground`, `Current` | `jig.Condition` | Where the potential is held, and where current enters |
| `Voltage` | `jig.Response` | The mean potential of a region, and its derivative |

jig's own heat conduction is built the same way
([`physics/heat.py`](../../src/jig/physics/heat.py)). With these four,
`optimize`, `generate` and `verify` work on both backends, gradients are
exact, studies save to JSON, load cases are solved from one factorization,
and the run events carry the potential.
[`tests/test_custom_physics.py`](../../tests/test_custom_physics.py) holds
it to Ohm's law (within 1.5% on a plain bar) and its gradients to finite
differences.

To use it from `jig-run` or in a sweep, whose processes never import your
module, put it in a package and list it as an entry point:

```toml
[project.entry-points."jig.plugins"]
ohmic = "mypackage.ohmic"
```

## Result

Least mass with at most 8 mV across the link and 60 MPa, on the 2 mm grid
(`numpy` backend):

| | Start | Optimized | Limit |
|---|---|---|---|
| Waist × thickness | 18.0 × 8.00 mm | 23.96 × 8.66 mm | 24 × 12 mm |
| Mass | 44 g | 56 g | |
| Voltage | 10.4 mV | 8.00 mV | 8 mV |
| Peak von Mises | 143 MPa | 55.7 MPa | 60 MPa |

The voltage limit sets the cross-section, about 207 mm². The stress limit
does not bind: the optimizer makes the waist as wide as the pads, which
carries the side load best for that section.

At 1 mm the same design reads 7.97 mV (−0.5%) and 56.3 MPa. A bar of this
section with current entering evenly over its whole end would drop
7.71 mV. The rest is the current spreading out from the 12 × 6 mm pad.

## What is not checked

`jig.validate` re-analyses the stress on body-fitted tetrahedra (56.8 MPa at
2 mm) and reports

```
voltage                        NOT CHECKED: ohmic.Ohmic has no body-fitted model
```

because this plug-in does not give it one. To add it, implement
`Ohmic.prepare_body_fitted` (`TetHeat` in
[`body_fitted.py`](../../src/jig/body_fitted.py) is the model to follow).
