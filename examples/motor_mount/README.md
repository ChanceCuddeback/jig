# Motor mount: four load cases at once

A mount for a geared servo motor on a vehicle, generated for every load it
must survive rather than for gravity alone. It shows load cases, remote
loads and the movement of a point off the part: what jig needs for a part
that carries something heavy at an offset.

The motor is a 90 mm frame servo with a planetary gearbox, 10 kg, bolted by
its 90 mm square flange to the outside face of the mount. Its centre of mass
is 110 mm past the flange. The mount bolts to a frame rail below it with
four M8 `BoltHole`s. Every load acts at the motor's centre of mass, so it
reaches the mount as a force and a moment: `LoadPad(about=...)` carries
each case as a `RemoteLoad` ([theory §3.4](../../docs/theory.md#34-boundary-conditions)).
The cases are load factors at the centre of mass, as vehicle equipment is
sized, plus the gearbox's peak torque reaction (an emergency stop):

| Case | Load at the centre of mass |
|---|---|
| `vertical` | 5 g down (bumps): 491 N |
| `fore_aft` | 3 g along the motor axis (braking) + 1 g down |
| `lateral` | 3 g sideways (cornering) + 1 g down |
| `torque` | 150 N·m about the motor axis + 1 g down |

The limits: peak von Mises ≤ 133 MPa (AlSi10Mg yield / 1.5) in the worst
case, and the motor's centre of mass may move at most 0.1 mm in each of the
three translational cases (gear and belt alignment). That movement is
`Displacement(flange.region, direction, point=CG)`: the flange's mean motion
plus its rotation times the 110 mm arm, as if the motor were rigid
([theory (7.3a)](../../docs/theory.md#73-mean-displacement-of-a-region)).
The objective is least mass.

`--cases vertical` generates the same mount for the vertical case alone,
the usual single-load setup, then checks it against all four.

The `lateral` and `torque` cases are not mirror-symmetric, so the whole
mount is analysed (no `symmetry`).

## Run

```bash
uv run examples/motor_mount/motor_mount.py                   # 3.3 mm grid, checked at 2 mm, about 29 min
uv run examples/motor_mount/motor_mount.py --cases vertical  # designed for gravity alone, about 23 min
uv run examples/motor_mount/motor_mount.py --quick           # 5 mm grid, checked at 2.5 mm, about 7 min (no round passes at 5 mm)
```

The times are for `numpy` with PARDISO. Four load cases cost little in the
solve itself (one factorization serves them all), but every stress and
movement response needs an adjoint per case it reads, and `generate` makes
nine stress responses (eight regional ones and the global one): 39 adjoint
right-hand sides per iteration. They go to the solver in one call, which
costs a fraction of 39 separate solves. A density analysis with gradients
on this mount takes 0.55 s at 5 mm and 4.0 s at 3.3 mm (0.85 s and 5.3 s
with one solver call per response); at 3.3 mm most of it is now the
factorization.

Outputs go to `out/<cases>/` next to the script (`--out` to change it). They
are not committed.

| File | Contents |
|---|---|
| `part.json` | The requirements: interfaces, load cases, limits |
| `shape.json` | The generated design, reloadable with `jig.load` |
| `result.json` | Responses on the shape and the run history |
| `cases.json` | Every load case on the shape: peak stress and motor movement |
| `motor_mount.stl` | The shape as a mesh |
| `motor_mount.png`, `motor_mount_history.png` | A render, and the run history |

## Result

Both designs on a 3.3 mm density grid (thinnest member `min_feature` =
8.3 mm), each checked on the shape at 2 mm under all four cases:

| | Designed for all four cases | Designed for `vertical` only |
|---|---|---|
| Mass | **185 g** | 150 g |
| Peak von Mises, `vertical` | 28.3 MPa | 34.1 MPa |
| Peak von Mises, `fore_aft` | 22.6 MPa | 36.0 MPa |
| Peak von Mises, `lateral` | 23.6 MPa | 79.3 MPa |
| Peak von Mises, `torque` | 106 MPa (≤ 133) | 267 MPa (**fails**, 2.0×) |
| Motor movement, `vertical` | 0.068 mm (≤ 0.1) | 0.094 mm |
| Motor movement, `fore_aft` | 0.018 mm | 0.038 mm |
| Motor movement, `lateral` | 0.060 mm (≤ 0.1) | 0.255 mm (**fails**, 2.5×) |
| Body-fitted check (default size) | 1.85 mm: worst peak 122 MPa (137 unaveraged), movement 0.071 / 0.019 / 0.066 mm | 1.71 mm: movement `vertical` 0.097 mm |
| Run time | 29 min: 24 in the optimization (380 iterations, four check rounds; round 0 returned), 4.7 in the body-fitted check | 23 min: 15 in the optimization (380 iterations, four rounds), 6.7 in the body-fitted check |

The mount designed for gravity alone is two flat A-frames, one at each side,
from the bolt bosses up to the flange plate, with nothing between them. They
carry the vertical case and pass it. Sideways and in twist the two
frames bend about their weak axis, so the motor sways 0.26 mm under 3 g of
cornering and the torque case reaches 267 MPa.

Designed for all four cases, the mount keeps the two A-frames and adds
bracing between them. Those members cost 35 g (23%) and meet every limit
on the check grid, with room to spare: no constraint is active. The run
returned its first round. Its three corrections each loosened the
movement targets and read the torque peak over the limit (165, 178 and
151 MPa at 2 mm), so the lightest round that passed was the first.

That peak sits beside the rear bolt bosses, at about (57, 7, 9) mm, in
every round, and the density model does not see it: the shape read 106,
165, 178 and 151 MPa in rounds 0 to 3 where the model read 67, 96, 78 and
58 MPa, a ratio that grew from 1.6 to 2.6. The corrections work on that
ratio, so they cannot fix it. In v0.3 the first correction happened to pass
(158 g, 130 MPa at 2 mm, but 177 MPa at 1.5 mm). This release reinitializes
the generated shape to a signed distance (theory (11.1b)). On the same
density that changes the shape's mass and movement by under 2% but this
peak by up to 14% (a `--quick` run, checked both ways each round), enough to
send the corrections down a different path.

### Grid study

The same two shapes on other check grids:

| Check grid | 2.5 mm | 2 mm | 1.67 mm | 1.5 mm |
|---|---|---|---|---|
| All four: mass | 182.0 g | 185.1 g | 183.9 g | 183.0 g |
| All four: peak von Mises, `torque` | 96.0 MPa | 106 MPa | 110 MPa | 122 MPa |
| All four: motor movement, `vertical` | 0.0698 mm | 0.0683 mm | 0.0694 mm | 0.0699 mm |
| All four: motor movement, `lateral` | 0.0603 mm | 0.0599 mm | 0.0613 mm | 0.0620 mm |
| `vertical` only: motor movement, `lateral` | 0.249 mm | 0.255 mm | 0.263 mm | 0.268 mm |
| `vertical` only: peak von Mises, `torque` | 238 MPa | 267 MPa | 359 MPa | 294 MPa |

**Mass and movement converge; the torque peak does not.**

* Mass agrees within 2% across grids, and movement within 4%.
* The torque peak climbs from 96 MPa at 2.5 mm to 122 MPa at 1.5 mm,
  still 8% under the limit there. It sits beside the rear bolt bosses
  (about (57, 7, 9) mm at 2 mm and 1.5 mm, (59, 89, 9) mm on the other
  side at 1.67 mm): a sharp inside corner where a member meets a boss,
  whose elastic stress has no finite limit, so the reading is set by the
  grid (the [generative bracket](../bracket_generative/)'s bolt bosses do
  the same). The body-fitted check reads the worst case at 122 MPa (137
  unaveraged; an earlier meshing read 129 and 138). Treat the stress
  there as unresolved, and round that
  junction before relying on it.
* The single-case design fails for a reason no grid changes: its lateral
  movement is 2.5 to 2.7 times the limit on every grid.

The four-case STL holds, besides the part, one detached sliver about
0.5 mm thick (16 of its 81,556 triangles) on the side face y ≈ 2 mm, where
members run along the edge of the design space. It carries no load;
delete it before printing. It comes from cutting the density field into a
shape next to the domain boundary, where the fill ramp is cut in half
(theory §13.2), not from the load cases. The single-case STL is one piece.
The body-fitted check's surface, contoured at 0.92 mm, has six such
slivers, 0.6 to 0.95 mm thick, near y = 1.7 mm; fTetWild keeps four of
them (5.7 mm³ in all), and the report lists them as `LOOSE`: held still
and counted in the mass (about 0.04 g), they change no reading.

## How the loads are declared

```python
FORCES = {"vertical": (0, 0, -5 * G), "fore_aft": (3 * G, 0, -G),
          "lateral": (0, 3 * G, -G), "torque": (0, 0, -G)}
flange = jig.LoadPad("flange", at=(75, 50, 60), normal="+x", size=(90, 90), thickness=4,
                     force=FORCES, moment={"torque": (150_000, 0, 0)}, about=CG)
constraints = [
    jig.MaxVonMises(ignore_near_bcs=10 / 3, name="peak_stress") <= 133.3,   # worst of four
    *[jig.Displacement(flange.region, d, case=c, point=CG, name=f"motor_move[{c}]") <= 0.1
      for c, d in {"vertical": (0, 0, -1), "fore_aft": (1, 0, 0), "lateral": (0, 1, 0)}.items()],
]
```

One `MaxVonMises` with no `case` bounds the worst case: the samples of all
four enter one P-norm. `generate` splits it into its eight regional
constraints as usual, each over all four cases. Von Mises stress is the
same for a load and its opposite (the analysis is linear), so one sign per
direction is enough; a failure index with different tension and
compression strengths (Tsai–Wu) would need both signs.
