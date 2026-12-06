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
uv run examples/motor_mount/motor_mount.py                   # 3.3 mm grid, checked at 2 mm, about 21 min
uv run examples/motor_mount/motor_mount.py --cases vertical  # designed for gravity alone, about 11 min
uv run examples/motor_mount/motor_mount.py --quick           # 5 mm grid, checked at 2.5 mm, about 8 min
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
| Mass | **158 g** | 149 g |
| Peak von Mises, `vertical` | 53.8 MPa | 65.5 MPa |
| Peak von Mises, `fore_aft` | 35.1 MPa | 41.6 MPa |
| Peak von Mises, `lateral` | 58.9 MPa | 84.9 MPa |
| Peak von Mises, `torque` | 129.9 MPa (≤ 133) | 292 MPa (**fails**, 2.2×) |
| Motor movement, `vertical` | 0.096 mm (≤ 0.1) | 0.096 mm |
| Motor movement, `fore_aft` | 0.027 mm | 0.038 mm |
| Motor movement, `lateral` | 0.096 mm (≤ 0.1) | 0.268 mm (**fails**, 2.7×) |
| Run time | 21 min (20 in `generate`), 260 iterations, one correction round | 11 min (10 in `generate`), 200 iterations |

The mount designed for gravity alone is two flat A-frames, one at each side,
from the bolt bosses up to the flange plate, with nothing between them. They
carry the vertical case and pass it. Sideways and in twist the two
frames bend about their weak axis, so the motor sways 0.27 mm under 3 g of
cornering and the torque case reaches 292 MPa.

Designed for all four cases, the mount keeps the same two A-frames and adds
bracing between them: a horizontal tie across the back of the flange at
about z = 60 mm, an inverted V of diagonals rising from the rear bolts to
that tie, and diagonals crossing between the bolt rows. Those members cost
9 g (6%) and meet every limit on the check grid. Three constraints are
active at once: torque stress and the vertical and lateral motor movement.

### Grid study

The same two shapes on other check grids:

| Check grid | 2.5 mm | 2 mm | 1.67 mm | 1.5 mm |
|---|---|---|---|---|
| All four: mass | 153.9 g | 157.9 g | 156.3 g | 155.2 g |
| All four: peak von Mises, `torque` | 137 MPa | 130 MPa | 151 MPa | 177 MPa |
| All four: motor movement, `vertical` | 0.0988 mm | 0.0960 mm | 0.0996 mm | 0.0995 mm |
| All four: motor movement, `lateral` | 0.0984 mm | 0.0962 mm | 0.1011 mm | 0.1016 mm |
| `vertical` only: motor movement, `lateral` | 0.264 mm | 0.268 mm | 0.277 mm | 0.283 mm |
| `vertical` only: peak von Mises, `torque` | 218 MPa | 292 MPa | 388 MPa | 455 MPa |

**Mass and movement converge; the torque peak does not.**

* Mass agrees within 3% across grids, and movement within 6%. The 2 mm
  check reads movement about 4% low: at 1.5 mm the lateral movement is
  0.102 mm, 1.6% over the limit.
* The torque peak climbs from 130 MPa at 2 mm to 177 MPa at 1.5 mm, 33%
  over the limit. It sits at (69.8, 87.8, 24.8) mm, where a strut meets
  the back of the 4 mm flange plate: a sharp inside corner, whose elastic
  stress has no finite limit, so the reading is set by the grid (the
  [generative bracket](../bracket_generative/)'s bolt bosses do the same).
  Treat the stress there as unresolved, and round that junction before
  relying on it. Checking at 1.5 mm inside `generate` would make the
  correction rounds see it, at about 6 minutes per check on this machine.
* The single-case design fails for a reason no grid changes: its lateral
  movement is 2.6 to 2.8 times the limit on every grid.

The STL holds, besides the part, 10 detached slivers about 0.5 mm thick
(640 of its 75,016 triangles) on the side face y ≈ 2 mm, where members run
along the edge of the design space. They carry no load; delete them before
printing. They come from cutting the density field into a shape next to
the domain boundary, where the fill ramp is cut in half (theory §13.2), not
from the load cases.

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
