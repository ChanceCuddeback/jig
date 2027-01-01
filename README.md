# jig

[![CI](https://github.com/ChanceCuddeback/jig/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ChanceCuddeback/jig/actions/workflows/ci.yml?query=branch%3Amain)
[![coverage](https://github.com/ChanceCuddeback/jig/raw/badges/coverage.svg)](https://github.com/ChanceCuddeback/jig/actions/workflows/ci.yml?query=branch%3Amain)

Declarative, physics-constrained CAD optimization on implicit geometry.

jig has two ways to define a part.

**Generative: by requirements.** You state what the part touches and what
it must do: bolt holes here, a load there, keep clear of this, stay under
this stress. `jig.generate` finds where material goes (topology optimization),
checks the result on the real shape, and returns an ordinary shape with
exact, round holes.

```python
bolts = [jig.BoltHole(f"bolt_{i}", at=(0, y, z), axis="-x", size="M6")
         for i, (y, z) in enumerate([(8, 12), (32, 12), (8, 68), (32, 68)])]
pad = jig.LoadPad("load_pad", at=(114, 20, 80), normal="+z", size=(12, 14),
                 force=(0, 0, -3000))
tip_deflection = jig.Displacement(pad.region, direction=(0, 0, -1), name="tip_deflection")
part = jig.Part(
    domain=jig.Domain(lo=(0, 0, 0), hi=(120, 40, 80), voxel=2.5, symmetry="y"),
    material=jig.materials.ALSI10MG_AM,
    interfaces=[*bolts, pad, jig.KeepOut("cable_run", cable)],
    objective=jig.Minimize(jig.Mass()),
    constraints=[jig.MaxVonMises(ignore_near_bcs=10/3) <= 133, tip_deflection <= 0.6],
    process=jig.Process(min_feature=6.25),
)
result = jig.generate(part, check_voxel=1.0)
print(result.report())                           # limits as checked on the shape
jig.realize(result.shape, {}, part.domain).save_stl("bracket.stl")
```

**Parametric: by dimensions.** You draw the layout as a graph of shapes whose
dimensions are named, bounded parameters, and `jig.optimize` sizes them with
exact gradients. Use it when you want to control the layout, or to refine
a generated design.

```python
t_arm   = jig.Param("arm_thickness", 12.0, bounds=(6, 20))
r_strut = jig.Param("strut_radius",   7.0, bounds=(4, 14))
bracket = G.union(plate, arm, G.Capsule(a=foot, b=head, radius=r_strut), blend=8.0)

study = jig.Study(
    geometry=bracket, material=jig.materials.ALSI10MG_AM,
    domain=jig.Domain(lo=(0, 0, 0), hi=(120, 40, 80), voxel=1.5, symmetry="y"),
    supports=[jig.Fixed(bolts_low), jig.Fixed(bolts_high)],
    loads=[jig.Force(tip, (0, 0, -3000))],
    objective=jig.Minimize(jig.Mass()),
    constraints=[jig.MaxVonMises() <= 133, tip_deflection <= 0.6],
)
result = jig.optimize(study, check_voxel=1.0)
print(result.report())                            # limits as checked at 1 mm, tightened if it read over
jig.realize(study.geometry, result.values, study.domain).save_stl("bracket.stl")
```

Either way there are no modelling steps. Parts, studies and shapes
(generated ones included) are plain data: `node.save("x.json")` and
`jig.load("x.json")` round-trip them, and `content_hash()` identifies a
design for caching and provenance.

```python
result.shape.save("bracket_shape.json")          # a generated design, ~0.6 MB
shape = jig.load("bracket_shape.json")            # later: no re-optimization
jig.verify(part.to_study(shape), {}, voxel=1.0)   # re-analyse it on a finer grid
```

## Install and run

The project uses [uv](https://docs.astral.sh/uv/). Python is pinned to 3.13 in
`.python-version`; uv downloads it if needed.

```bash
uv sync                                      # core + dev tools (numpy, scipy, scikit-image, pyvista, threadpoolctl, pytest, pytest-cov, pytest-xdist, matplotlib)
uv sync --extra pardiso                      # + MKL PARDISO sparse solver, x86-64 Windows/Linux (timings: "Accuracy and limits")
uv run jig-install-calculix                  # CalculiX 2.24 from conda-forge, for the tests (the first test that needs it runs this)

uv run examples/bracket/bracket.py --quick                       # 4 mm grid, under a minute
uv run examples/bracket/bracket.py                               # 1.5 mm grid, checked and corrected at 1 mm, 10-30 min (PARDISO)
uv run examples/bracket_generative/bracket_generative.py --quick # generative, 5 mm grid, about 1.5 min
uv run examples/bracket_generative/bracket_generative.py         # generative, 2.5 mm grid, checked at 1 mm, about 12 min (PARDISO)
uv run examples/motor_mount/motor_mount.py                       # four load cases, 3.3 mm grid, checked at 2 mm, about 29 min (PARDISO)
uv run jig-run examples/bracket_generative/bracket_generative.py --voxel 5 --view   # run any part, watch it (below)
uv run pytest                                                    # 977 tests (one opens a window: skipped by default)
uv run pytest -n 2 --dist loadfile                               # ... on two processes: about 6 min on 2 cores, 3 GB of memory
uv run scripts/test_report.py                                    # the same, plus a report (below)
```

`scripts/test_report.py` runs the suite and writes `reports/tests/<time>_<commit>/`
(gitignored): a `report.md` with failures, skipped tests and why, the slowest
tests, time per file and what changed since the previous report, plus
`results.json` and `junit.xml`. `--profile` adds cProfile hotspots and a
`profile.pstats`. Arguments after `--` go to pytest. It exits with pytest's
code.

`uv run pytest -m smoke` runs a quick subset (about 1.5 min with `-n 2`: the model,
solvers, meshers and events; the files are listed in `tests/conftest.py`),
and `--cov` adds coverage. GitHub Actions, on x86-64 and ARM Linux, runs the smoke tests on pushes to
`dev` and on pull requests, and the full suite with coverage, then builds
the sdist and wheel, on pushes to `main`
([`.github/workflows/ci.yml`](.github/workflows/ci.yml)). The coverage
table is on each run's summary page; the HTML report is in its
`test-results` artifact. The badges at the top show the latest CI result
on `main` (GitHub's own badge) and the full suite's line and branch
coverage there. The coverage badge is redrawn after every push to `main`
([`scripts/coverage_badge.py`](scripts/coverage_badge.py)) and kept on the
`badges` branch.

## Backends

The Study is pure data; a backend computes it. jig has one of each kind:
`numpy` for analysis (forward-mode duals for geometry, hand-written adjoints
per response, a sparse direct solve on the CPU) and `mesh` for realization
(sampled SDF to STL, with a choice of [meshers](#meshing-methods)). The solve
uses MKL PARDISO if the `pardiso` extra is installed (x86-64 only), else
SciPy's SuperLU, which is several times slower and needs more memory (see
"Accuracy and limits"). The interfaces are in `backends/base.py`; every entry
point takes `backend=`, a name or an instance, and `JIG_BACKEND` sets the
default.

### Speed

One analysis of the example bracket with PARDISO, in seconds (16-core Intel
CPU, one run per grid, `benchmarks/profile_backends.py`; measured before
right-hand sides were solved one at a time, which made gradients slower):

| Grid | Elements | Gradients (`optimize`) | No gradients (`verify`) | Density (`generate`) |
|---|---|---|---|---|
| 4 mm | 3,000 | 0.49 | 0.16 | 0.045 |
| 2.5 mm | 12,288 | 2.1 | 0.88 | 0.38 |
| 2 mm | 24,000 | 4.1 | 2.0 | 1.2 |
| 1.5 mm | 60,480 | 14.7 | 8.1 | 6.3 |
| 1.25 mm | 98,304 | 28.6 | 19.0 | 15.2 |
| 1 mm | 192,000 | 78 | 72 | 70 |

**Adding a response** is one method:

```python
@dataclass(eq=False)
class TipTemperature(jig.Response, kind="mypackage.TipTemperature"):
    reads = ("temperature",)                      # states some physics must provide
    one_case = True
    region: jig.Region
    name: str = "tip_temperature"
    case: str = ""

    def evaluate(self, view):                     # states (C, n), fields vol, fill: NumPy arrays
        T, row = view.states["temperature"], view.cases(self)[0]
        grad = np.zeros_like(T)
        grad[row] = view.discretization.mean_weights(self.region)
        return grad[row] @ T[row], {"temperature": grad}, None
```

It returns its value and its partial with respect to each state or
material field it reads. jig solves the adjoints, all responses in one
call, and chains them to design parameters or densities. jig's own stress
and displacement responses are registered with the backend instead
(`@NumpyBackend.implements`), for speed.

If your response is the largest value of an element field, say which with
`peak_of = "temperature"`: the [viewer](#the-viewer) then colours that field
up to your limit, with red above it.

### Adding a physics

A study's physics are plug-ins, jig's own included: linear elasticity,
heat conduction and surface pressure use the interface in
[`physics/base.py`](src/jig/physics/base.py) that yours does. A physics is

| You write | What it is |
|---|---|
| a `jig.Physics` | The declaration, on `Study.physics`: the states it `provides`, those it `reads` from another physics, and its settings |
| its `jig.PhysicsSolver` | `solve` (material fields to states) and `vjp` (the same derivative backwards) |
| `jig.Condition`s | What drives it, on `Study.conditions`; using one switches its physics on |
| `jig.Response`s | What the optimizer reads |

A linear field equation needs no `solve` or `vjp`: `jig.LinearVoxelSolver`
has both, and takes the element matrices and the conditions.
[`examples/custom_physics`](examples/custom_physics/) adds electrical
conduction this way in about 60 lines, then sizes a busbar for voltage drop
and stress together.

* jig orders the physics so that each runs after the states it reads, and
  runs the `vjp`s in reverse, so gradients through a chain are exact
  ([theory §7.8](docs/theory.md#78-chained-physics)). Two physics that need each other's states must be written
  as one.
* Your physics can load jig's. One that provides `heat_input` (mW per node)
  heats conduction, and one that provides `force_input` (N per degree of
  freedom) loads elasticity; several are added up. For a film or a pressure
  on the part's surface, subclass `jig.SurfaceFilm` or `jig.SurfacePressure`
  and return its values: jig supplies the area and its derivatives. Its
  `on_mesh` returns them at points of the surface, for the body-fitted check.
* A condition must be one its physics reads. One that names
  `HeatConduction` but is none of its kinds is refused, not left out.
* Studies that use your classes save to JSON and load again. For `jig-run`
  and sweep workers, which never import your module, list it under the
  entry point group `jig.plugins` in your package.
* `PhysicsSolver.element_fields` names the fields to record, one value per
  element. `jig-view` shows any of them (`--field potential`).
* Name your classes with a prefix (`kind="mypackage.Ohmic"`). A name jig
  already uses is refused.
* The body-fitted check has no model of your physics unless you give it one
  (`Physics.prepare_body_fitted`, `Response.check_body_fitted`). Without
  one, its responses are reported as `NOT CHECKED`, and `generate` judges
  them on the voxel check.

The design, and what is planned on top of it, is in
[docs/design/multiphysics.md](docs/design/multiphysics.md).

### Meshing methods

`jig.realize(shape, values, domain, resolution=h, method=...)` chooses how
the sampled SDF becomes triangles. The methods are defined in
[theory §11.1](docs/theory.md#111-surface-extraction).

[`benchmarks/surfaces.py`](benchmarks/surfaces.py) compares them on five
shapes whose volume, area and edges are known exactly. The shapes are a
sphere, a cylinder, and a box, a plate with a bolt hole and a 1.5 mm wall,
the last three turned off the grid axes. The table gives means over those
five shapes from one run of the script; the `dual-contouring` rows are
from a later run, after its crossings were made exact. Distances are in
units of `h`.

| `method` | h | Volume error | Hausdorff | Median distance from sharp edges | Slivers (< 10°) | Valid on all 5 shapes |
|---|---|---|---|---|---|---|
| `mc` (default) | 1 mm | 1.50% | 0.53 h | 0.37 h | 10% | yes |
| | 0.25 mm | 0.095% | 0.47 h | 0.37 h | 12% | yes |
| `mc-project` | 0.25 mm | 0.085% | 0.46 h | 0.35 h | 12% | yes |
| `dual-contouring` | 1 mm | 0.27% | 0.20 h | 0.008 h | 0.7% | **no** |
| | 0.25 mm | 0.016% | 0.21 h | 0.003 h | 0.2% | **no** |

* **Marching cubes chamfers sharp edges.** Volume error falls as h² on
  every shape. The distance from sharp edges to the mesh, though, stays at
  0.3 to 0.4 h, a chamfer about a third of a cell deep, so the Hausdorff distance
  converges only to first order on the box, cylinder and plate.
  `mc-lorensen` gives the same results except in ambiguous cells.
  `mc-project`'s Newton step improves volume error by about 10%, because it
  moves vertices onto the surface but not out to the edges.
* **Dual contouring keeps edges, but its meshes are not manifold.** It
  finds each edge crossing exactly, as Ju et al. do, so its vertices land
  on sharp edges to within 0.003 to 0.008 h (median). Its volume error is
  about 6 times lower than `mc`'s at 1 mm and finer. On smooth convex
  surfaces it sits slightly outside the surface (sphere: +0.25% volume at
  1 mm, +0.056% at 0.5 mm), because its vertices lie where tangent planes
  meet. But one vertex per cell
  cannot represent a cell that two sheets of the surface cross. On the
  rotated box, the plate and the thin wall it leaves 3 to 30 non-manifold
  edges, and their number grows as the grid is refined (box: 3, 4, 9, 15
  at 2, 1, 0.5, 0.25 mm). Tools that need a 2-manifold, such as mesh
  booleans and some slicers, may reject or repair such an STL.
  [Manifold dual contouring](docs/theory.md#111-surface-extraction) is the
  known fix; jig does not implement it yet. On the bracket's smooth, blended
  geometry no method produced a non-manifold edge. The body-fitted check
  builds its surface with dual contouring for its edges; fTetWild accepts
  non-manifold input, so it is fine for analysis.
* **Under-resolved walls are lost by every method.** At h = 2 mm, the 1.5 mm
  wall loses 37% to 65% of its volume, whichever method is used.
* **Cost:** sampling the SDF dominates at fine grids. Dual contouring
  needs up to 4 times the memory: 561 MB against 133 MB for the plate at
  0.25 mm. Timings in this run are rough, because other jobs were loading
  the CPU.

`mc` stays the default because it always produced a closed manifold mesh.
For a part with sharp edges whose dimensions matter, use
`method="dual-contouring"` and check the STL in your slicer. Run
`uv run benchmarks/surfaces.py --quick` (about 35 s) for your own
numbers; the report goes to `reports/benchmarks/`.

### Optimizers for `generate`

`jig.generate(part, optimizer="mma" | "gcmma" | "oc")` chooses how the
densities are updated ([theory §10](docs/theory.md#10-optimizers)).
[`benchmarks/optimizers.py`](benchmarks/optimizers.py) compares the three.
It records every run, so `jig-view` can replay it, and it reads every metric
back from the recorded events. Each design is judged on its shape check:

| Case (shape check) | `mma` (default) | `gcmma` | `oc` |
|---|---|---|---|
| Generative bracket, least mass (2 mm) | 111 g, 300 analyses | **94 g (−15%)**, 1503 analyses | cannot (stress limit) |
| Generative bracket, stiffness (2 mm) | 846 N·mm, 120 analyses | **772 N·mm (−8.8%)**, 369 analyses | 842 N·mm, 120 analyses |
| Cantilever, stiffness (1.25 mm) | 100 N·mm, 100 analyses | **99.2 N·mm (−1.3%)**, 256 analyses | 99.9 N·mm, 130 analyses |
| Cantilever, least mass, stress ≤ 184 MPa (1.25 mm) | **14 g**, 160 analyses | 6 g, **fails** (stress +10%), 409 analyses | cannot |
| L-bracket, least mass, stress ≤ 120 MPa (1.25 mm) | **fails** (stress +811%) | **fails** (stress +150%) | cannot |

The table gives each optimizer at its default settings, judged on the shape
check at the grid in brackets. The density model ran on a 5 mm grid for the
generative bracket (the example's `--quick` settings) and on a 2.5 mm grid
for the two small parts. The report also runs each small part at half and
at double the default move limit.

* **GCMMA gives the best designs where it meets the limits, at 2.5–5 times
  the analyses.** Each step costs extra analyses to keep its approximations
  conservative. In return it overshoots far less: on the stress cantilever,
  away from the β steps, the density model's stress overshot its target by
  at most 5% with GCMMA against 115% with MMA. On the stress cantilever,
  though, its much lighter design still failed the shape check by 10% after
  two correction rounds, where MMA's heavier one passed.
* **MMA is sensitive to its move limit on stress problems.** On the stress
  cantilever the default move of 0.05 passed. Half that failed by 9%, and
  double it failed by 160%. On the stiffness cantilever the move limit barely
  mattered: all nine runs landed between 98.7 and 103 N·mm.
* **OC matches MMA on stiffness problems and does nothing else.** It refuses
  stress limits and more than one constraint.
* **The L-bracket fails for every optimizer, and the case is to blame.** Its
  keep-out box leaves a sharp re-entrant corner, a true stress singularity,
  so the finer the check, the higher its stress. It needs a rounded corner
  before it can rank optimizers.
* **Spikes at β steps hit every optimizer alike.** When the projection
  sharpens, the densities move without the optimizer: up to +76% stress on
  the MMA cantilever run and +109% on the GCMMA one. The report shows these
  in their own column.

`mma` stays the default: it costs one analysis per step and passed the most
shape checks. Use `gcmma` when analyses are cheap relative to the value of a
lighter or stiffer part, and check the shape. `uv run benchmarks/optimizers.py
--quick` takes about 6 minutes. The full study's 26 runs add up to 48
minutes. Another job was loading the CPU while they ran, so the times in the
report are rough; the analysis counts are not affected.

### The shape stage

With a `check_voxel`, `generate` ends with a second stage (`shape_stage=False`
turns it off; `jig.refine(result)` runs it on a result you already have). It turns
the density design into a smooth B-spline level set
and optimizes that surface with the finite-cell model: the same model the
shape check uses ([theory §11.2](docs/theory.md#112-the-shape-stage-optimizing-a-smooth-level-set),
[design note](docs/design/shape-stage.md)). The part it returns is the
surface that was optimized, with no voxel staircase. The density stage still
chooses where members go; the shape stage sizes and shapes them. A part that
touches another elastic body does without it.

```python
result = jig.generate(part, check_voxel=2.5)      # stage on the check's grid, 30 steps
smooth = jig.refine(result, check_voxel=1.0)      # or refine a finished result
```

Least mass, density voxel 5 mm, check and stage 2.5 mm, the design then read on the
body-fitted mesh:

| Part | Density stage | With the shape stage | Its buckling factor |
|---|---|---|---|
| PLA bracket, glued to the wall, 1 mm sag | 35.6 g | 29.1 g | 3.5 |
| The same, bolts and wall contact | 42.4 g | 29.8 g | 3.4 |
| PLA bracket, clamped, 1 mm sag | 39.9 g | 26.4 g | 2.3 |
| The same, limited by stress | 56.6 g | 35.2 g | 3.6 |
| ALSI10MG bracket, 3 kN | 159 g | 88 g | 5.3 |
| The same, limited by stress | 180 g | 120 g | 8.5 |

All of these meet their limits there within `check_tol` (2%). The stage takes one to
two minutes of each run on two cores.

It keeps the material that carries an interface, and a buckling factor of
`min_buckling_factor`, or of 3 where the part asks for no more than 1 (less if it
started with less). If it does not improve on the density stage's design, that is
what you get, and the message says so.

Members are held to a **minimum thickness**: `Process(min_thickness=2.0)`
(mm), and by default at least two voxels of the stage's grid, because
thinner members read low there. The report names the thinnest one found. It
is a constraint of the optimization, not a guarantee, and in the density
stage it only widens the filter. Where a bolt or load pad hangs by a neck under one
voxel of the check, the check cannot tell the stress there: the report says
`[UNSURE] necks`, and the design does not pass.

**Judge its results on a finer grid than the stage's, or on the body-fitted
mesh.** `generate` runs the body-fitted check by default;
`jig.refine` does not, so call `result.validate()`. On a 40 mm test
cantilever at a 150 MPa limit (stage at 1 mm, checks at 0.8 mm), three runs
returned 3.8 to 4.3 g reading 137, 149 and 150 MPa on the body-fitted mesh,
from a density design of 8.9 g; one of them still read 180 MPa on its own
check, and was reported as failing. Without the minimum thickness, two of
three failed, at 227 and 1175 MPa (theory §11.2, (11.11c)). An earlier version
could also pass a part that was in two pieces; that is fixed ((11.11a)).

The figures below are from before both changes, and have not been rerun.
On the generative bracket the slope stayed near 1 (median 0.89), and the
solid inside the surface agrees with the check (125 against 117 MPa; mass
and deflection within 0.1%). There it does not pay off either. At its defaults (1.5 mm stage grid, checked at 1 mm) the best
passing design weighed 80 g at 117 MPa on the shape at 1 mm, against 75 g at
124.5 MPa from the density stage alone. The 1 mm peaks sit where generated
material meets the load pad and the bolt bosses, re-entrant corners that a
1.5 mm grid does not resolve: the stage saw 71–85 MPa where the check found
117–231 MPa, and the ratio changed from round to round, so retargeting could
not settle (design note §17). Known limits: it moves
stress limits up and down by ±10% from step to step, so it returns its best
step within the targets, and its stress gradients are deliberately
approximate (theory §11.2).

**Adding a backend:** subclass `AnalysisBackend` (implement `prepare`
returning an `Analysis` whose `run` returns an `Evaluation`) or
`RealizationBackend` (implement `realize` returning anything with
`save_stl`), then decorate the class with `@register_analysis` or
`@register_realization`. Grid, supports, loads and region node sets come
from the shared `physics/discretize.Discretization`.

## Watching a run

`optimize` and `generate` report each step as an **event**, a JSON header
plus optional per-element arrays, to any number of listeners. The console
output is one listener (`verbose=True`); a `Recorder` writes the run to disk
as it goes; any callable can stream it elsewhere.

```python
rec = jig.Recorder("runs")                       # writes runs/<run id>/
result = jig.generate(part, check_voxel=2.0, on_event=[rec, my_listener])

for ev in jig.RunReader(rec.path).events():      # or .follow() while it runs
    if ev.type == "evaluation":
        rho = ev.arrays["rho"]                   # density, one value per element
    elif ev.type == "check":
        print(ev.data["shape"])                  # the shape's responses at 2 mm
```

| Event | When | Carries |
|---|---|---|
| `run.started` | first | The problem: definition, objective, constraints with units, settings |
| `grid` | before first use | Voxel grid (size, origin, element edge); for `generate`, which voxels are fixed |
| `round.started` | each round | `generate`: the targets the density model aims at |
| `evaluation` | each analysis | Responses; density `rho` and each physics' field per element (`von_mises`, `failure_index`, `temperature`) |
| `check` | each shape check | The shape's responses and stress field on the check grid |
| `validation` | once, at the end of `generate` (unless `validate=False`) | The body-fitted check of the returned shape: responses, and its mesh's surface with nodal stress |
| `run.finished` | last, always | Status (`converged`, `stopped`, `failed`, `cancelled`), result, final fields |

A listener that raises `jig.CancelRun` stops the run cleanly.
`jig.events.encode(event)` packs an event into one binary message for a
socket or queue. [docs/icd.md](docs/icd.md) specifies the events, grids,
encodings and the run directory, and is the contract for viewers and
services built on them.

### Running a part

`jig-run` runs a part or study from a file, records it and, with `--view`,
opens the viewer on it as it goes. The target is a `part.json` (run with
`generate`), a `study.json` (run with `optimize`), or a Python file that
defines `build_part()` or `build_study()`, like the examples.

```bash
uv run jig-run examples/bracket/bracket.py --voxel 4 --view         # optimize the parametric bracket, watch it
uv run jig-run my_part.json --check-voxel 1 --out out/my_part       # generate, then check the shape at 1 mm
uv run jig-run examples/bracket_generative/out/mass/part.json --voxel 5 --maxiter 100
```

| Option | Meaning |
|---|---|
| `--voxel MM` | Analysis grid. A script's builder gets it as `voxel=`; a JSON target's domain is replaced (the file is not changed). Default: the target's own. |
| `--check-voxel MM` | Re-analyse the result on this grid: `generate`'s shape check, or `verify` for a study. |
| `--validate MM` | A part only: the element size of the body-fitted check (`generate(validate=...)`), which analyses the shape on 10-node tetrahedra, corrects one that fails, and judges the design on that. On by default at half the analysis voxel. |
| `--no-validate` | A part only: skip the body-fitted check. |
| `--backend` | `auto` (default), or a backend of your own. |
| `--maxiter N` | Optimizer iterations; default: the driver's own (200 for `generate`, 40 per round for `optimize`). |
| `--out DIR` | Default `out/<name>`. Gets `part.json` or `study.json`, the design (`shape.json` or `values.json`), `result.json`, an STL, and the recorded run in `runs/`. |
| `--view` | Open `jig-view` on the run in its own window. |
| `--sweep NAME=V1,V2` | Run a sweep instead (next section); repeat to cross several names. With `--workers`, `--threads`, `--rerun`. |

A recorded run replays later with `uv run jig-view <out>/runs`.

### Sweeps

`jig.sweep` runs one part or study at many points, in parallel, and
tabulates how each point did on its shape check. A point sets arguments of
the builder (a material, a limit, a voxel size) and options of the driver
(`optimizer`, `move`, `maxiter`, `check_voxel`); lists are crossed.

```python
def build(limit=0.6, material="alsi10mg"):          # any function that returns a Part or Study
    ...
result = jig.sweep(build, {"limit": [0.4, 0.5, 0.6], "move": [0.025, 0.05]},
                   out="out/trade", check_voxel=1.0)
print(result.table())                                # one row per point, judged on the shape check
result.best()                                        # the best feasible row
```

```bash
uv run jig-run examples/bracket_generative/bracket_generative.py --voxel 5 --check-voxel 2.5 \
    --sweep material=alsi10mg,pla --sweep move=0.025,0.05,0.1
```

Six points of the generative bracket at 5 mm, checked at 2.5 mm, from the
command above (mass in kg, stress in MPa, deflection in mm):

| material | move | mass | max_von_mises | tip_deflection | max_failure_index | feasible |
|---|---|---|---|---|---|---|
| alsi10mg | 0.025 | 0.08164 | 136.3 | 0.3106 | | **no** |
| alsi10mg | 0.05 | 0.09635 | 134.8 | 0.2571 | | yes |
| alsi10mg | 0.1 | 0.09755 | 139.4 | 0.2486 | | **no** |
| pla | 0.025 | 0.04079 | | 0.5195 | 0.4493 | yes |
| pla | 0.05 | 0.03461 | | 0.7008 | 0.6003 | yes |
| pla | 0.1 | 0.03353 | | 0.7343 | 0.6588 | yes |

The AlSi10Mg bracket fails its 133 MPa limit at two of the three move
limits (+2.5% and +4.8%, beyond the 2% tolerance). That is the move-limit
sensitivity the optimizer study found ("Optimizers for `generate`"), and it
is what a portfolio sweep is for. The two materials carry different loads
(3 kN and 300 N), so `best()`, which compares the objective across every
point, is only meaningful within one material here.

* **Each point runs in its own process.** The builder runs in the calling
  process; the Part or Study goes to the worker as JSON, so the builder
  need not be importable. By default there is one worker per point, up to
  the cores, and the cores are shared out as MKL threads for PARDISO, so
  workers × threads never exceeds them. `workers=` and `threads=` (or
  `--workers`, `--threads`) override this; lower `workers` for fine grids,
  whose factorizations need gigabytes each. A process the system kills, as
  it does when memory runs out, fails its own point only.
* **The result of a point does not depend on the budget.** With 6 workers
  and with 1, all six points above gave the same iterations and the same
  numbers, bit for bit. That holds because jig runs NumPy's own BLAS on
  one thread and PARDISO is reproducible on any number (see "Accuracy and
  limits", sparse solver). The same
  six points took 167 s with 6 workers and 494 s with 1, while another job
  was loading the CPU; without that load, an earlier 6-worker run took
  156 s.
* **Points are cached by content.** A point whose Part or Study, options
  and backend are unchanged is read back from `out`, not run again, so
  extending a sweep runs only the new points. A change to jig's own code
  (other than `view.py` and `viz.py`) runs every point again, so a fix
  to the physics never meets an old result. Points that failed (the
  error is in their row) run again; `rerun=True` or `--rerun` runs every
  point.
* **Output.** `out/summary.csv` and `out/sweep.json` have one row per point:
  the judged responses, the violation of each constrained response (a
  fraction of its limit, or in the response's unit for a limit of 0; the
  worst if it has several limits), whether the point is feasible, what it
  was judged on (the body-fitted check with `validate`, else the shape
  check, or the density model or analysis grid without `check_voxel`), its
  status and time.
  `out/points/<key>/` holds what `jig-run` writes for one target, and
  `out/runs/` every run's events: `uv run jig-view out/runs` replays them.
* A script that calls `jig.sweep` must do so under
  `if __name__ == "__main__":`, because workers start by importing it
  again (Windows and macOS start processes by spawning).

### The viewer

`jig-view` draws a recorded run in 3D while it runs, or replays it after.
It draws with PyVista, a core dependency.

```bash
uv run examples/bracket_generative/bracket_generative.py --quick --record runs   # one terminal
uv run jig-view runs                                           # another: the newest run in runs/
uv run jig-view runs --next                    # the first run to start after this: launch in any order
uv run jig-view runs/<run id> --delay 0.05     # replay a finished run slowly
uv run jig-view runs --screenshot view.png     # no window: save the final view
uv run jig-view runs --field temperature       # colour by this field
uv run jig-view runs --range 0 50              # fix the colour scale
```

The test suite draws the viewer off screen. `JIG_TEST_WINDOWS=1 uv run pytest
tests/test_view.py` also opens a real window for a few seconds and checks
that it updates as events arrive.

![jig-view on the quick generative run](docs/images/jig-view-generative.png)

For `generate`, the window has three panels:

* **Left:** the density model's current design at the analysis grid (here 5
  mm). It is the ρ = 0.5 surface, here coloured by von Mises stress up to the
  stress limit, with red above it.
* **Middle:** the latest shape check, the generated shape re-analysed on
  the finer check grid (here 2 mm). When the run ends it shows the check of
  the round `generate` returned. This panel, not the left one, is what the
  part is judged on. When the run ends with a body-fitted check (the
  default) it shows that instead: the surface of the tetrahedral mesh, coloured
  by the same field at its nodes, with the voxel check's verdict beneath.
* **Right:** each constraint over the iterations as value / limit (a
  response with two limits has two curves; for a
  limit of 0, 1 + value / initial value, so its limit is the line at 1
  too), and the objective as value / initial value. Dots mark the shape
  checks, diamonds the body-fitted check. The gap between a dot and its line
  is the gap between the density model and the shape that check-and-correct
  closes ([theory §12](docs/theory.md)).

The surfaces are coloured by one field of the run: `von_mises`,
`failure_index` (when the study has a `MaxFailureIndex`), `temperature`, or a
field of [your own physics](#adding-a-physics). Without `--field` it is the first of those
that a constraint limits, else the first there is.

* The scale ends at the lowest limit on that field, with red above it. Only a
  response that is the field's largest value counts: a `MaxTemperature` limit
  colours `temperature`, a pressure-drop limit colours nothing.
* Without such a limit it ends at the field's largest value, and nothing is red.
* `--range LOW HIGH` fixes it, and nothing is red.

Red marks places to look at, not the verdict: the field also covers what the
response leaves out (`ignore_near_bcs`, other load cases). The titles give the
responses against their limits.

For `optimize` there is no check panel. The left panel shows the shape on
the analysis grid, where stresses are surface-recovered.

The viewer reads only the run directory, so it can watch a run in another
process or one copied from another machine. `jig.view.RunView` is the same
view as a class: feed it events and call `draw()`. Off screen
(`RunView(off_screen=True)`), that renders frames of a run to images.

## How it works

```
Param / Expr graph ──► SDF graph ──► fill of 3x3x3 sub-cells ──► hex8 FEM ──► responses
     (declarative)      (smooth        per voxel                (finite-cell    mass, compliance,
                         booleans)                               stiffness)      displacement, stress
        ▲                                                                            │
        └──────────── d(response)/d(param): forward-mode AD x adjoint FEM ◄──────────┘
```

| Layer | File | Notes |
|---|---|---|
| Ops | `ops.py` | The array functions geometry is written against; `NumpyOps` (dual numbers). |
| Autodiff | `ad.py` | Forward-mode dual numbers on NumPy, used by the `numpy` backend. Cost is O(params x points), which fits CAD. |
| Parameters | `expr.py` | `Param`, `Const`, and arithmetic. Every node serializes to JSON. Params are shared by name. |
| Geometry | `geometry.py` | Sphere, Box (rounded), Cylinder, Capsule, Union/Difference/Intersection with `blend`, Offset, Shell, `Revolve` (a turned profile), `Sweep` and `RectSweep` (round and rectangular channels along a path), `PolarArray`, `Gyroid`, `SampledField` (a gridded distance field, used for generated designs). |
| Physics | `physics/fem.py`, `physics/discretize.py` | Trilinear hex elements on a regular grid; the geometry is never meshed. Two material models (below): finite cell for shapes, SIMP for densities. Discretization (grid, BCs, regions, surface stress recovery) is shared by all backends. |
| Physics interface | `physics/base.py`, `physics/linear.py` | What a physics is (`Physics`, `PhysicsSolver`, `Condition`), the order they run in, and the ready-made solvers. jig's own are `physics/elasticity.py`, `heat.py` and `loads.py`. See "Adding a physics". |
| Surface conditions | `physics/surface.py`, `loads.py` | The area of the part's own surface, and what acts on it: films and pressure. See "Films and pressure on the surface". |
| Contact | `contact.py`, `bodies.py`, `physics/contact.py`, `physics/joined.py` | `Contact(name, against, friction, stiffness)`: an obstacle of any shape, or an elastic `Body`, that the part presses on, slides along and leaves; `ContactForce`, `ContactPressure`. One law and one solver for the voxel grid and the tetrahedra. See "Contact". |
| Materials | `materials.py` | `ElasticMaterial` interface: elasticity and failure-index form. `Material` (isotropic) and `OrthotropicMaterial` (axes along the grid; FFF prints). See "Materials". |
| Responses | `responses.py` | Declarations only: `Mass`, `Volume`, `Compliance`, `Displacement(region)`, `ReactionForce(region, direction)` and `ReactionMoment(region, direction, about=...)` (what a support takes: a bolt's pull-out, a face's clamp force, an insert's torque; [theory §7.5](docs/theory.md#75-reaction-at-a-support)), and the stress responses `MaxVonMises` (MPa) and `MaxFailureIndex` (stress over strength, 1 at failure), both P-norms recalibrated to the surface peak. `response <= limit` (or `>=`) builds a `Constraint`; the limit can have any sign or be 0, and one response can have several (`sag <= 0.1`, `sag >= 0.05`). Violations and `check_tol` are fractions of the limit, or for a limit of 0 amounts in the response's unit (0.02 is 0.02 N for a clamp force). Labels must be unique. Loads: `Force` (spread evenly) and `RemoteLoad` (force and moment at a point), each in an optional load case (see "Load cases"). Supports: `Fixed(region, dofs)` and `Spring(region, stiffness)`, springs to the ground of a total stiffness (N/mm) along each axis, spread evenly ([theory §3.4](docs/theory.md#34-boundary-conditions)); a reaction on a spring's region is the force on the springs. |
| Backends | `backends/` | `base.py` (interfaces, `Evaluation`, registry), `numpy_backend.py`, `mesh.py`, `contour.py` (dual contouring). |
| Study | `study.py` | Declarative bundle. Regions are shapes, not face IDs, so they survive topology changes. Supports a mirror-symmetry plane (checked: see "Symmetry"). `inclusions` holds fixed bodies of a stiffer material, bonded in: `Inclusion("insert", shape, jig.materials.BRASS_C36000)` for a heat-set insert. They take the part's elasticity scaled to their modulus, and are left out of its mass and stress ([theory §5.5](docs/theory.md#55-inclusions)). |
| Optimizer | `optimize.py` | SLSQP on normalized variables. Runs in rounds with stress-aggregate recalibration; the scales live on the `Analysis`, so studies are never modified. With `check_voxel`, checks the optimum on a finer grid, with an error bar (`errorbars.py`), and tightens any limit it reads over (theory §10.2, (12.2)). `verify()` re-analyses a design on another grid. |
| Interfaces | `interfaces.py`, `fasteners.py` | `Part`, `BoltHole`, `HeatSetInsert`, `LoadPad`, `KeepOut`, `KeepIn`, `Process`. Each interface compiles to required solid, required void, supports and loads. A `BoltHole` sizes its boss, seat and clear path from a `Fastener`: ISO socket, button, countersunk (a 90° cone, head flush with the seat) or hex head, an optional ISO 7089 washer, and the tool's diameter and reach (a hex head clears a drive socket, not just the head). `size="M6"` alone is a socket-head screw. With `stiffness` (the bolt's axial stiffness, e.g. `Fastener("M6").axial_stiffness(grip=8)`, VDI 2230) and `preload`, the bolt is a spring on the seat holding the face to the wall, and `tension()` and `clamp()` give its tension and the face's remaining clamp force, to limit against the bolt's `proof_load("8.8")` and a residual clamp. Generated shapes are cut to the domain box, so faces on its walls (mating faces) come out flat. A `HeatSetInsert` (diameter and length from the insert's datasheet) cuts its pilot hole, puts a brass inclusion in it, and either holds the part at its screw (a mount) or carries a force and moment in through it; `preload` adds the screw's tension, and `pull_out()` and `torque_out()` are the responses to limit against the insert's rating ([theory §9.1](docs/theory.md#91-interfaces-and-passive-elements)). A `LoadPad` takes one force or one per load case, an optional moment, and an optional point the load acts at (`about`). |
| Joints | `joints.py` | `Joint(bolts).checks(material)` and `bolt.checks(material)`: crushing under the head, the bolt's proof stress, opening and slip, as constraints on `BoltStress`, `PreloadNeeded` and the clamp force. See "Bolted joints". |
| Generation | `topology.py`, `optimizers.py`, `mma.py` | Density filter, projection with continuation, density-to-shape conversion. Drives any backend through `Analysis.run_density`. The optimizer is pluggable: `generate(part, optimizer=...)` with `"mma"` (the default), `"gcmma"` (MMA with conservative inner iterations, several analyses per step) or `"oc"` (optimality criteria: least compliance under one volume or mass limit only), or an `Optimizer` instance such as `jig.GCMMAOptimizer(max_inner=5)`. [Theory §10](docs/theory.md#10-optimizers) describes each. The protocol in `optimizers.py` has hooks for problems an optimizer cannot solve (`supports`), extra analyses within a step (`probe`), and changes of β or targets (`phase`); `@register_optimizer` adds one. |
| Printing | `printing.py` | `Process(build="+z", max_overhang=45)`: Langelaar's additive manufacturing filter in the density stage. `overhangs()` measures any surface, `print_orientations()` ranks the six ways up. See "Print direction and overhang". |
| Sweeps | `sweep.py`, `run.py` | `jig.sweep` and `jig-run --sweep`: a part or study at many points, one process per run, cached by content (see "Sweeps"). |
| Run events | `events.py`, `recorder.py` | Events, listeners, the binary message encoding, run directories ([docs/icd.md](docs/icd.md)). |
| Errors | `errors.py` | Bad input raises `jig.ModelError` (a `ValueError`) with what to change: a negative modulus or a Poisson's ratio of 0.5 or more, Param bounds that exclude the value, an unknown backend or optimizer, a region that selects no nodes, a stress response that reads no element, supports that leave the part free to move (each free slide and turn is named). Declarations check themselves when built. `jig.SolverError` is a failure on a model that passed the checks: of the solver, or a response that comes out NaN or infinite during a run. Both derive from `jig.JigError`; `jig-run` prints a `JigError` as one line, and any other exception keeps its traceback. |

## Theory

[docs/theory.md](docs/theory.md) is the theory manual. It states every model
behind `optimize` and `generate` in one notation (finite cell and SIMP
models, sensitivities, stress aggregation and recovery, filter, projection,
MMA, density-to-shape conversion, check-and-correct), maps each symbol to
the code, and lists the open problems. Update it with any change to the
mathematics.

[Theory §13.4](docs/theory.md#134-provenance-what-is-standard-adapted-or-jigs-own)
marks each method as standard (as published), adapted (the departure is
stated) or jig's own. `tests/test_conformance.py` holds the standard and
adapted methods to their sources:

* the element stiffness to top3d's (Liu & Tovar 2014);
* the filter and optimality-criteria step to top88's (Andreassen et al.
  2011);
* MMA to Svanberg's `mmasub` and his 1987 cantilever;
* remote loads to Nastran's RBE3;
* the B-spline field to SciPy's.

[docs/design/standardize.md](docs/design/standardize.md) is the plan for
the rest.

## Analysis model

The grid is the same in every run, but there are two ways to put material
on it, chosen by what is being analysed.

**An explicit shape** (`study.evaluate`, `jig.optimize`, `jig.verify`, and the
shape check in `jig.generate`) uses the **finite cell** model. Each voxel is
split into 3 x 3 x 3 sub-cells (`Settings.cells`). A sub-cell's stiffness
counts in proportion to how much of it is inside the shape, read from the SDF
at its centre, and nothing is penalized. A voxel the surface cuts therefore
gets the stiffness of the material it holds, where it holds it. The fill ramp
is the integral of a hat function one sub-cell wide. Hats one sub-cell apart
sum to exactly 1, so the fills of a column of sub-cells add up to a linear
function of a face's position. Volume follows the geometry with no voxel
staircase, and every response is C1 in the design parameters.

Stress is sampled at the sub-cell centres. The optimizer's aggregate uses
those samples, so it is differentiable. The peak you are shown
(`Evaluation.peaks`, `verify`, reports) is **recovered on the surface**:
samples within a sub-cell of the surface are moved onto it along the SDF
gradient, staying inside their element, and stress is evaluated there from
that element's displacement field. A voxel less than a quarter full hangs on
nodes that little material holds, so it is read after those nodes are put
where the well-filled voxels under the surface carry them
([theory §8.7](docs/theory.md#87-reported-peak-surface-recovery-model-a-only)).
The aggregate is then rescaled to match that peak.

**A density field** (`Analysis.run_density`, what `jig.generate` optimizes)
uses classic SIMP: one stiffness per element, `emin + (1 - emin) rho^3`,
with stress at the element centre relaxed by `rho^0.5`. Penalization is right
here, because it pushes the optimizer toward solid-or-void designs. It is
wrong for analysing a shape. Until v0.2, shapes were analysed this way too,
and the result was 25-60% too soft and did not converge (table below).

### Validation (`tests/test_validation.py`)

Against closed-form solutions, through the public API. "Cut" means the
surfaces fall inside voxels, which is the usual case for a real part.
Errors are value / reference - 1.

| Case | Grid | Deflection | Peak surface stress | Before v0.2 (deflection / stress) |
|---|---|---|---|---|
| Four-point bending, 10 mm deep, aligned | 2.5 mm (4 voxels deep) | -1.7% | -2.3% | +37% / -4% |
| | 1.25 mm (8 deep) | +0.5% | -0.0% | +26% / +4% |
| Four-point bending, cut | 2.5 mm | -6.8% | -6.5% | +50% / +13% |
| | 1.25 mm | -1.7% | -1.8% | +41% / +11% |
| Plate with hole, Kt (Heywood, d/W = 0.25) | 2.5 mm (2 voxels per radius) | n/a | -1.2% | -18% |
| | 1.25 mm | n/a | +2.2% | -4% |
| Concave fillet, 4 mm radius (231 MPa, the body-fitted check) | 1.5 / 1 mm | n/a | +3.9% / +2.6% | |
| | 0.75 / 0.6 mm | n/a | -0.3% / -1.0% | |

The tests hold these within 5% at eight voxels through a member, 10% for
the hole and 5% for the fillet at 1 and 0.75 mm. At 0.625 mm the hole reads
-0.1% against Heywood's formula, which is itself approximate for a plate of
finite thickness. At four voxels through a
member the model is 6-7% stiff and reads stress 6-7% low when surfaces cut
voxels, which is not conservative. Keep members at least six voxels thick
where stress matters, or check on a finer grid.

### The body-fitted check (`jig.validate`)

`jig.validate(study, values, size=1.0)` analyses the exported shape again,
on a mesh that follows its surface. It uses the methods commercial codes
use, and nothing in it is jig's own: the surface by dual contouring,
tetrahedra by fTetWild, 10-node elements (Ansys SOLID187, CalculiX
C3D10) with their boundary nodes on the true surface and its sharp edges,
consistent loads, and averaged nodal stress. It reads the same study as
the voxel model (supports, loads, inclusions, every response) and returns
a `Validation`. That is an `Evaluation` with the mesh, the per-node
fields, the unaveraged peak beside each averaged one, and the buckling
factor of each load case. Theory manual §11.3 and §11.4.

```python
v = jig.validate(study, size=1.0)
print(v.summary())           # responses, unaveraged peaks, mesh size and surface error
v.responses["max_von_mises"] # peak averaged nodal stress, the number Ansys reports
```

Its element matches CalculiX's C3D10 to print precision (7 digits) on the
same mesh, with isotropic and anisotropic materials, springs and two
materials (`tests/test_tet.py`). The NAFEMS benchmarks converge to their
targets (`tests/test_nafems.py`):

| Benchmark | Target | Coarsest | Finest |
|---|---|---|---|
| LE1, elliptic membrane, σyy at D | 92.7 MPa | −24.0% (405 unknowns) | −0.38% (75,465) |
| LE10, thick plate under pressure, σyy at D | −5.38 MPa | −5.03% (4,131) | −1.61% (212,355) |

On the voxel model's own cases (`tests/test_body_fitted.py` runs the 2 mm
rows):

| Case | Size | Deflection | Peak stress, averaged | Unaveraged | Mass |
|---|---|---|---|---|---|
| Four-point bending, aligned | 2 mm | −0.11 to −0.03% | −0.01 to +0.05% | −0.00 to +0.20% | exact |
| | 1 mm | −0.15% | −0.07% | −0.06% | exact |
| Four-point bending, cut | 2 mm | −0.13 to −0.03% | −0.04 to +0.12% | −0.02 to +0.18% | exact |
| | 1 mm | −0.10% | −0.00% | +0.02% | exact |
| Plate with hole, Kt (Heywood) | 2 mm | n/a | −2.4% | +2.6% | |
| | 1 mm | n/a | +1.6% | +3.0% | |

fTetWild's mesh differs from run to run, so these numbers do too: the 2 mm
beam rows are the range over 15 meshes each, the rest single runs. Supports
must not hang on where its nodes fall. A support on a line through a solid
(no surface under it) holds whichever nodes lie nearest, so prefer
supports on faces, as interfaces are. Theory §13.1 has the details.

It is not differentiated: it corrects a design through the density model's
targets, as the voxel check does. A 120 mm beam at 2 mm (70,000 unknowns) takes
about 20 s.

**Every voxel check has an error bar.** It runs a second time with voxels twice as
large, which adds about a tenth to its cost, and reports
`max_failure_index = 0.4651 +- 0.11`. A design is feasible only if its limits
hold with the error added; one that holds without it reads `[UNSURE]`, and a finer
`check_voxel` narrows it. For a generated part's stress it is an estimate fitted to a few
brackets, not a bound ([theory §12.2](docs/theory.md#122-target-update)). A least-mass design
is last trimmed onto its limits by moving its surface, with no further optimizing.

`generate` runs it by default, on the shape that the voxel check's rounds
leave. If the shape fails, the density model's targets are re-aimed at what this
check read, the optimization goes on for `refine_iters` iterations, and the new
shape is checked again, up to `validate_rounds` times (2; 0 only judges).
Stress limits are aimed 10% inside, because the mesh, and the stress peak with
it, differ from run to run (by 5%, one standard deviation, on a generated PLA
bracket). It needs `check_voxel`, and a run that it corrects does not repeat
bit for bit ([theory §12.3](docs/theory.md#123-correction-by-the-body-fitted-check)). The element size is half the analysis
voxel, about five elements through the thinnest member the voxel size
allows, coarsened where that would take more than about 100,000
tetrahedra, or 40,000 without PARDISO, whose factor fits in less memory
(`DEFAULT_TETRAHEDRA`, `SUPERLU_TETRAHEDRA`; meshing and solving cost about 1.4 ms
each). Give `validate=` a size in mm to choose it, or `validate=False` to
skip the check. It is
the final verdict: the report judges the constraints on it, with the voxel
check beside each, and `result.validation` holds it. `result.validate(size)`
does the same for a finished result. `sweep` judges points on it;
`jig-run --validate MM` sets the size and `--no-validate` skips it.

```python
result = jig.generate(part, check_voxel=1.0)          # 2.5 mm voxels: checked at 1.25 mm
print(result.report())       # "Constraints, on the body-fitted check at 1.25 mm (10-node tetrahedra):"
result.validated             # its responses, keyed by label
```

**Every voxel check counts pieces and looks for buckling.** It reads what the part
falls into on samples a third of a voxel apart, since the voxel model itself
carries force across any thinner gap, and names the interfaces that nothing
reaches: `[VIOLATED] one piece`. Each load case's buckling factor comes with an
error bar like the other values, and counts in the verdict.

**It checks buckling.** For every load case the body-fitted check finds the
factor on the load at which the part buckles, linear and elastic, with the
print's directional stiffness
([theory §11.4](docs/theory.md#114-buckling)). Below 1 the part collapses
under its load, and the design fails whatever its limits say. Ask for more
with `min_buckling_factor`, on a `Part` or a `Study`:

```python
part = jig.Part(..., min_buckling_factor=3.0)
result.validation.buckling   # {load case: factor}; inf: no mode below 1000 times the load
```

The factor takes the whole load case together, thermal stress too. It is
within +0.8% of Euler's load for a column two elements thick, and matches
CalculiX's `*BUCKLE` on the same mesh. On the generative bracket (`--quick`)
it is 17.1 in AlSi10Mg at 3 kN and 3.18 for the PLA design at 300 N, and
took 1.7 s of a 61 s check. The optimizer does not see it: if it fails,
thicken the members (`Process.min_thickness`) or tighten the deflection
limit. A part that has to keep a factor above 1 is not called feasible
without this check.

**A shape must carry its loads to its supports.** The body-fitted check
refuses a shape with a loaded piece that touches no support; `generate`
then records that as `result.validation_failure`, and the report shows
`[VIOLATED] load path`. Every voxel shape check tests the same thing (the
elements at least 5% full must join each loaded node to a support) and
fails a round that drops a load, whatever its numbers. In 0.3 the voxel
check could pass a part in two pieces: the generated shape's field was
scaled density rather than a distance, so a 6 mm grey gap read as 0.4 mm
outside and the check counted it as material. Generated shapes are now
reinitialized to a true distance ([theory §11](docs/theory.md), (11.1b)).
A shape in several pieces that are each held by a support of their own, such as
a bolt boss that nothing joins to the rest, fails too: `[VIOLATED] one piece`.
Only the body-fitted check sees that.

### Materials

A study's `material` is any `ElasticMaterial`:

* **`Material`**: isotropic (`E`, `nu`, `density`, `yield_strength`). The
  metal cards in `jig.materials` are of this kind.
* **`OrthotropicMaterial`**: nine elastic constants and six strengths (plus,
  optionally, three compressive strengths) in material axes 1, 2, 3, which
  lie along grid axes. For a planar FFF print,
  1 is the raster direction, 2 is across the rasters and 3 is the build
  direction. `material.oriented(raster="x", build="z")` places them.
  The cards for printed parts are `PLA_FFF`, `NYLON_FFF` (PA6/66, dry) and
  `NYLON_FFF_WET` (soaked: a quarter to a third of the stiffness, about half
  the strength), from makers' data sheets for flat and upright bars at 100%
  infill; the shear strengths and Poisson's ratios are assumed
  (`materials.py` says which). Check a nylon part with both nylon cards: in
  room air it ends up between them. The strengths are short-term: jig has no
  creep, and both plastics creep under a load that stays.
  `jig.materials.PLA_FFF_UNIDIRECTIONAL` is an older, **provisional** card for
  a print with all rasters in one direction,
  meant to follow Song et al. (2017) but not checked against the paper:
  some values are attributed to it by secondary sources, others are assumed
  (see the comment in `materials.py`). Treat its strengths as placeholders
  until you replace them with the paper's values or coupons from your printer.

Stress can be constrained two ways, and both work with either material:

* `MaxVonMises() <= limit` constrains von Mises stress in MPa. For an
  isotropic material the limit is the yield strength over a safety factor.
* `MaxFailureIndex() <= 1 / safety_factor` constrains stress as a
  fraction of the material's strength in each direction: σ/X_k under
  uniaxial tension along axis k, |σ|/Xc_k under compression, τ/X_kl under
  shear. For an isotropic material it equals von Mises over
  `yield_strength`. For an orthotropic one it is the measure to use,
  because a print fails across its layers at a much lower stress than
  along them. It is the Tsai–Wu criterion with the Tsai–Hahn interaction
  term, reported as an inverse strength ratio: 0.5 means the load can
  double before Tsai–Wu predicts failure ([theory §8.1](docs/theory.md)).
  Hill's criterion was rejected: it cannot represent layers weaker than
  half the in-plane strength.

```python
PRINT = jig.OrthotropicMaterial(
    "my print", E=(E1, E2, E3), nu=(nu12, nu13, nu23), G=(G12, G13, G23),
    density=1240.0, strength=(X1, X2, X3), shear_strength=(X12, X13, X23),
    compressive_strength=(Xc1, Xc2, Xc3))   # optional
part = jig.Part(..., material=PRINT.oriented(raster="x", build="z"),
                constraints=[jig.MaxFailureIndex(ignore_near_bcs=voxel) <= 1 / 1.5])
```

`strength` is the tensile strength. `compressive_strength`, as magnitudes,
lets the index tell tension from compression; printed polymers are usually
stronger in compression. Leave it out and tension and compression share
`strength`, which reads compression conservatively. A thin compressed member
can buckle below `compressive_strength`; the body-fitted check looks for that.

The four-point bending beam above, in an
orthotropic material with every constant distinct, is as accurate as the
isotropic one. With the rasters along the beam and the surfaces cutting
voxels, the errors are −1.1% (deflection), −0.9% (surface stress) and −1.3%
(failure index) at 1.25 mm, and −4.5%, −4.0% and −4.0% at 2.5 mm. Given
compressive strengths above the tensile ones, the index reads σ/Xc_x on
the compressed side of the beam and σ/X_x on the stretched side, within
2.8% at 1.25 mm. Both orientations tested are in
[theory §13.1](docs/theory.md).

The generative example runs in printed PLA with `--material pla` (300 N,
failure index ≤ 1/1.5, 1 mm). Its shape checks feasible at 1 mm, at
25.0 g (index 0.610); the body-fitted check reads 0.538 (unaveraged
0.628), though an earlier meshing's unaveraged peak, 0.722, was over the
limit. With heat-set inserts (`--mount inserts`) the voxel check passes
at 0.663 and the body-fitted check fails it (0.75 to 0.89 over seven
meshings). See
[its README](examples/bracket_generative/README.md#printed-in-pla).

### Print direction and overhang

Say how the part is printed, and `generate` keeps generated material from
overhanging ([theory §9.6](docs/theory.md#96-print-direction-and-overhang)):

```python
part = jig.Part(...,
    material=jig.materials.PLA_FFF.oriented(raster="z", build="x"),
    process=jig.Process(min_feature=6.25, build="+x", max_overhang=45.0))
result = jig.generate(part)
result.print_check.area                    # mm^2 that still overhang; patches, places
print(jig.print_orientations(result).report())          # the six ways up, ranked
jig.overhangs(any_shape, "+z", domain=part.domain)      # any shape, mesh or Study
```

* `build` is one of the six axis directions, from the plate up. The
  material's layers must lie across it; a `Part` where the two disagree is
  refused.
* `max_overhang` is measured **from the vertical**: 0° is an upright wall, 90°
  a flat ceiling. The density stage holds 45°, the angle of its cubic
  voxels, whatever larger limit you give, and refuses a smaller one. Without
  `max_overhang` nothing is constrained.
* **The plate** is at the bottom of the design space. Everything generated
  stands on it. Raise the domain's floor if the part should stand higher.
* **Bosses, pads and bores stay as you wrote them.** Generated material grows
  under a boss that would hang; where the space below must stay empty, none
  can, and the report names the interface and the place.
* `print_check` measures the finished surface, with 5° of tolerance, and is
  in the report whenever `build` is set. It is **not part of `feasible`**: the roof of a
  horizontal bore counts, and prints. Each patch has its `reach`, how far
  it extends from its edge (half the span of a bridge), so you can judge.
* `print_orientations` turns the material with the layers, analyses the
  design once per axis, and ranks the six directions by overhanging area and
  by failure index. It does not change the design.

The generative bracket in PLA (`PLA_FFF_UNIDIRECTIONAL`, 300 N) on the
`--quick` 5 mm grid, checked at 2.5 mm, without the body-fitted check:

| Printed along | `max_overhang` | Mass | Failure index (≤ 0.667) | Overhang | Feasible |
|---|---|---|---|---|---|
| `+y`, on its side | none | 32.8 g | 0.624 | 2081 mm² | yes |
| `+y`, on its side | 45° | 67.0 g | 0.450 | 807 mm² | yes |
| `+y`, `symmetry=None` | none | 39.8 g | 0.639 | 2856 mm² | yes |
| `+y`, `symmetry=None` | 45° | 70.2 g | 0.565 | 963 mm² | yes |
| `+x`, bolt faces on the plate | none | 39.5 g | 0.717 | 586 mm² | **no** |
| `+x`, bolt faces on the plate | 45° | 36.2 g | 0.658 | 47 mm² | yes |

Turning the part did more than the limit did: on its side the arm hangs in
the middle of its 40 mm width, and holding it up doubles the mass. Runs on
so coarse a grid stop far from the least mass, so read differences of a few
grams as noise.

### Symmetry

`Domain(symmetry="y")` analyses half the part and mirrors it. A Study or
Part always describes the **whole** part, and the symmetry plane is only a
way to solve it faster. Analysis refuses a model whose loads or supports are
not mirror-symmetric as a whole: a load on one side only, or a force with a
component across the plane. Before v0.2 such a load was silently turned
into a symmetric pair. To model a symmetric pair of bolts, declare both, as
the examples do. Mean displacements average over the full region (the
mirror image counts). Materials are always mirror-symmetric about the
plane: an orthotropic material's axes lie along grid axes.

Each load case must be symmetric by itself. A side load across the plane,
or a twist about an axis in it, needs `symmetry=None`, which doubles the
grid.

### Load cases

A part optimized for one load can be weak against any other: the generative
bracket's layout sees only its tip load pushing down, and nothing asks it to
resist a push sideways. Give each load a `case`, and every case is solved on
the same supports from one factorization (a back-substitution per case):

```python
# "side" and "twist" are not mirror-symmetric: the Domain needs symmetry=None.
pad = jig.LoadPad("load_pad", at=(114, 20, 80), normal="+z", size=(12, 14),
                  force={"service": (0, 0, -3000), "side": (0, 500, 0)},
                  moment={"twist": (0, 0, 20_000)}, about=(114, 20, 95))
constraints = [
    jig.MaxVonMises(ignore_near_bcs=10 / 3) <= 180.0,                 # worst case
    jig.Displacement(pad.region, (0, 0, -1), case="service") <= 0.6,
    jig.Displacement(pad.region, (0, 1, 0), case="side") <= 1.0,
]
```

* **Stress responses** with no `case` aggregate the samples of every case
  in one P-norm: they bound the worst case. With `case="side"` they read
  that case only and are labelled `max_von_mises[side]`.
* **`Compliance`** is the sum over the cases (the standard multiple-load
  objective), or one case's with `case=`.
* **`Displacement`** reads one case. It must name it when there are several:
  one constraint per case keeps each limit exact.
* **`RemoteLoad(region, point, force, moment)`** puts a force and moment at
  a point off the part, such as the end of a pin, and the region's nodes
  carry them as an RBE3 element would: the nodal forces add up to the same
  force and the same moment about the point ([theory §3.4](docs/theory.md#34-boundary-conditions)).
  `LoadPad(about=..., moment=...)` builds one.
* **`Displacement(region, direction, point=...)`** reads the movement of a
  point tied to the region the same way, such as a motor's centre of mass:
  the region's mean motion plus its rotation times the lever arm
  ([theory (7.3a)](docs/theory.md#73-mean-displacement-of-a-region)).
* Loads without a `case` form a single case, and results are bit-identical
  to studies written before load cases existed. Mixing named and unnamed
  loads is refused.
* Every case shares the supports. A part held differently in different
  cases needs separate studies.

The run events' `von_mises` field is then the element-wise largest over the
cases ([docs/icd.md](docs/icd.md) §5.3). The maths is in
[theory §3.7](docs/theory.md#37-load-cases).

### Mounts

**A generated part uses every mount you place.** Each fixed `BoltHole` and
`HeatSetInsert` has to carry at least a quarter (`Part(mount_share=0.25)`) of what it
would in a group of equally stiff ones, under the real loads, so the arm to it is
sized by your stress limits like the rest ([theory §9.1](docs/theory.md#91-interfaces-and-passive-elements)).
The report shows it as `share[name]`. It can cost nothing: an arm on four bolts came
out at 49.9 g, against 62.9 g when two of them were left standing by themselves. It can
also cost: a slender column went from 46.2 to 53.0 g, though both its bolts were loaded anyway.

To let `generate` choose among places, mark them optional. It leaves out those that
nothing would reach, hole and all, and lists them in `result.dropped`:

```python
spots = [jig.BoltHole(f"b{i}", at=(0, y, z), axis="-x", required=False) for i, (y, z) in enumerate(places)]
```

Bolts modelled with `contact=True` are not asked for a share (their tension is mostly
preload), but a boss that nothing reaches still fails the checks.

### Bolted joints

A bracket can be strong enough and still come off the wall: the plastic
crushes under the bolt's head, creeps until the bolt is loose, and slips.
`Joint.checks` returns the limits that prevent it, for your `constraints`
(or put each one's `.response` in `monitor` to read it only):

```python
PLA = jig.materials.PLA_FFF
k = jig.Fastener("M6").axial_stiffness(grip=8)
bolts = [jig.BoltHole(f"bolt_{i}", at=(0, y, z), axis="-x", size="M6", stiffness=k, preload=1200)
         for i, (y, z) in enumerate([(8, 12), (32, 12), (8, 68), (32, 68)])]
constraints = [..., *jig.Joint(bolts).checks(PLA)]
```

| Response | Limit | Fails when |
|---|---|---|
| `bearing[bolt]`, MPa | compressive strength along the bolt / `safety` | the head or washer crushes the part |
| `bolt_stress[bolt]`, MPa | proof stress of `grade` / `safety` | the bolt stretches |
| `clamp_left[bolt]`, N | a third of the preload left, for `safety` 1.5 | the face lifts off the wall |
| `preload_needed[joint]`, N per bolt | preload left / `safety` | the joint slips |

* **`preload_left=0.5`**: plastic creeps, so the bolt loosens. Half is what
  screws in unfilled PA6 kept after 100 h at 20 °C; at 80 °C it was a quarter
  (Tome 2000). For PLA it is an assumption. Measure yours, or retighten.
* **`friction=0.2`** is an assumption, below what was measured for PLA and
  PA6 on dry steel. **`safety=1.5`** and **`grade="8.8"`** are the other defaults.
* Slip is judged for the bolts together. `bolt.checks(PLA)` judges one bolt
  alone, which is stricter. `slips=True` lets the joint slip onto the bolts'
  shanks and checks those and the holes instead.
* A preload that crushes the part is refused at once, before any analysis:
  5 kN on an M6 socket head is 113 MPa, and PLA takes 82.9. Under safety
  1.5 an M6 head on `PLA_FFF` allows 2449 N, and with a washer
  (`Fastener("M6", washer=True)`) 4359 N. On `NYLON_FFF_WET` with the bolt
  along the build direction it is 404 N, and 720 N with a washer.
* With several load cases, name them: `checks(PLA, case=["down", "side"])`.

The formulas, their sources and where each errs are in
[theory §9.1](docs/theory.md#91-interfaces-and-passive-elements). Metal
sleeves (compression limiters), which take the preload past the plastic,
are not modelled yet.

### Contact

A `Contact` is something that the part can press on, slide along and
come away from. It is any jig shape, rigid by default, and is not tied to bolts:

```python
wall = jig.Contact("wall", G.box_between((-60, -60, -60), (0, 100, 140)), friction=0.2)
rail = jig.Contact("rail", G.Cylinder((20, 6, 44), 6.0, 40.0, "y"), friction=0.3)   # a hook hangs on it
part = jig.Part(..., contacts=[wall], monitor=[jig.ContactForce("wall")])            # or Study(contacts=...)
```

An obstacle that reaches into a `Part`'s domain is kept empty. `ContactForce`
(N) and `ContactPressure` (MPa, the peak) are responses, for limits or to
read. `optimize`, `generate` and `validate` all solve with contact, with
exact gradients. `stiffness=` (MPa/mm) makes the obstacle give.

**A bolt that really pulls the part on its wall.** With `contact=True` a
`BoltHole` no longer glues its face to the wall. The bolt is tightened first,
then the load comes on, and the part lifts, pries and slides as it will:

```python
bolts = [jig.BoltHole(..., stiffness=k, preload=1500, contact=True) for ...]
part = jig.Part(..., [*bolts, pad], contacts=[wall],
                constraints=[..., *jig.Joint(bolts).checks(PLA)])   # crushing and the bolt's stress
```

`bolt.tension()` is then the bolt's real tension, prying included. Opening and
slip need no check of their own: a part that slides off or tips over has no
solution, and jig says that nothing holds it. So put the safety on the
friction, for example 0.2 / 1.5, and the preload that creep leaves in a load
case of its own (`preload={"new": 1500, "crept": 750}`). Stress
responses leave out the sleeve that the bolt squeezes.

**Two parts that both give.** Give `Contact` a `Body` and it bends too, with its
own material, supports, loads and mesh:

```python
panel = jig.Body("panel", panel_shape, PLA, supports=[jig.Fixed(rim)], lo=(-6, -20, -20), hi=(0, 60, 100))
bolts = [jig.BoltHole(..., preload=1500, contact=True, through=panel, nut=6) for ...]   # a nut behind the panel
part = jig.Part(..., [*bolts, pad], contacts=[jig.Contact("joint", panel, friction=0.2 / 1.5)],
                constraints=[..., panel.response(jig.MaxFailureIndex(ignore_near_bcs=8)) <= 0.67])
```

`through=` makes the bolt squeeze the two together instead of pulling on fixed
ground. Without bolts it is a clip, a clamp or a hook on a bar. A body needs no
support if contact holds it, and `Contact(..., of=body)` rests it on something
else. `body.response(...)` reads any elastic response off it, for limits too.
Its shape is given: to design the other side, swap the two.

What to know:

* A part that touches itself is not modelled, and only one of two bodies is designed.
* The head and the nut of a bolt between two bodies press evenly on their seats:
  they do not hold them flat, as a stiff washer would.
* The voxel grid takes the part to fit the obstacle. Clearance and
  interference (a press fit) show only in the body-fitted check.
* Small sliding, one step per load case: loads that come and go are not followed.
* It is slower: the bracket below took 21 min on two cores that also ran other
  work, against 2 min with its faces glued.

**What it changed.** The generative bracket in `PLA_FFF`, 300 N at its tip, on
four M6 bolts with washers at 1500 N, friction 0.2 / 1.5, a 5 mm grid checked at
2.5 mm, limits 1 mm of sag and a failure index of 0.667. Every number is the
body-fitted check's, at 2.5 mm, with contact:

| Designed with | Mass | Bolts at 1500 N | Bolts at 750 N |
|---|---|---|---|
| bolt faces glued | 36.2 g | sag 0.993 mm, index 0.56: no margin left (its own check, glued: 0.964) | not run |
| contact | 42.4 g | sag 0.830 mm, index 0.53 | slides: sag 6.7 mm, index 2.1, **fails** |
| contact, both preloads as load cases | 44.1 g | sag 0.626 mm, index 0.54 | sag 0.657 mm |

At 300 N per bolt nothing holds the part, and jig says so: friction carries
160 N.

The same bracket bolted through a second print, a 120 × 80 × 6 mm `PLA_FFF`
panel that is held at its rim (body-fitted check at 2.9 to 3 mm):

| Designed for | Mass | On the panel |
|---|---|---|
| a rigid wall | 42.3 g | sag 1.378 mm, **fails**; panel's index 0.32 |
| the panel | 54.9 g | sag 0.960 mm, index 0.41; panel's index 0.22 |

The second took 13 min on two cores. None of these has met a physical test.

The maths is in [theory §3.10](docs/theory.md#310-contact-friction-and-preload)
and [§3.11](docs/theory.md#311-contact-between-elastic-bodies).

### Heat and thermal stress

Thermal conditions on a study switch on steady heat conduction. If the
study also has supports or loads, the part expands with its temperature
([theory §3.8](docs/theory.md#38-steady-heat-conduction),
[§7.6](docs/theory.md#76-thermal-strain)):

```python
study = jig.Study(
    ..., material=jig.materials.AL6061_T6,                   # has thermal=jig.Thermal(167, 23.6e-6)
    conditions=[
        jig.HeatSource(chip, power=15.0),                    # W into a region; case= for one load case
        jig.Convection(fins, coefficient=80.0, area=5200.0, ambient=25.0),   # W/(m² K), mm², °C
        jig.FixedTemperature(wall, 40.0),                    # °C
    ],
    physics=[jig.Elasticity(stress_free_temperature=20.0)],  # only to change a default
    constraints=[jig.MaxTemperature() <= 80.0, jig.MaxVonMises() <= 180.0],
)
```

* `MeanTemperature(region)` and `MaxTemperature()` are the responses. They
  work in `optimize`, `generate` and `verify`, with load cases and
  symmetry, and in the body-fitted check, like any other.
* A `Part` takes `conditions` too. A shape check fails a design that cuts a
  heat source off from every `Convection` and `FixedTemperature`.
* A `Convection` with an `area` is spread over its region's nodes and stays
  there. Without one it acts on the part's own surface inside the region, and
  follows it as the design changes (shapes only, see "Films and pressure on the surface").
* `jig.Thermal(..., strength=((20, 1.0), (200, 0.87), (400, 0.67)))` says how
  much strength is left at each temperature (°C), and `MaxFailureIndex` uses
  it ([theory §8.8](docs/theory.md#88-strength-that-falls-with-temperature)).
  Without it, a run says that the part was judged on its cold strength.
* Units are W, W/(m K), W/(m² K), °C and 1/K, beside jig's mm, N and MPa.
* A material needs `thermal=jig.Thermal(conductivity, expansion)`. The
  aluminium 6061, Ti-6Al-4V, 316L and brass cards have handbook values,
  which are not traced to one source; AlSi10Mg and PLA have none, and a
  thermal study with them is refused until you give them some.

Errors against closed forms, on the voxel grid unless noted
(`tests/test_heat.py`, `tests/test_tet.py`):

| Case | Error |
|---|---|
| Temperature drop along a bar, 8 voxels across, aligned and cut | within 1.5% |
| Even heating: growth when free, stress when held | within 0.1%, within 1% |
| Linear temperature through a held bar's depth, peak stress | −8.3% at 4 voxels deep, −5.4% at 8 |
| Body-fitted check: conduction and thermal stress against CalculiX | 5e-6 °C of 22 °C; 7e-7 of the peak |

### Films and pressure on the surface

A film or a pressure acts on the surface the design has, and follows it as
the design changes
([theory §3.9](docs/theory.md#39-films-and-pressure-on-the-parts-own-surface)):

```python
conditions=[
    jig.Pressure(manifold, 1.5),                     # MPa, or a jig.Profile along an axis
    jig.AeroPressure(fin, cp=-0.6, speed=80.0),      # your pressure coefficient, m/s
    jig.Convection(fins, coefficient=80.0, ambient=25.0),    # W/(m² K), °C
]
```

The region selects where, the shape decides how much. The body-fitted check
(`jig.validate`) applies them to its own mesh's faces: use it to settle the
peak stress of a wall under pressure or heat.

| Case | Error |
|---|---|
| Thick tube under pressure: work of the pressure, against Lamé | −2.2% at 1 mm, −1.0% at 0.5 mm |
| The same tube between a hot and a cold film: bore temperature | within 1 °C of 392 °C |

## Examples

Each example in [`examples/`](examples/) has its own folder and README with
the full results. The two brackets use the same load case: AlSi10Mg, 3 kN at the arm
tip, four M6 bolts on the wall, peak von Mises ≤ 133 MPa (yield / 1.5) and tip
deflection ≤ 0.6 mm, least mass. These runs predate the change in how peak
stress is read near a surface (theory §8.7); a rerun will come out somewhat
different, the parametric one lighter.

| | [Generative](examples/bracket_generative/), checked at 1 mm | [Parametric](examples/bracket/), checked at 1 mm |
|---|---|---|
| Mass | **70 g** | 119 g |
| Peak surface von Mises | 122 MPa (≤ 133) | 134 MPa (0.8% over, within `optimize`'s 2% tolerance) |
| Tip deflection | 0.308 mm (≤ 0.6) | 0.373 mm (≤ 0.6) |

The generated shape's peak is not converged: it sits on a sharp edge at its
bolt bosses and climbs as the grid refines, 104 MPa at 2 mm to 127 MPa at
0.8 mm. The body-fitted check that `generate` runs after it agrees on mass
and deflection (69.8 g, 0.307 mm) and reads the peak at 108 MPa (138
unaveraged). Each example's README has the grid study.

The parametric design's peak, on the underside of its strut, reads
131-135 MPa on check grids from 2 mm to 0.7 mm, up to 1.6% over the limit.
The body-fitted check reads it at 117 MPa, within the limit, and agrees on
mass and deflection (its README has the tables). Both backends return the
same parametric design. The generative example's
README also explains how `generate` constrains stress: regional p-norm
aggregates, `ignore_near_bcs`, and check-and-correct rounds.

The [motor mount](examples/motor_mount/) is generated for four load cases at
once: 5 g down, 3 g fore-aft, 3 g sideways and a 150 N·m torque reaction, all
at the centre of mass of a 10 kg geared motor 110 mm past its flange, with
the motor's movement there limited to 0.1 mm. Checked at 2 mm, it meets
every case at 185 g. The same mount designed for gravity alone is 150 g and
fails two cases: the motor sways 0.255 mm sideways (2.5× the limit) and the
torque case reads 267 MPa (2.0×). The four-case mount's own torque peak,
beside its rear bolt bosses, is not converged either: 106 MPa at 2 mm,
122 MPa at 1.5 mm, under the limit. The density model does not see that
peak, so the correction rounds could not trade it for mass, and the run
returned its first, heaviest round. Its README has the grid study.

[custom_physics](examples/custom_physics/) adds a physics jig does not have,
electrical conduction, and sizes a busbar with it.

## Accuracy and limits (v0.3)

* **Validated:** shape analysis against closed-form bending and a stress
  concentration (see "Analysis model"); the plain element against
  Timoshenko beam theory (`tests/test_fem.py`). The table there is the
  accuracy to expect: a few percent at eight voxels through a member, 6-7%
  (stiff, stress low) at four. Use `verify()` at finer resolution, and an
  independent body-fitted solver (CalculiX, FEniCSx) before you build
  anything.
* **Faces on the domain boundary** lose the outer half of their fill ramp,
  because there are no sub-cells outside the domain. Such a face reads
  about 1-2% light in volume and slightly soft. Leave a voxel of clearance
  where that matters. A face meant to sit on the boundary (a wall) is barely
  affected.
* **Material past the domain is not analysed**, though an exported mesh can
  keep part of it. The run says so, with the face, the place and how far
  (`Evaluation.warnings`, the log and the report). `Domain(cuts=("z lo",))`
  names the faces that are meant to cut the part, such as a half model's
  plane. Each face is sampled once a voxel, so a thinner piece can be
  missed, and so is a separate piece wholly outside.
* **`blend` is a fillet radius in mm**, the one a rolling ball leaves, at any
  angle between the parts. The analysis reads it at its volume: on an L of
  two boxes at 1 mm, within 0.1% for blends of 4 and 8 mm. Generated shapes
  still join their fixed features with the older polynomial blend, and so do
  files saved before the change. That blend is not a distance, so the fill
  reads it light where it fills a corner, and it moves flush faces out by a
  quarter of its width (theory §13.2 item 13).
* **Regions select grid nodes, not material.** A support or load region
  that reaches past the part (the grid can overshoot the part's edge by up
  to a voxel) also grabs void nodes, and load put on those does not reach
  the part. Keep load regions on the part's surface.
* **Regions do not move with the design.** Their nodes are picked once, when
  the analysis is prepared; so are `within` shapes, inclusions and the
  conditions of every physics (heat sources, films, pressures). A `Param`
  with bounds in one raises `ModelError`, since the part would move and the
  load stay behind. Place them with plain numbers or unbounded `Param`s,
  where they suit every value the bounds allow. `evaluate` and `verify`
  refuse another value for such a `Param`; build the study with it instead.
* **Reactions are a rigid clamp's.** `ReactionForce` and `ReactionMoment`
  read what a `Fixed` region holds. A clamp holds in tension as well as in
  compression, and concentrates load at its edge, so a face reaction is the
  total a real face would carry only while it stays in contact.
  The sum over a region is sound; how it is spread across the region's
  nodes is not. Springs are linear too: they pull as well as they push.
  A bolted joint without `contact=True` (`BoltHole(stiffness=, preload=)`) is modelled correctly
  only while its `clamp()` stays positive, which is why it is limited, and
  a positive total does not rule out an edge of the face lifting (prying).
  The preload's own squeeze of the boss is not analysed
  ([theory §9.1](docs/theory.md#91-interfaces-and-passive-elements)).
* **The joint checks rest on two numbers you should replace**: friction 0.2
  and half of the preload left after creep (see "Bolted joints"). They are
  hand formulas on the reactions: no prying, no contact, mean pressure
  under the head. Near opening the bolt's tension reads low. `contact=True`
  replaces the opening and slip formulas by the thing itself (see "Contact").
* **Gradients at exact ties.** Where round-number dimensions line the
  geometry up with the grid, some sub-cell centres sit exactly on a medial
  surface of the SDF (equidistant from two faces), where the SDF itself has
  a kink. The gradient there is a valid one-sided derivative, and it can
  differ from a central difference by about 1%.
* **Sparse solver.** K is symmetric positive definite and its pattern is
  fixed per grid, so the pattern, the ordering and PARDISO's symbolic
  analysis are computed once, and each new design costs a numeric
  factorization. With the `pardiso` extra (Intel MKL, x86-64 Windows and
  Linux) that is a multithreaded Cholesky; otherwise SciPy's SuperLU, without
  pivoting, on a nested-dissection ordering of the grid. Both agree with the
  previous solver to round-off: within 3e-12 (responses) and 5e-11
  (gradients), relative, on the 2.5 mm bracket. Both are also bitwise
  repeatable, on any number of threads (PARDISO runs in MKL's reproducible
  mode). That matters more than it sounds: over hundreds of iterations an
  optimizer turns last-bit differences into a different design, and with
  PARDISO's default settings the generative example returned shapes 5%
  apart in peak stress depending on how busy the machine was.
  NumPy's own BLAS (OpenBLAS) is **not** repeatable across thread counts,
  and by default it starts one thread per core. With 2 threads instead of
  16, the shape analysis of the 2.5 mm and 1.5 mm brackets changed in the
  last bits, and a 5 mm generative run drifted from iteration 267 on to end
  9e-6 apart, so results depended on the machine's core count. `optimize`,
  `generate`, `verify` and `Study.evaluate` therefore run OpenBLAS on one
  thread (`jig/threads.py`, through `threadpoolctl`) and restore the
  caller's setting when they return; MKL, and so PARDISO, keeps its
  threads. One OpenBLAS thread cost no measurable time on the bracket at
  2.5 and 1.5 mm. Calling `Analysis.run` directly is not pinned.
  Factorization time on a 16-thread CPU:

  | Grid (bracket) | Unknowns | PARDISO | SuperLU, nested dissection | SuperLU, minimum degree (before) |
  |---|---|---|---|---|
  | 2.5 mm | 42k | 0.15 s (+0.13 s once) | 2.5 s | 7.9 s |
  | 2.0 mm | 80k | 0.5 s (+0.23 s once) | 8.9 s | 31 s |

  `JIG_SPARSE_SOLVER=superlu` (or `pardiso`) forces a solver.
* **Grids too fine for memory.** The factor, not K, is what fills memory:
  it grows faster than the grid (3.67 billion entries for the bracket at
  0.7 mm, 30.7 GiB at PARDISO's peak in double precision). PARDISO's
  analysis phase estimates that peak before factoring, and jig takes the
  first mode that fits a budget, 60% of physical memory by default:
  `double`; then `single`, a single-precision factor (half the memory) used
  to precondition conjugate gradients in double precision, which converge
  in 2-4 iterations to the same accuracy as `double`; then `ooc`, the
  single-precision factor kept on disk. On a 32 GB machine this takes the
  bracket's check from 0.8 mm (1.2 million unknowns, the finest that fitted)
  to 0.7 mm (1.8 million, `single`, 16.6 GiB estimated peak, 6-7 minutes,
  19.1 GiB peak working set). On the 1 mm check, forced into each mode, all
  three read the same mass, stress and deflection:

  | Mode (bracket check at 1 mm, 607k unknowns) | Analysis + factor | Whole check | Peak working set |
  |---|---|---|---|
  | `double` | 65 s | 98 s | 9.6 GiB |
  | `single` | 33 s | 67 s | 6.6 GiB |
  | `ooc` | 88 s | 145 s | 6.6 GiB |

  `single` is also faster, because the factorization moves half the data,
  so **shape checks start at `single`** (`verify`, and the checks inside
  `optimize` and `generate`; models of 100k unknowns or more). Optimization
  analyses start at `double`: they send tens to hundreds of adjoint
  right-hand sides per solve, each one solve in `double` and 2-4 in
  `single`. Checks solve one right-hand side per load case. Both modes take
  the right-hand sides one at a time: MKL's reproducible mode does not cover
  several at once, which differ in the last bits with the thread count.
  Batched, `double` was reproducible on some CPUs only, but faster: on 4
  cores, 12 `generate` iterations of the 2.5 mm generative bracket take
  8 to 11 s instead of 6 to 9 s, and of the motor mount at 5 mm (four load
  cases) 9 to 12 s instead of 4 to 7 s. PARDISO times elsewhere in this file
  are from before that change.
  Three runs of each check, on each mode:

  | Shape check | Unknowns | `double` | `single` (default) |
  |---|---|---|---|
  | Bracket (parametric optimum), 1 mm | 607k | 90, 82, 85 s | 55, 86, 47 s |
  | Generative bracket, 1 mm | 607k | 81, 82, 84 s | 62, 60, 54 s |
  | Motor mount, four cases, 2 mm | 334k | 79, 81, 79 s | 68, 67, 67 s |
  | Motor mount, four cases, 5 mm | 23k | 4.7, 3.3, 3.4 s | 4.9, 6.1, 6.4 s (so `double` below 100k) |

  Every check read the same responses to 10 significant figures in both
  modes. If a single-precision factor ever fails (a zero pivot, or
  conjugate gradients that do not converge), `auto` refactors in double
  and carries on. `ooc` holds in memory as much of the factor as the budget
  allows (here all of it, so its working set matches `single`); it pays
  off only for grids whose single-precision factor exceeds the budget.
  `JIG_PARDISO_MODE=double|single|ooc` forces a mode, `JIG_PARDISO_MEMORY`
  sets the budget in GB, and `JIG_PARDISO_OOC_DIR` the directory for
  out-of-core files (default: the system temporary directory; the files
  are deleted with the factor and need about as much disk as `single`
  needs memory). `ooc` is not bitwise repeatable across thread counts (MKL's
  out-of-core factorization ignores its reproducible mode; solutions agree
  to about 1e-12), so it is meant for checks, not long optimizations.
  ([theory §3.6](docs/theory.md))
* **Printed materials are homogenized.** `OrthotropicMaterial` treats a
  print as a solid with one set of constants. It does not model perimeters,
  sparse infill, local bond quality, creep or softening near the glass
  transition. Its axes must lie along grid axes: build orientation is not a
  design variable; `print_orientations` ranks the six
  ([theory §13.3](docs/theory.md), P7).
* **The overhang limit is the density stage's, at 45°.** Cutting a surface
  from voxels makes it wavy, so some area past the limit remains, in patches
  smaller than a voxel or so (up to 3.6 mm from their edges on the 5 mm
  bracket). The shape stage does not know the limit: on that bracket it took
  the overhang from 807 back up to 1212 mm². A mirror plane across
  the build direction (`symmetry="y"` with `build="+y"`) makes every layer
  need support from both sides. Read `print_check`
  ([theory §13.2](docs/theory.md), item 22).
* **Heat is steady, linear conduction.** There is no radiation, no
  transient, and conductivity, expansion and stiffness do not change with
  temperature. Strength does, if the material has a table.
* **jig computes no flow.** You give the film coefficient and the pressure
  coefficient. Conditions on the surface need a shape, so `generate` cannot
  design a pressurised wall.
* **The peak stress depends on where the grid falls.** At a concave fillet
  with four or more voxels to its radius it is mostly within 5% of the
  body-fitted check, and was within 10% at every place tried. A fillet with
  fewer is not resolved: a 2 mm one read 13% low to 17% high at 1 and 0.75 mm. Under a
  pressure the peak carries noise of up to half the pressure. Judge such
  peaks on the body-fitted check
  ([theory §13.2](docs/theory.md#132-known-limitations), item 23).
* **Members thinner than 2.5 voxels keep a rougher reading**: tilted to the
  grid, up to 29% high in tension; in bending, 15% low or worse at two voxels.
* **There is no creep, fatigue, vibration or plasticity.** Reports say so under
  every verdict (`[NOT CHECKED]`).
* **Buckling is checked only on the body-fitted mesh**, and no optimizer is
  steered by it. Results without that check (`optimize`,
  `validate=False`) say `[NOT CHECKED] buckling`: a slender member in
  compression can buckle well below its stress limit. The factor is a
  perfect elastic part's, so it reads high for a real one, which is bent and
  creeps; ask for more than 1
  ([theory §11.4](docs/theory.md#114-buckling)).
* **Thermal stress converges slowly where the temperature varies**, at
  first order on the voxel grid (table in "Heat and thermal stress"). The
  body-fitted check does not have this error.
* Units are a convention (mm, N, MPa, kg/m^3) and are not enforced yet.

## Roadmap

jig is for **printed, bolted brackets**: state what the part must do, get a
shape, and a verdict on it that can be trusted. In order:

1. **A trustworthy verdict.** The body-fitted check corrects the design, but
   its peak stress scatters by 5% with the mesh, most of all in the notches
   where generated material meets a boss: read stress in a way no single
   notch decides. No round answers for buckling yet.
2. **Joints.** The part can press, pry and slide on a wall, pin or rail, rigid
   or elastic, and be bolted through a second part ("Contact"). Next: large
   sliding (snap fits), designing both sides at once, metal sleeves,
   threaded holes and captive nuts, supports that
   differ between load cases, and distributed coupling instead of clamped
   faces.
3. **Printing.** Overhang limits in the shape stage (the density stage has
   them) and at other angles than 45°; the build direction as a design variable.
4. **Tests on printed parts.** No number in jig has met a physical test yet.
5. **Speed and finer grids.** A multigrid preconditioner for conjugate
   gradients, to reach grids a direct factor cannot fit, on ordinary
   computers. The density model reads stress faithfully only in members about
   3 voxels thick or more.
6. **Smooth surfaces at fixed features.** Generated material meets bolt bosses
   and load pads in a rough surface, and the checked peak there moves as the
   check grid is refined. Fillets of fixed radius lowered no peak
   ([design note](docs/design/fillets.md)); the shape stage's subject (theory
   §13.3, P8).
7. **Generate, then refine:** fit capsules and plates to a generated layout
   and hand it to the parametric optimizer for exact sizing.
8. **Units** via `pint` and a schema for the JSON format, so other tools
   (or LLMs) can author parts and studies.

Rocket nozzles, coolant channels, the JAX and PicoGK backends were removed to
focus on this; commit `9f40958` has them.

License: Apache-2.0.
