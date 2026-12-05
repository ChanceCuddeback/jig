# jig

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
    domain=jig.Domain(lo=(0, 0, 0), hi=(120, 40, 80), voxel=10/3, symmetry="y"),
    material=jig.materials.ALSI10MG_AM,
    interfaces=[*bolts, pad, jig.KeepOut("cable_run", cable)],
    objective=jig.Minimize(jig.Mass()),
    constraints=[jig.MaxVonMises(ignore_near_bcs=10/3) <= 133, tip_deflection <= 0.6],
    process=jig.Process(min_feature=25/3),
)
result = jig.generate(part, check_voxel=2.5)      # or backend="jax"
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
bracket = G.union(plate, arm, G.Capsule(a=foot, b=head, radius=r_strut), blend=4.0)

study = jig.Study(
    geometry=bracket, material=jig.materials.ALSI10MG_AM,
    domain=jig.Domain(lo=(0, 0, 0), hi=(120, 40, 80), voxel=10/3, symmetry="y"),
    supports=[jig.Fixed(bolts_low), jig.Fixed(bolts_high)],
    loads=[jig.Force(tip, (0, 0, -3000))],
    objective=jig.Minimize(jig.Mass()),
    constraints=[jig.MaxVonMises() <= 133, tip_deflection <= 0.6],
)
result = jig.optimize(study, backend="jax")       # or "numpy"
jig.realize(study.geometry, result.values, study.domain).save_stl("bracket.stl")
```

Either way there are no modelling steps. Parts, studies and shapes
(generated ones included) are plain data: `node.save("x.json")` and
`jig.load("x.json")` round-trip them, and `content_hash()` identifies a
design for caching and provenance.

```python
result.shape.save("bracket_shape.json")          # a generated design, ~0.3 MB
shape = jig.load("bracket_shape.json")            # later: no re-optimization
jig.verify(part.to_study(shape), {}, voxel=2.0)   # re-analyse it on a finer grid
```

## Install and run

The project uses [uv](https://docs.astral.sh/uv/). Python is pinned to 3.13 in
`.python-version`; uv downloads it if needed.

```bash
uv sync                                      # core + dev tools (numpy, scipy, scikit-image, pytest, matplotlib)
uv sync --extra jax                          # + the JAX analysis backend
uv sync --extra jax --extra picogk           # + the PicoGK realization backend (untested, see below)
uv sync --extra jax --extra view             # + the 3D run viewer, jig-view (PyVista)

uv run examples/bracket.py --quick                   # 4 mm grid, under a minute
uv run examples/bracket.py --quick --backend jax     # same study, JAX backend
uv run examples/bracket.py                           # 2.5 mm grid, then a check at 1.5 mm, about 6 min
uv run examples/bracket_generative.py --quick        # generative, 5 mm grid, about 2 min
uv run examples/bracket_generative.py                # generative, 3.3 mm grid, checked at 2 mm, about 11 min
uv run pytest                                        # 76 tests, about 4 min
```

## Backends

The Study is pure data; backends compute it. Interfaces live in
`backends/base.py`, and every backend is picked by name or instance:

```python
jig.available_backends()
# {'analysis': {'numpy': True, 'jax': True}, 'realization': {'mesh': True, 'picogk': False}}

study.evaluate(values, backend="numpy")                  # responses + gradients
jig.optimize(study, backend=jig.JaxBackend(solver="cg"))   # options via the instance
jig.verify(study, result.values, voxel=2.0, backend="numpy")  # cross-check on another backend
jig.realize(shape, values, domain, backend="picogk", voxel_size=0.2)
```

| Kind | Name | Gradients | Notes |
|---|---|---|---|
| Analysis | `numpy` | forward-mode duals (`ad.py`) for geometry, hand-written adjoints per response | No optional deps. SuperLU on CPU. |
| Analysis | `jax` | `jax.jacrev` end to end; only the linear solve has a custom VJP | `solver="direct"` (SuperLU via `pure_callback`, CPU, exact) or `solver="cg"` (matrix-free Jacobi CG, pure JAX, GPU-capable). Enables float64. JIT compiles once per study (~1 s). |
| Realization | `mesh` | n/a | Marching cubes to STL. |
| Realization | `picogk` | n/a | PicoPie. Not yet run; see "Accuracy and limits". |

The two analysis backends agree to about 1e-10 in values and gradients on
the bracket (`tests/test_backends.py`). Optimizer paths can still split once
several variables sit on bounds, because SLSQP amplifies roundoff, but
they reach the same optimum.

**How one geometry graph serves both:** shape nodes never call NumPy or JAX.
They call `ctx.ops.sqrt`, `ctx.ops.smin` and so on (`ops.py`), and each
backend supplies its own `Ops`. Arithmetic works on both value types.

**Adding a response** means one forward function per backend:

```python
@jig.JaxBackend.implements(MyResponse)
def _(state, r, scale):            # state: vol, u, vm and ws per stress sample, analysis
    return value, None             # JAX derives the gradient

@jig.NumpyBackend.implements(MyResponse)
def _(an, r):                      # an.model: vol (Ne,), scale (Ne, Q), ws (Ne, S)
    return value, {"scale": dvalue_dscale}, None   # here you write the adjoint yourself
```

The numpy version returns its gradient with respect to the material fields
it depends on (`vol`, `scale`, `ws`; see "Analysis model" below), and the
backend chains them to design parameters or densities.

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
| `evaluation` | each analysis | Responses; density `rho` and `von_mises` per element |
| `check` | each shape check | The shape's responses and stress field on the check grid |
| `run.finished` | last, always | Status (`converged`, `stopped`, `failed`, `cancelled`), result, final fields |

A listener that raises `jig.CancelRun` stops the run cleanly.
`jig.events.encode(event)` packs an event into one binary message for a
socket or queue. [docs/icd.md](docs/icd.md) specifies the events, grids,
encodings and the run directory, and is the contract for viewers and
services built on them.

### The viewer

`jig-view` draws a recorded run in 3D while it runs, or replays it after.
It needs the `view` extra (PyVista).

```bash
uv run examples/bracket_generative.py --quick --record runs   # one terminal
uv run jig-view runs                                           # another: the newest run in runs/
uv run jig-view runs --next                    # wait for the next run to start instead
uv run jig-view runs/<run id> --delay 0.05     # replay a finished run slowly
uv run jig-view runs --screenshot view.png     # no window: save the final view
```

![jig-view on the quick generative run](docs/images/jig-view-generative.png)

For `generate`, the window has three panels:

* **Left:** the density model's current design at the analysis grid (here 5
  mm). It is the ρ = 0.5 surface, coloured by von Mises stress up to the
  stress limit, with red above it.
* **Middle:** the latest shape check, the generated shape re-analysed on
  the finer check grid (here 2 mm). When the run ends it shows the check of
  the round `generate` returned. This panel, not the left one, is what the
  part is judged on.
* **Right:** each constraint over the iterations as value / limit, and the
  objective as value / initial value. Dots mark the shape checks. The gap
  between a dot and its line is the gap between the density model and the
  shape that check-and-correct closes ([theory §12](docs/theory.md)).

For `optimize` there is no check panel. The left panel shows the shape on
the analysis grid, coloured by surface-recovered stress.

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
| Ops | `ops.py` | The array functions geometry is written against; `NumpyOps` (dual numbers) and `JaxOps`. |
| Autodiff | `ad.py` | Forward-mode dual numbers on NumPy, used by the `numpy` backend. Cost is O(params x points), which fits CAD. |
| Parameters | `expr.py` | `Param`, `Const`, and arithmetic. Every node serializes to JSON. Params are shared by name. |
| Geometry | `geometry.py` | Sphere, Box (rounded), Cylinder, Capsule, Union/Difference/Intersection with `blend`, Offset, Shell, `SampledField` (a gridded distance field, used for generated designs). |
| Physics | `physics/fem.py`, `physics/discretize.py` | Trilinear hex elements on a regular grid; the geometry is never meshed. Two material models (below): finite cell for shapes, SIMP for densities. Discretization (grid, BCs, regions, surface stress recovery) is shared by all backends. |
| Responses | `responses.py` | Declarations only: `Mass`, `Volume`, `Compliance`, `Displacement(region)`, `MaxVonMises` (P-norm, recalibrated to the surface peak). `response <= limit` builds a `Constraint`. Labels must be unique. |
| Backends | `backends/` | `base.py` (interfaces, `Evaluation`, registry), `numpy_backend.py`, `jax_backend.py`, `mesh.py`, `picogk.py`. |
| Study | `study.py` | Declarative bundle. Regions are shapes, not face IDs, so they survive topology changes. Supports a mirror-symmetry plane (checked: see "Symmetry"). |
| Optimizer | `optimize.py` | SLSQP on normalized variables. Runs in rounds with stress-aggregate recalibration; the scales live on the `Analysis`, so studies are never modified. `verify()` re-analyses a design on another grid. |
| Interfaces | `interfaces.py` | `Part`, `BoltHole`, `LoadPad`, `KeepOut`, `KeepIn`, `Process`. Each interface compiles to required solid, required void, supports and loads. |
| Generation | `topology.py`, `mma.py` | Density filter, projection with continuation, MMA (Svanberg), density-to-shape conversion. Drives any backend through `Analysis.run_density`. |
| Run events | `events.py`, `recorder.py` | Events, listeners, the binary message encoding, run directories ([docs/icd.md](docs/icd.md)). |

## Theory

[docs/theory.md](docs/theory.md) is the theory manual. It states every model
behind `optimize` and `generate` in one notation (finite cell and SIMP
models, sensitivities, stress aggregation and recovery, filter, projection,
MMA, density-to-shape conversion, check-and-correct), maps each symbol to
the code, and lists the open problems. Update it with any change to the
mathematics.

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
that element's displacement field. The aggregate is then rescaled to match
that peak.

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
| Four-point bending, cut | 2.5 mm | -6.8% | -6.1% | +50% / +13% |
| | 1.25 mm | -1.7% | -1.8% | +41% / +11% |
| Plate with hole, Kt (Heywood, d/W = 0.25) | 2.5 mm (2 voxels per radius) | n/a | +3.7% | -18% |
| | 1.25 mm | n/a | +5.5% | -4% |

The tests hold these within 5% at eight voxels through a member and 10% for
the hole. The plate converges to about 5% above Heywood's formula, which is
itself approximate for a plate of finite thickness. At four voxels through a
member the model is 6-7% stiff and reads stress 6-7% low when surfaces cut
voxels, which is not conservative. Keep members at least six voxels thick
where stress matters, or check on a finer grid.

### Symmetry

`Domain(symmetry="y")` analyses half the part and mirrors it. A Study or
Part always describes the **whole** part, and the symmetry plane is only a
way to solve it faster. Analysis refuses a model whose loads or supports are
not mirror-symmetric as a whole: a load on one side only, or a force with a
component across the plane. Before v0.2 such a load was silently turned
into a symmetric pair. To model a symmetric pair of bolts, declare both, as
the examples do. Mean displacements average over the full region (the
mirror image counts).

## Generative bracket result (examples/bracket_generative.py)

Same load case and limits as the parametric bracket below (AlSi10Mg, 3 kN at
the arm tip, four M6 bolts on the wall, peak von Mises ≤ 133 MPa = yield / 1.5,
tip deflection ≤ 0.6 mm, least mass), but nothing is drawn: four
`BoltHole`s, a `LoadPad` and a cable-run `KeepOut`. 3.3 mm density grid,
380 MMA iterations with the shape checked at 2 mm, 10 minutes on the numpy
backend.

| | Generated shape, checked at 2 mm | Parametric optimum, checked at 1.5 mm |
|---|---|---|
| Mass | **74 g** | 119 g |
| Peak surface von Mises | 128 MPa (≤ 133) | 179 MPa (fails) |
| Tip deflection | 0.31 mm (≤ 0.6) | 0.38 mm |

![generated bracket](examples/results/bracket_generative.png)

It found a truss on its own: a top chord from the upper bolts to the pad, a
long diagonal from the lower bolts that passes under the cable run, and
bracing between them. It is 38% lighter than the sized parametric design and,
unlike it, meets the stress limit on its check grid. The check is converged:
the same shape reads 73.2 g, 125 MPa and 0.32 mm at 1.67 mm. At 2.5 mm it
reads 149 MPa, because its thinnest members are under four voxels thick
there (see "Validation"), which is why the example checks at 2 mm. The holes
in the exported STL are the exact cylinders, not voxels.

### How stress is constrained

* **Aggregate.** Peak stress is a p-norm (P = 8) of relaxed element stress
  `rho^0.5 * von_mises`, rescaled every iteration so it tracks the true
  peak. One aggregate over the whole part is too blunt, so `generate`
  splits each stress limit into 8 regional ones (boxes holding equal
  numbers of elements) and keeps the original as a monitored response.
* **Singularities.** Bolt faces are rigid clamps, whose edges have
  unbounded stress at any mesh size. `MaxVonMises(ignore_near_bcs=mm)`
  leaves elements that close to a support or load out of the response;
  `within=shape` restricts it to a region.
* **Check and correct.** The density model is not the part. With
  `check_voxel`, `generate` builds the shape, re-analyses it on that grid,
  and re-aims the model's targets by the ratio of shape to model
  (tightening when the shape fails, loosening a little when it has more
  than 10% slack), then refines. It returns the lightest round that passed,
  marked `OK*` in the report if it is within `check_tol` (2%) of a limit.
  The density model reads stress well below the shape (its element-centre
  stress has no surface recovery yet; roadmap item 2), so it takes three
  corrections here:

  | Round | Model target | Shape stress | Shape deflection |
  |---|---|---|---|
  | 0 | 133 | 173 MPa (fails) | 0.44 mm |
  | 1 | 100 | 161 MPa (fails) | 0.41 mm |
  | 2 | 83 | 152 MPa (fails) | 0.36 mm |
  | 3 (returned) | 74 | 128 MPa | 0.31 mm |

  ![history](examples/results/bracket_generative_history.png)

Caveats:

* **Resolve the members.** The model reads stress faithfully only when
  members are at least about 3 voxels thick; set
  `Process(min_feature=...)` to 2.5 to 3 voxels. Thinner members read 3 to 9
  times low on the shape, and the corrections then oscillate.
* **The result is conservative, not optimal.** The correction works on
  ratios, so it lands below the limit (128 of 133 MPa here), and here
  deflection ends well inside its limit (0.31 of 0.6 mm) because stress
  governs. More `check_rounds` narrow the gap at about two minutes per round.
* The check is a finite-cell analysis with surface recovery (see "Analysis
  model"), not a sign-off: confirm with a body-fitted solver.

`--goal stiffness` (least compliance for at most 100 g; stress monitored,
not constrained) is kept for comparison in
`examples/results/bracket_generative_stiffness*` (5 minutes). Checked at
2 mm it reaches 0.25 mm at 100 g, stiffer than the stress-limited part, but
peaks at 167 MPa, over the limit: a stiffness optimum is not a strength
optimum.

## Bracket result (examples/bracket.py)

AlSi10Mg, 3 kN tip load. Stress limit 133 MPa (yield 200 / 1.5), tip
deflection ≤ 0.6 mm. Optimized on a 2.5 mm grid (29 evaluations, about 6
minutes), then checked at 1.5 mm.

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

## Accuracy and limits (v0.2)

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
* **Regions select grid nodes, not material.** A support or load region
  that reaches past the part (the grid can overshoot the part's edge by up
  to a voxel) also grabs void nodes, and load put on those does not reach
  the part. Keep load regions on the part's surface.
* **Gradients at exact ties.** Where round-number dimensions line the
  geometry up with the grid, some sub-cell centres sit exactly on a medial
  surface of the SDF (equidistant from two faces), where the SDF itself has
  a kink. The gradient there is a valid one-sided derivative, and it can
  differ from a central difference by about 1%.
* The solver is SciPy SuperLU on CPU, without pivoting (K is symmetric
  positive definite; SuperLU's default partial pivoting blew up fill-in on
  grids with void regions, up to 25x slower). About 30k DOF solves in
  roughly 2-4 s.
* Units are a convention (mm, N, MPa, kg/m^3) and are not enforced yet.
* The PicoGK backend has not been run. PicoPie documents its booleans, mesh
  and STL calls but not how to build Voxels from an implicit or a mesh.
  `backends/picogk.py` probes likely entry points and, if none fit, raises
  an error listing what PicoPie offers.

## Roadmap

1. **Generative: finer grids.** Stress-constrained generation works (see
   above) but needs members at least ~3 voxels thick for the density model
   to read stress faithfully. Finer grids need item 3.
2. **Stress fidelity:** surface stress recovery for shapes is done (v0.2).
   Next: the same for the density model, so the generative model reads
   stress closer to its shape; and bolt springs or distributed coupling
   instead of clamped faces (today `ignore_near_bcs` steps around their
   singularity).
3. **Speed:** a multigrid preconditioner for the JAX `cg` solver (Jacobi
   CG slows sharply as grids grow), then GPU runs of the JAX backend.
   Generation at 1 mm needs this.
4. **Manufacturability constraints:** overhang angle for LPBF (Langelaar's
   AM filter), trapped-powder volume, build envelope. Minimum feature size
   already comes from the density filter radius.
5. **More interfaces:** arbitrary hole axes, bolted joints that transmit
   load, bearing seats, mating faces with flatness, multiple load cases.
6. **Generate, then refine:** fit capsules and plates to a generated layout
   and hand it to the parametric optimizer for exact sizing.
7. **More physics:** steady heat conduction, coupled thermal-mechanical,
   modal (first frequency).
8. **Field-driven geometry:** lattices and TPMS whose thickness follows the
   stress field. PicoGK is strong here.
9. **Optimizers:** CMA-ES or Bayesian optimization for discrete choices,
   NSGA-II for Pareto fronts.
10. **Live viewer and job service** on the run events: a browser viewer
    (WebGL) fed by a job API that streams `encode`d events over websockets
    ([docs/icd.md](docs/icd.md) §11).
11. **Units** via `pint` and a schema for the JSON format, so other tools
    (or LLMs) can author parts and studies.

License: Apache-2.0, matching PicoGK.
