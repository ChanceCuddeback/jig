# formwork

Declarative, physics-constrained CAD optimization on implicit geometry.

formwork has two ways to define a part.

**Generative: by requirements.** You state what the part touches and what
it must do: bolt holes here, a load there, keep clear of this, stay under
this mass. `fw.generate` finds where material goes (topology optimization)
and returns an ordinary shape with exact, round holes.

```python
bolts = [fw.BoltHole(f"bolt_{i}", at=(0, y, z), axis="-x", size="M6")
         for i, (y, z) in enumerate([(8, 12), (32, 12), (8, 68), (32, 68)])]
pad = fw.LoadPad("load_pad", at=(114, 20, 80), normal="+z", size=(12, 14),
                 force=(0, 0, -3000))
part = fw.Part(
    domain=fw.Domain(lo=(0, 0, 0), hi=(120, 40, 80), voxel=10/3, symmetry="y"),
    material=fw.materials.ALSI10MG_AM,
    interfaces=[*bolts, pad, fw.KeepOut("cable_run", cable)],
    objective=fw.Minimize(fw.Compliance()),
    constraints=[fw.Mass() <= 0.10],
)
result = fw.generate(part)                       # or backend="jax"
fw.realize(result.shape, {}, part.domain).save_stl("bracket.stl")
```

**Parametric: by dimensions.** You draw the layout as a graph of shapes whose
dimensions are named, bounded parameters, and `fw.optimize` sizes them with
exact gradients. Use it when you want to control the layout, or to refine
a generated design.

```python
t_arm   = fw.Param("arm_thickness", 12.0, bounds=(6, 20))
r_strut = fw.Param("strut_radius",   7.0, bounds=(4, 14))
bracket = G.union(plate, arm, G.Capsule(a=foot, b=head, radius=r_strut), blend=4.0)

study = fw.Study(
    geometry=bracket, material=fw.materials.ALSI10MG_AM,
    domain=fw.Domain(lo=(0, 0, 0), hi=(120, 40, 80), voxel=10/3, symmetry="y"),
    supports=[fw.Fixed(bolts_low), fw.Fixed(bolts_high)],
    loads=[fw.Force(tip, (0, 0, -3000))],
    objective=fw.Minimize(fw.Mass()),
    constraints=[fw.MaxVonMises() <= 133, tip_deflection <= 0.6],
)
result = fw.optimize(study, backend="jax")       # or "numpy"
fw.realize(study.geometry, result.values, study.domain).save_stl("bracket.stl")
```

Either way there are no modelling steps. Parts, studies and shapes
(generated ones included) are plain data: `node.save("x.json")` and
`fw.load("x.json")` round-trip them, and `content_hash()` identifies a
design for caching and provenance.

```python
result.shape.save("bracket_shape.json")          # a generated design, ~0.3 MB
shape = fw.load("bracket_shape.json")            # later: no re-optimization
fw.verify(part.to_study(shape), {}, voxel=2.0)   # re-analyse it on a finer grid
```

## Install and run

The project uses [uv](https://docs.astral.sh/uv/). Python is pinned to 3.13 in
`.python-version`; uv downloads it if needed.

```bash
uv sync                                      # core + dev tools (numpy, scipy, scikit-image, pytest, matplotlib)
uv sync --extra jax                          # + the JAX analysis backend
uv sync --extra jax --extra picogk           # + the PicoGK realization backend (untested, see below)

uv run examples/bracket.py --quick                   # about 15 s
uv run examples/bracket.py --quick --backend jax     # same study, JAX backend
uv run examples/bracket.py                           # 3.3 mm grid, 3 rounds, then a check at 2 mm
uv run examples/bracket_generative.py --quick        # generative, 5 mm grid, about 40 s
uv run examples/bracket_generative.py                # generative, 3.3 mm grid
uv run pytest                                        # 38 tests, about 90 s
```

## Backends

The Study is pure data; backends compute it. Interfaces live in
`backends/base.py`, and every backend is picked by name or instance:

```python
fw.available_backends()
# {'analysis': {'numpy': True, 'jax': True}, 'realization': {'mesh': True, 'picogk': False}}

study.evaluate(values, backend="numpy")                  # responses + gradients
fw.optimize(study, backend=fw.JaxBackend(solver="cg"))   # options via the instance
fw.verify(study, result.values, voxel=2.0, backend="numpy")  # cross-check on another backend
fw.realize(shape, values, domain, backend="picogk", voxel_size=0.2)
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
@fw.JaxBackend.implements(MyResponse)
def _(state, r, scale):            # state: rho, u, vm, analysis
    return value, None             # JAX derives the gradient

@fw.NumpyBackend.implements(MyResponse)
def _(an, r):
    return value, dvalue_drho, None   # here you write the adjoint yourself
```

**Adding a backend:** subclass `AnalysisBackend` (implement `prepare`
returning an `Analysis` whose `run` returns an `Evaluation`) or
`RealizationBackend` (implement `realize` returning anything with
`save_stl`), then decorate the class with `@register_analysis` or
`@register_realization`. Grid, supports, loads and region node sets come
from the shared `physics/discretize.Discretization`.

## How it works

```
Param / Expr graph ──► SDF graph ──► density on voxel grid ──► hex8 FEM ──► responses
     (declarative)      (smooth        (smoothed Heaviside)     (SIMP-style     mass, compliance,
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
| Physics | `physics/fem.py`, `physics/discretize.py` | Trilinear hex elements on a regular grid; the geometry is never meshed. Discretization (grid, BCs, regions) is shared by all backends. |
| Responses | `responses.py` | Declarations only: `Mass`, `Volume`, `Compliance`, `Displacement(region)`, `MaxVonMises` (P-norm, relaxed, recalibrated). `response <= limit` builds a `Constraint`. |
| Backends | `backends/` | `base.py` (interfaces, `Evaluation`, registry), `numpy_backend.py`, `jax_backend.py`, `mesh.py`, `picogk.py`. |
| Study | `study.py` | Declarative bundle. Regions are shapes, not face IDs, so they survive topology changes. Supports a mirror-symmetry plane. |
| Optimizer | `optimize.py` | SLSQP on normalized variables. Runs in rounds with stress-aggregate recalibration. `verify()` re-analyses a design on another grid. |
| Interfaces | `interfaces.py` | `Part`, `BoltHole`, `LoadPad`, `KeepOut`, `KeepIn`, `Process`. Each interface compiles to required solid, required void, supports and loads. |
| Generation | `topology.py`, `mma.py` | Density filter, projection with continuation, MMA (Svanberg), density-to-shape conversion. Drives any backend through `Analysis.run_density`. |

## Generative bracket result (examples/bracket_generative.py)

Same load case as the parametric bracket below (AlSi10Mg, 3 kN at the arm
tip, four M6 bolts on the wall), but nothing is drawn: four `BoltHole`s, a
`LoadPad` and a cable-run `KeepOut`. The goal is maximum stiffness
(minimum compliance) for at most 100 g. 3.3 mm grid, 200 MMA iterations,
12 minutes on the numpy backend.

| | Density model (3.3 mm) | Generated shape re-analysed (2.5 mm) | Parametric optimum, checked at 2 mm |
|---|---|---|---|
| Mass | 100 g | 103 g | 135 g |
| Tip deflection | 0.30 mm | 0.33 mm | 0.41 mm |
| Peak von Mises | 95 MPa | **143 MPa** | 150 MPa |

![generated bracket](examples/results/bracket_generative.png)

It found a truss on its own: a top chord from the upper bolts, and a
strut from the lower bolts that passes under the cable run and fans out
into a web beneath the load pad. It is 24% lighter than the sized
parametric design and stiffer. The holes in the exported STL are the exact
cylinders, not voxels.

Read these numbers with three caveats:

* **Stress was not constrained**, only reported, and the re-analysed
  shape peaks at 143 MPa, above the 133 MPa (yield / 1.5) the parametric
  study enforced. Stress-constrained generation is the next step.
* The re-analysis of the real shape is what to trust. The density model
  is 7% stiffer and reads stress 34% low, because coarse voxels smear the
  surface. The generator matches the shape's material to the density
  model's (it picks the cut level, here 0.48, to do so), which keeps the
  two close.
* It stopped at the 200-iteration cap with the design still creeping
  (max change 0.04), though compliance had flattened.

## Bracket result (examples/bracket.py)

AlSi10Mg, 3 kN tip load. Stress limit 133 MPa (yield 200 / 1.5), tip deflection ≤ 0.6 mm.

| | Initial | Optimized (3.3 mm grid) | Check (2 mm grid) |
|---|---|---|---|
| Mass | 203 g | 135 g | 135 g |
| Peak von Mises | 203 MPa (fails) | 132 MPa | **150 MPa** |
| Tip deflection | 0.94 mm | 0.52 mm | 0.41 mm |

The optimizer turned the bracket into a triangular truss. It moved the strut
head to the arm tip and the foot down to the lower bolts, then sized
everything to the stress limit. The gradients behind this are checked against
finite differences in the tests.

**The check column is the important one.** Refining the grid lowered the
deflection (coarse grids are too soft, which is safe) but raised peak stress
by 14% (element-centre sampling under-reads surface stress, which is not
safe). The peak also sits where the plate meets fully clamped bolt-pad
nodes. Clamping every node in a pad over-constrains it and inflates local
stress, so part of that peak is a modelling artifact. Treat the coarse-grid
stress limit as needing margin until the improvements below are in.

## Accuracy and limits (v0.1)

* The FEM was validated against Timoshenko beam theory: within 4% at 4
  elements through the depth and 2% at 8 (see `tests/test_fem.py`).
* Stress uses element centres on a voxel staircase. Use `verify()` at finer
  resolution, and an independent body-fitted solver (CalculiX, FEniCSx)
  before you build anything.
* The solver is SciPy SuperLU on CPU. About 20k DOF solves in roughly 1 s;
  50k DOF takes about 20 s.
* Units are a convention (mm, N, MPa, kg/m^3) and are not enforced yet.
* The PicoGK backend has not been run. PicoPie documents its booleans, mesh
  and STL calls but not how to build Voxels from an implicit or a mesh.
  `backends/picogk.py` probes likely entry points and, if none fit, raises
  an error listing what PicoPie offers.

## Roadmap

1. **Generative: stress and finer grids.** Stress-constrained generation
   (minimum mass under a stress limit) works through the same code path but
   is untested; the next step is to make it reliable. Finer grids need item 3.
2. **Stress fidelity:** sample stress near the surface (SDF-aware
   recovery), add bolt springs or distributed coupling instead of clamped
   faces, and add an automatic verify-then-tighten loop.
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
10. **Units** via `pint` and a schema for the JSON format, so other tools
    (or LLMs) can author parts and studies.

License: Apache-2.0, matching PicoGK.
