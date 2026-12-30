# Design: physics as plug-ins

Status: **historical**. On 2026-12-30 jig was narrowed to printed, bolted
brackets: the interface of step 1 and the heat and pressure physics stay; the
flow models, `AutodiffSolver` and the JAX backend below were removed (commit
`9f40958` has them), and steps 4 and 5 are dropped.

Accepted 2026-12-13. Steps 1 to 3 are **built**; steps 4 and
5 are planned. Numbers marked *measured* come from runs on
2026-12-13.

## 1. The goal

jig was a linear-elastic tool. The parts it should eventually design, heat
exchangers and rocket engines among them, are governed by heat and flow as
much as by stress. Two requirements shape how that is added:

1. A user can add a physics without changing jig's source.
2. The physics that come with jig use the same interface. If elasticity
   needed a private shortcut, the interface would be missing something, and
   the first serious plug-in would find out what.

Three rules of jig's stay as they are: declarations are plain data, the
geometry reaches a physics only through material fields, and a design is
judged on its shape, never on the density model.

## 2. The interface

```
geometry ──► material fields ──► physics 1 ──► physics 2 ──► responses
             fill, vol, ws, scale   states        states         values
                  ▲                    │             │              │
                  └────── vjp ◄────────┴──── vjp ◄───┴──────────────┘
```

A **state** is a nodal field that a physics solves for, named by a string
(`displacement`, `temperature`), with one row per load case.

| Piece | Written by | What it says |
|---|---|---|
| `Physics` | plug-in | Declaration on `Study.physics`: the states it `provides`, those it `reads` (needs) or `uses` (takes if there), its settings |
| `PhysicsSolver` | plug-in | `solve(model, states)` and `vjp(model, states, grads)` on a discretized study |
| `Condition` | plug-in | What drives the physics, on `Study.conditions`. Using one switches its physics on; one the physics does not read (`Physics.accepts`) is refused |
| `SurfaceFilm`, `SurfacePressure` | plug-in | A film or pressure on the part's surface: `surface_field` on the grid, `on_mesh` on the body-fitted mesh |
| `Response.evaluate` | plug-in | A value and its partials with respect to states and fields |
| ordering, adjoint chain, backends, events, JSON | jig | |

The important choice is `vjp`, a physics' derivative applied backwards. A
solver never sees a response or a design variable. It is handed
$\partial R/\partial(\text{state})$ and returns the same derivative carried
to the material fields and to the states it read. jig calls the `vjp`s in
reverse order, which gives exact gradients through any one-way chain
([theory §7.8](../theory.md#78-chained-physics)). Neither elasticity nor
conduction contains a line about the other's equations: elasticity says how
a temperature loads it, and the chain does the rest.

**Ways to write a solver**, easiest first:

* `LinearVoxelSolver`: a linear, symmetric field equation. Give the element
  matrices and the conditions.
* `AutodiffSolver`: one JAX function for the states; JAX derives the `vjp`.
* `PhysicsSolver`: both operations by hand. An external solver with its own
  adjoint would go here (§6, step 5).

**Both backends.** On the JAX backend, elasticity is traced natively, as
before. Any other physics or response runs on the host and is wired into
JAX's differentiation through its `vjp`. A plug-in written once in NumPy
therefore works on both.

**Processes that never import the plug-in** (`jig-run`, sweep workers) load
it through the `jig.plugins` entry point group. A class name that jig
already uses is refused, so a saved study cannot change meaning; plug-ins
prefix theirs (`kind="mypackage.Ohmic"`).

**Not checked is never passed.** The body-fitted check is a second solver,
and a plug-in may not have one for it. A response it cannot compute is
listed in `Validation.not_checked` with the reason, and judged on the voxel
check. If there was no voxel check either, the design is not feasible. The
load-path test asks the same question of every physics: do its sources
reach its sinks through material?

### What was considered and not chosen

* **Automatic differentiation of everything, JAX only.** It would make
  plug-ins shorter, but the fastest solver on every grid measured is
  PARDISO on the NumPy backend, and an external flow solver cannot be
  traced.
* **One global coupled system.** Needed for two-way coupling, wasteful for
  one-way, and every plug-in would have to know the others' unknowns. Two
  fields that need each other are one physics that provides both states.
* **Responses that solve their own adjoint**, as jig's did. Batching them in
  the physics keeps the single solver call per evaluation that made the
  NumPy backend fast.

## 3. Step 1, built: the interface, with elasticity on it

Elasticity is now `physics/elasticity.py`, one `Physics` among others. The
number to beat was no change at all (*measured*):

* 672 of 672 recorded arrays and values are bitwise equal before and after
  the port. They cover shape, density and SDF runs with gradients, load
  cases, symmetry, springs, inclusions and an orthotropic material, on
  `numpy`, `jax` and `jax-cg`.
* The body-fitted check gives bitwise equal responses on the same meshes.
  (fTetWild's mesh differs from run to run, so the comparison replays one
  set of meshes through both versions.)

Removed: `NumpyAnalysis.adjoint_term`. A response that used it returns its
partial under `"displacement"` instead.

## 4. Step 2, built: steady conduction and thermal stress

`FixedTemperature`, `HeatSource` and `Convection`; `MeanTemperature` and
`MaxTemperature`; thermal strain in elasticity; the same on the body-fitted
tetrahedra; `jig.Thermal` on materials. The models are in
[theory §3.8, §7.6 and §7.7](../theory.md#38-steady-heat-conduction).

| Check (*measured*) | Result |
|---|---|
| Fourier's law along a bar, 8 voxels across | within 1.5%, aligned and cut |
| Even heating, free and held | growth within 0.1%, stress within 1% |
| Linear temperature through a held bar's depth | peak stress −8.3% at 4 voxels, −5.4% at 8 |
| Tetrahedra against CalculiX: conduction | $5\times10^{-6}$ °C of 22 °C |
| Tetrahedra against CalculiX: thermal stress | $7\times10^{-7}$ of the peak |
| Gradients against finite differences | $10^{-3}$ (parameters), $10^{-4}$ (densities) |

One choice was changed by a measurement. The plan was to use each element's
mean temperature in the thermal strain, the usual remedy for spurious
stress in low-order elements. The trilinear temperature turned out better:
+0.9% against −10.6% on the tip deflection of a bar four elements deep.

The interface was then tested from outside.
[`examples/custom_physics`](../../examples/custom_physics/) adds electrical
conduction in about 60 lines that import jig and change nothing in it, and
`tests/test_custom_physics.py` adds a second plug-in that reads jig's
temperature.

### Known gaps

* Elasticity's stiffness basis, loads and supports still live on the shared
  `Discretization`. This costs a heat-only study some memory, and it is the
  one place where elasticity is not like the others.
* The voxel grid resolves a wall with at least four voxels. Heat exchanger
  walls of 0.5 mm would need a 0.12 mm grid, far past what a direct solver
  holds for a whole part.

Two gaps listed here before step 3 are closed: a plug-in can now put heat and
force into jig's physics, and films and pressure follow the designed surface.

## 5. Step 3, built: reduced flow models, and the geometry for them

What most thrust-chamber and cold-plate sizing uses, at the cost of a few
conduction solves. The models are in
[theory §3.9 to §3.11](../theory.md#39-films-and-pressure-on-the-parts-own-surface).

| Piece | What it is |
|---|---|
| `CoolantChannel` | One-dimensional coolant, coupled to the wall: one physics (`ConjugateHeat`) and one linear system |
| `Nozzle`, `NozzleHeat`, `NozzlePressure` | Isentropic flow from the contour, with Bartz's film coefficient |
| `Pressure`, `AeroPressure` | Pressure on the surface, given or from a coefficient (`SurfaceLoads`) |
| `Revolve`, `Sweep`, `RectSweep`, `PolarArray`, `Gyroid` | Geometry, each an SDF with gradients |
| `Thermal.strength` | Strength against temperature, used by `MaxFailureIndex` |
| `Evaluation.warnings` | Where a run left a model's range: in the log, the report and the run events |

| Check (*measured*) | Result |
|---|---|
| Thick tube under pressure, work against Lamé | −4.7, −2.2, −1.0% at 2, 1, 0.5 mm |
| Coolant: heat in against heat taken up | $10^{-9}$ |
| Nozzle wall pressure against JPL's test 306 | within 1% before the throat, up to +39% just past it, within 6% downstream |
| Bartz's film coefficient against JPL's test 268 | +21 to +116%, +44% at the peak |
| Gradients against finite differences, both backends | $3\times10^{-3}$ (coolant), $10^{-2}$ (nozzle) |

**What the surface turned out to need.** The plan (D2) was a new material field,
$\lvert\nabla H(\phi)\rvert$. The existing fill was enough: differences between
neighbouring sub-cells give the area, on both backends, and for a generated
shape as for a drawn one. What mattered more was where the load lands. Split
evenly between the two sides of the surface, half of a pressure pushes on
empty sub-cells, and the compliance of a pressurised tube came out 60% high.
The area now goes to the sub-cells that hold material.

**Regions are fixed, and that bites.** A coolant channel's region must enclose
the channel for every design. In the first version of the
[cooled nozzle](../../examples/cooled_nozzle/) example it reached out of the
part when the part became thin, and the open air counted as water: the
pressure drop read a tenth of what it was, with no sign of it. A run now
reports this. Regions that follow the design would remove the problem.

**Not done:**

* A check against a whole cooled chamber (D4). The measurements found are for
  hydrogen above its critical pressure (NASA TM-107270), whose properties vary too
  much for a `Fluid` with constants, and are published as plots. The parts are
  checked one by one instead.
* Surface conditions in the density model, so `generate` cannot place a channel.

## 6. Steps 4 and 5, planned

**Step 4. Laminar flow with heat transfer, in 3D**, for heat exchangers
whose channels are found rather than drawn: Navier–Stokes with a porosity
(Brinkman) term in the solid, coupled to conduction. This is the first
nonlinear physics and the first non-symmetric matrix, so it needs new solvers
beside PARDISO's Cholesky. It is also the first physics where the void is
the interesting part.

**Step 5. Compressible and external flow** through a separate program with
its own adjoint, such as SU2, behind a `PhysicsSolver`: jig sends a surface,
and gets back pressures and, for `vjp`, surface sensitivities. jig should
not write a compressible flow solver. The regime it would serve (shocks,
turbulence, wall functions) takes years to validate, and those codes have
done it.

Steps 4 and 5 are each larger than everything built so far.

## 7. Decisions for step 3

Accepted on 2026-12-13; the last column says what became of them.

| | Question | Decision | Outcome |
|---|---|---|---|
| D1 | How does a physics feed another that does not know it? | Named nodal inputs that any physics may provide: `heat_input` (mW) read by conduction, `force_input` (N) read by elasticity, summed over providers | Built as decided. Any number of providers; jig switches the reader on |
| D2 | Should convection and pressure follow the designed surface? | Yes, for shapes first: the surface measure $\lvert\nabla H(\phi)\rvert$ as a new material field. For densities, the boundary between solid and void is an approximation of its own, so decide it after the shape model is validated | Built for shapes, from the fill, without a new field |
| D3 | Temperature-dependent strength? | A table on `Thermal`, used by the failure index. Without it a hot part is judged on cold strength, which is unsafe for step 3's parts | Built as decided |
| D4 | Which published case validates step 3? | A regeneratively cooled rocket chamber with measured wall temperatures and coolant rise. Which one is open | Not settled. Parts checked against JPL TR 32-415 and closed forms; no whole chamber |
