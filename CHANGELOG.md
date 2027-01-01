# Changelog

## Unreleased

### Added

* **Contact with friction.** `Contact(name, against, friction=, stiffness=)` on
  a `Study` or `Part`: a rigid obstacle of any shape that the part presses on,
  slides along and leaves, with `ContactForce` and `ContactPressure`. It works
  in `optimize`, `generate` (exact gradients) and the body-fitted check, where
  it agrees with CalculiX to 0.1% through lift-off and slip. A part that
  nothing holds is refused.
* **Bolts that pull.** `Spring(preload=)` is tightened before the load, and
  `BoltHole(contact=True)` holds its part by that pull on a `Contact` instead of
  gluing its face: prying, lifting and slip come out of the model, and
  `tension()` is the bolt's real tension. Event schema 1.15.
* **Contact between two parts that both give.** `Contact(against=jig.Body(...))`:
  a second elastic body with its own material, supports, loads and mesh, in
  `optimize`, `generate` and the body-fitted check. Within 0.2% of CalculiX on
  meshes that do not match. `body.response(...)` reads displacement, reactions
  and stress off it, `BoltHole(through=body, nut=)` bolts the part to it, and
  `Spring(anchor_on=, anchor=)` is the spring between two bodies. The PLA
  bracket designed for a rigid wall sags 1.38 mm on a 6 mm PLA panel, past its
  1 mm limit; designed for the panel, 0.96 mm at 55 g against 42 g. Event schema 1.16.
* **Generated parts use all their mounts.** Each fixed bolt hole or insert has to
  carry a share of the load (`Part.mount_share`, 0.25 of an even one; 0 for the old
  behaviour), where before a boss that the design did not need was left standing by
  itself. `required=False` lets `generate` leave a mount out, hole and all
  (`result.dropped`). Event schema 1.19.
* The shape stage aims from its first step at the limits less the error its check will
  add, as the check before it measured it. Its corrections aim 3% inside a violated limit, and a round in which
  no step meets every limit returns the closest of its later ones.
* Contact: where the last design's solution leads every method astray, the solver
  starts again from the tightened state. It gave up ("nothing holds the part") on one
  design in a few.
* **Lighter parts with thin arms, which hold on tetrahedra.** The shape stage starts from
  a shape whose thin necks were made whole first, where its smoothing used to cut them;
  it returns a step of its later half, not an early one that met the limits because it was
  still heavy; and its minimum thickness now counts the shells beside a
  screwdriver's channel. On eight test parts: a metal bracket with a stress limit 181.8 to
  92.8 g, nylon 57.3 to 40.5 g, a hook 38.8 to 30.4 g, and one arm heavier, 49.9 to
  63.5 g, for its members now keep their minimum.
* A check is not passed where an interface hangs by a neck under one of its voxels
  (`necks`, `[UNSURE]` in the report; event schema 1.20).
* **The shape stage is on by default** where there is a `check_voxel`
  (`shape_stage=False` for the old behaviour). It now runs on the check's grid,
  starts from a design that passed its checks, holds the material that carries an
  interface, keeps the buckling margin, calibrates the minimum thickness to the
  thinnest neck, and takes smaller steps towards the end. Its default is 30 steps, not
  60. Six generated brackets came out 18 to 44% lighter,
  and pass on the body-fitted mesh. If it does not improve on the density design, that is returned.
* **Voxel checks count pieces and find buckling factors** (`checks[k]["pieces"]`,
  `["apart"]`, `["buckling"]`). A bolt boss that nothing reaches passed before, if the
  body-fitted check was off. `jig.verify(..., buckling=True)` reads the factors of any
  shape. Event schema 1.18.
* **Checks carry an error bar.** Each voxel check runs a second time with voxels
  twice as large, and takes a third of the difference for its error (`result.checks[k]["error"]`,
  `0.465 +- 0.11` in reports). The stress of a generated part has a floor on
  it, fitted to four PLA brackets, because two grids can agree by luck. A limit that is met only without
  the error reads `UNSURE`, and the design is not feasible: designs that sat
  on their limit come out slightly heavier. Event schema 1.17.
* **Correction rounds that keep the best design.** A round that comes out worse is
  undone and the next goes half as far. A least-mass design is last moved onto its
  limits by its surface level, without optimizing.
* **Faster.** A shape's analysis leaves out the space without material (9.2 to
  0.7 s for a bracket at 2.5 mm, half the memory), and contact is condensed
  onto the unknowns that touch (3 to 0.6 s per design). The PLA bracket takes
  79 s instead of 108, with bolts and wall contact 338 s instead of 1255 (2 cores).
* Fixed: with PARDISO (x86-64), a shape in two pieces stopped the run with "not
  positive definite" since the void left the system. Negligible springs hold a
  piece that nothing else does; a sound part is analysed as before, to the last bit.
* `analysis().run()` and the body-fitted check hold OpenBLAS to one thread, as the drivers do:
  with contact it takes half the time on two cores.
* On the voxel grid a contact point no longer forms at an obstacle's sharp edge,
  past its face: a block overhanging a beam read 108 N of contact for 100 N of load.
* The body-fitted check averages a region's displacement up to the region's
  edge, where it took only the faces wholly inside: a small patch read up to
  34% high.
* On the body-fitted mesh a `Spring` now pulls through the middle of its
  region: faces that the region's edge crosses count with the part inside.
  On a 3 mm mesh a bolt's pull was up to 2 mm off its axis, and a lever's
  bolt tension read 603 to 648 N where it now reads 594 N on every mesh.
* Material cards for prints, from makers' data sheets: `PLA_FFF`, `NYLON_FFF`
  (PA6/66, dry) and `NYLON_FFF_WET` (water-soaked).
* **The body-fitted check finds the buckling factor** of every load case
  (`Validation.buckling`): linear, on the 10-node tetrahedra, with the
  material's directional stiffness. A part that buckles below its load fails
  the verdict; `min_buckling_factor` on a `Part` or `Study` asks for more. A
  column that passed its stress limit at 12,000 N reads 0.427. Reports list
  buckling as not checked only where no body-fitted check found it. The
  optimizers do not see the factor.
* **Bolted-joint checks.** `jig.Joint(bolts).checks(material)` and
  `BoltHole.checks(material)` return constraints against crushing under the
  head or washer, the bolt's proof stress, the face opening and the joint
  slipping. Slip is judged for the bolts of a face together. Defaults to
  replace with your own: friction 0.2, and half of the preload left after
  creep. `slips=True` checks the bolt's shank and the hole's wall instead.
  The PLA generative bracket on bolts slips by these checks at its 600 N of
  preload (quick size).
* A `Part` refuses a bolt preload that crushes its material: 5 kN on an M6
  socket head is 113 MPa, and PLA takes 82.9.
* **Print direction and overhang limits.** `Process(build="+z",
  max_overhang=45)` keeps generated material from overhanging, with
  Langelaar's additive manufacturing filter after the projection. Bosses and
  pads get material under them where that is possible; the report names those
  that cannot. `result.print_check` and `jig.overhangs()` measure what
  overhangs on any finished surface; this is reported and is not part of
  `feasible`. `jig.print_orientations()` ranks the six build directions by
  overhang and failure index. A part whose printed material is oriented
  against `Process.build` is refused. The limit is 45° and applies to the
  density stage only: the shape stage can add overhang back. Without
  `max_overhang`, designs are unchanged.
* Reports name creep among what is not checked. Event schema 1.12.
* **The body-fitted check corrects the design.** `generate` used it only as
  the last verdict. A shape that fails it now re-aims the density model (or
  the shape stage) at what it read, up to `validate_rounds` times (2; 0 for
  the old behaviour), and stops at the first shape that passes. Stress limits
  are aimed 10% inside, because the check's mesh differs from run to run. Two
  nylon brackets that passed the voxel check and failed this one now pass
  both, 11 and 21% heavier. A run that it corrects is not bitwise
  repeatable. Event schema 1.13.
* Without PARDISO the default body-fitted mesh is held to about 40,000
  tetrahedra: 64,000 took SuperLU 5.4 GB. Each check frees its factor at once.
* `generate` and `refine` give slack back only when every limit is met: a
  stress swung 0.87, 1.44, 0.46, 1.15 over four rounds while another limit
  failed. If no round passes they return the one closest to passing, not the last.

### Removed

jig is now for printed, bolted brackets. Commit `9f40958` is the last with
what follows; studies that use it do not load any more.

* The nozzle and coolant physics: `Gas`, `Nozzle`, `NozzleHeat`,
  `NozzlePressure`, `NozzleContour`, `Thrust`, `Fluid`, `CoolantChannel`,
  `ConjugateHeat` and their responses, and `examples/cooled_nozzle`. Heat
  conduction, thermal stress, films (`Convection`) and pressures (`Pressure`,
  `AeroPressure`) stay, and so does the interface for physics of your own.
* The JAX backend (`jax`, `jax-cg`, the `jax` extra) and `AutodiffSolver`.
  Without PARDISO, `"auto"` is now NumPy with SuperLU.
* The PicoGK backend, which was never run.

### Wrong answers fixed

* **A generated part in several pieces fails.** Two of a bracket's four bolt
  bosses came out joined to nothing, each held by its own bolt, and every
  limit read as met. The body-fitted check now counts such pieces, and a
  shape with more than one is not feasible. Event schema 1.14.
* **`refine` drops the body-fitted verdict of the design it starts from.** It
  carried that over to the new shape, which nothing had checked.
* **Peak stress on surfaces oblique to the grid.** Voxels less than a
  quarter full are now read from the well-filled voxels under them (theory
  §8.7). A 4 mm fillet reads within 4% of the body-fitted check from 1.5 to
  0.6 mm, where it read up to 21% high; a flat face 17° off the grid reads
  +3% instead of +21%. Peaks generally drop, so stress-limited designs come
  out lighter. Members under 2.5 voxels deep read as before. Bending in
  members about 4 voxels deep can read up to 12% low, which noise used to hide.
* **The body-fitted check no longer braces a symmetric part.** It pinned
  three nodes to the mirror plane even where the supports already held the
  part. It now pins only the motions they leave free.

Cases where a run finished normally with a wrong answer, and sweeps.
Existing sweep directories run again in full: their points were not keyed on
jig's code, so they could hold results from before these fixes.

* **Limits can have any sign, or be zero.** A negative limit was enforced
  the wrong way round: a cantilever with an upward tip motion ≥ −0.10 mm
  went to its thinnest, 4.0 mm, and sagged 0.459 mm. It now comes out
  6.995 mm thick, as with a sag ≤ 0.10 mm. A limit of 0, such as
  `BoltHole.clamp() >= 0`, raised `ZeroDivisionError`. For a limit of 0,
  violations and `check_tol` are amounts in the response's unit.
* **A check never loosens a limit it finds violated.** With limit, check
  and model of different signs, the ratio rule could: `clamp >= 500` with
  510 N on the analysis grid and −100 N on the check was re-aimed at
  −2550 N. It now uses their difference and aims at 1110 N.
* **Stress regions that `ignore_near_bcs` covers are left out.** `generate`
  read 0/0 there, and MMA then returned the design unchanged, "converged".
  An 85.7 g block now carves down to 10.9 g on the density model at 4 mm.
  A stress response that reads no element at all raises `ModelError`, and a
  NaN or infinite response that an optimizer reads raises `SolverError`.
* **Regions refuse design variables.** Regions, `within` shapes, inclusions
  and conditions (heat sources, films, pressures) are placed once, so a `Param` with bounds in one moved the part
  and left the load behind. That now raises `ModelError`, as does giving
  another value to an unbounded `Param` that places one. Studies that relied
  on it need plain numbers there.
* **`jax-cg` no longer returns an unconverged solution.** A solve, forward
  or adjoint, that has not reached `tol` in `maxiter` iterations raises
  `SolverError`. Capped at 30 iterations, the bracket at 5 mm had read a
  deflection of 0.136 mm, against 0.568 mm converged (356 iterations with
  its adjoints), with no warning. Converged results are bitwise unchanged.
  `JaxAnalysis.cg_iterations` tells how many the last run took.
* **The shape stage and its check read the surface that is exported.** They
  took the spline's value for a distance, and where it had gone flat, on thin
  members, partial material outside the surface carried load. A test
  cantilever passed its 150 MPa limit at 151.6 MPa (within the 2%
  tolerance) with its solid in two pieces; the check now reads 1683 MPa on
  it. Shapes saved by an earlier shape stage are read correctly too: check
  them again. The stage stays experimental and off by default: judge it on a
  finer grid than its own, or with `validate`.
* **MMA survives a part cut through.** A constraint 10^4 times over its
  limit ended the run with `ZeroDivisionError`. Constraints up to 100 times
  over are treated exactly as before.
* **A pin between two node layers stays a pin.** A thin support region
  midway between layers held both, which stops the part from turning there:
  the four-point beam bent 22% too little on a 2 mm grid and 44% too little
  at 3.33 mm, silently. It now holds one layer (0.5% and 4.5%), and a support
  the grid cannot place on its nodes is reported.
* **A `Force` pulls through the middle of its region.** It was shared evenly
  by the region's nodes, whose own middle can be off it: a 10 mm round bar in
  tension read 11 to 26% too much peak stress, from bending that was not
  there. Where the nodes are centred, results are unchanged, bit for bit.
* **One response can have two limits** (`sag <= 0.1`, `sag >= 0.05`).
  `verify`, sweeps and `optimize(check_voxel=...)` refused them as "two
  different responses", because they rebuild the study from JSON. A sweep
  reports the worse violation, and `jig-view` draws a curve for each.
* **A killed sweep worker loses one point, not the sweep.** One process
  dying (out of memory, say) failed every point still waiting.
* **The sweep cache follows jig's code**, so a fix to the physics is never
  answered with an old result. An STL asked for later is written from the
  cached design.
* **A stress limit where there is no material yet** crashed `optimize` in
  its second round with `ZeroDivisionError`.
* **Refused when built, with a `ModelError`:** a `Param` whose value or
  bounds are not finite, a `Displacement` whose direction is not a nonzero
  3-vector, and a `Cylinder` or `Cone` axis other than x, y or z. A
  `Capsule` whose ends meet is a sphere, where it was NaN.
* **PARDISO runs repeat on any number of threads again.** Several right-hand
  sides at once (an optimization step's adjoints) gave different last bits
  on 1 thread and on several, on some CPUs, so a run could end in a
  different design on another machine. They are now solved one at a time,
  which gave the same bits on 1 to 32 threads on Intel and AMD CPUs.
  Optimizing with PARDISO is slower for it: `generate` took 20-45% longer on
  the 2.5 mm generative bracket and about twice as long on the motor mount
  at 5 mm (four load cases). It can also end in a slightly different design
  than before. Shape checks above 100k unknowns are as before.
* **`jig-install-calculix` works again** on Linux and macOS. On 18 December
  2026 micromamba's release files were replaced under the same version, and
  their checksums no longer matched jig's. jig now downloads the original
  files from conda-forge's mirror; its checksums are unchanged.
* `viz.render_comparison` shows ≥ limits as such, not as ≤.

Studies and parts that none of this concerns give bitwise the same
designs.

### New and changed

* **A minimum member thickness for the shape stage**:
  `Process(min_thickness=2.0)`, in mm, or `jig.refine(min_thickness=...)`.
  By default members are at least two voxels of the stage's grid thick.
  Without a minimum the stage thinned a test cantilever's member to 0.05 mm,
  which its 1 mm grid read as 151 MPa and the body-fitted mesh as over 2000.
  The report names the thinnest member found (events: schema 1.10).
* **Reports name what no model looked at**: buckling, fatigue and
  vibration, under every verdict on a loaded part, and as `not_modelled` in
  results and events (schema 1.11). A 150 mm column sized by `optimize`
  passed its stress limit at more than twice its buckling load.
* **The tests run on a small machine**: 2 cores and 8 GB, about 9 minutes
  with `uv run pytest -n 2 --dist loadfile` (pytest-xdist is new in the dev
  group). The heaviest use coarser grids or meshes with the same tolerances,
  except NAFEMS LE10, which now stops at 28,611 unknowns (−3.62%). CI also
  runs on ARM Linux.
* **Faster `generate`.** On the 2.5 mm generative bracket (380 iterations,
  four checks at 1 mm) the optimization and its checks took 660 s instead of
  972 s, one run each on a machine busy with other jobs. The body-fitted check
  of its result took 328 s instead of 503 s, and fTetWild's meshing is 290 s
  of that. The MMA subproblem, stiffness assembly and its sparsity pattern,
  and the stiffness and stress partials are now compiled loops
  (`kernels.py`), and the search for the shape's level evaluates the
  interfaces once instead of 30 times. Shapes are evaluated in small blocks of
  points, and the stiffness of tetrahedra no longer goes through one slow
  `einsum`. The models are unchanged. Rounding differs in the last bits, so a
  long run ends in a slightly different design: here 25,708 mm³ against
  25,777. **Numba is a new dependency**; it compiles on first use (some
  seconds) and caches the result.
* **A nozzle from its thrust.** `NozzleContour.for_thrust` sizes the throat,
  exit and chamber from the gas, the pressures and a thrust, and draws the
  bore (theory §3.12). Any of its dimensions can be a `Param`, and the new
  response `Thrust` reads what the changed nozzle delivers off the shape:
  +0.2% at 2 mm of a nozzle sized for 500 N. The cooled nozzle example now
  starts from a thrust instead of radii. Expressions gain `jig.expr.sqrt`.
* **Bells.** `for_thrust(bell=0.8)` gives the diverging wall the most thrust for
  80% of a 15° cone's length, by Rao's method on the axisymmetric flow (theory
  §3.13). At an expansion of 14 it gives 1.0% more thrust in vacuum than the
  15° cone; below about 6 it gives less, and only saves length. Its exit angle
  is 9.4° where the chart in NASA SP-125 gives 9.8°.
* **Coolant channels and nozzles in the body-fitted check.** `jig.validate` now
  solves `CoolantChannel`, `NozzleHeat`, `NozzlePressure` and `Thrust` on
  the tetrahedral mesh, with areas from sections of the exact shape; they
  were reported as not checked. On the cooled nozzle it reads a failure
  index of 0.763, where the grid scatters between 0.78 and 0.90. A
  `SurfaceFilm` or `SurfacePressure` of your own takes part through
  `on_mesh`. `Validation.warnings` now carries the flow models' warnings.
* **Coolant correlations of your own.** `CoolantChannel.film`,
  `.pressure_drop` and `.flow_warnings` are methods a subclass overrides,
  for the voxel model and the body-fitted check alike.
* **A condition no physics reads is refused.** A user's condition that
  named `HeatConduction` or `SurfaceLoads` without being one of their kinds
  was left out of both models without a word. `Physics.accepts` now says
  what a physics reads, and `Elasticity` reads no conditions.
* **`jig-view` colours any field against its own limit.** `--field NAME`
  chooses `von_mises`, `failure_index`, `temperature` or a field of a
  user's own physics, and `--range LOW HIGH` fixes the scale. The scale
  ended at the lowest limit in MPa, whatever it limited, so a 0.1 MPa
  pressure drop drew a whole part red. Responses now name the field they are
  the peak of (`Response.peak_of`), and run events carry it (schema 1.9). A
  study with a `MaxFailureIndex` also records the field `failure_index`.
  Without `--field`, a field with a limit is shown ahead of one without.
* **`blend` is now a fillet radius in mm.** Parametric unions, differences
  and intersections are filleted by a rolling ball (Rossignac & Requicha
  1986) instead of the polynomial smooth minimum: a circular arc of that
  radius at any angle between the faces, which flush faces do not feel. On
  an L of two boxes at 1 mm the volume error falls from +5.5% to +0.1%
  (4 mm) and from +14.2% to +0.1% (8 mm). Theory §4, design note
  `docs/design/fillets.md`.
  **Upgrading:** the same `blend` gives a different shape, with much less
  material where faces meet at a shallow angle, so re-check finished
  designs. `method="polynomial"` on `Union`, `Difference` or `Intersection`
  keeps the old blend. Files saved before this change load with it, and
  generated parts still use it, because a fillet showed no clear gain on
  them. An analysis of the parametric bracket takes about 1.6 times as long
  at 1.5 mm (34 s against 21 s).
* **A shape that reaches past its `Domain` is reported.** The analysis stops
  at the domain's faces and left the rest out without a word. The run's
  warnings (`Evaluation.warnings`, log, report, events) now name the face,
  the place and how far. `Domain(cuts=("z lo",))` marks a cut that is meant,
  such as a half model's plane. `sweep` reruns cached points once, since
  `cuts` is now part of their key.
* **The parametric bracket example changed.** With true 8 mm fillets it
  returns 119 g at 134 MPa on the 1 mm check (was 114 g at 131 MPa), 0.8%
  over the limit and within `optimize`'s 2% tolerance; the body-fitted check
  reads 117 MPa. The strut's ends, which reached 3 mm past the wall face and
  the arm's top, outside the analysed domain but partly in the exported STL,
  are trimmed flush.
* **Dual contouring follows Ju et al. (2002).** Each edge crossing is now
  the root of the SDF on the edge (Illinois method), not the linear
  interpolation of the two samples, and the QEF drops singular values
  below 0.1 as the paper does, not eigenvalues below 10% of the largest.
  The median distance from sharp edges to the mesh falls from about
  0.05 h to 0.003–0.008 h, and the mean volume error over the benchmark's
  five shapes from 0.43% to 0.27% at 1 mm. On smooth convex surfaces the
  mesh now sits slightly outside (sphere: +0.25% volume at 1 mm, was
  +0.13%). Non-manifold edges are unchanged. The body-fitted check builds
  its surface this way; on the generated brackets its stress readings
  moved by −13% to +18%, against a scatter of about 15% between fTetWild
  meshings of one surface (theory §13.2 item 14), so one meshing each
  cannot tell the surface's effect from the mesh's. The examples'
  body-fitted readings, re-run on the same shapes at the same sizes:
  bracket 104 → 108 MPa (unaveraged 131 → 138); `--goal stiffness`
  106 → 107 MPa; `--mount bolts` 103 → 122 MPa (122 → 126); PLA index
  0.589 → 0.538 (unaveraged 0.722 → 0.628, now under the limit); PLA with
  inserts 0.891 → 0.776, still failing; motor mount 129 → 122 MPa, with
  four loose slivers (5.7 mm³) now kept in its mesh. Deflections and
  masses moved by under 1%.
* **`method="surface-nets"` is removed.** Nothing used it; use
  `"dual-contouring"` or `"mc"`.
* **`jig.validate`: the body-fitted check.** It analyses the exported
  shape again on 10-node tetrahedra that follow its surface, using
  published methods only: dual contouring, fTetWild, SOLID187/C3D10
  elements, consistent loads, and averaged nodal stress. It reads the same
  study as the voxel model and returns a `Validation`. On the four-point
  beam at 2 mm, deflection and peak stress are within 0.12% of beam
  theory; the voxel model is held to 5% there. NAFEMS LE1 converges to
  −0.38% and LE10 to −1.61%. README "The body-fitted check", theory
  manual §11.3.
* **`generate(validate=...)`.** It runs the body-fitted check on the
  returned shape after the check rounds, and the report, `sweep` and
  `jig-run --validate` judge the design on it, with the voxel check beside
  it. It changes neither the design nor which round is returned.
  `jig-view` draws it in the check panel: the tetrahedral mesh's surface
  coloured by stress, and its values as diamonds on the chart.
* **The body-fitted check is on by default** in `generate`, at half the
  analysis voxel, coarsened to keep the mesh near 100,000 tetrahedra
  (`validate=False` or `jig-run --no-validate` skips it). On the examples
  it took 3.2 to 6.7 minutes at 1.38 to 1.85 mm.
  A shape it refuses because a load reaches no support is reported as
  `result.validation_failure` and `[VIOLATED] load path`, not raised
  (`LoadPathError` is the new error class). **Upgrading:** runs take
  longer by one tetrahedral analysis, and `sweep` reruns cached points of
  a Part once, since `validate` is now part of their key.
* **fTetWild runs in a child process.** It crashed with an access violation
  in 2 of 130 meshings of the four-point beam (Windows), which ended the
  Python process and would end a `generate` run now that the body-fitted
  check is on by default. A crash is now retried in a new process, up to
  twice. Starting the process costs 1.5–2 s per meshing.
* **Fixed: the voxel shape check could pass a part in two pieces.** The
  generated shape's field was scaled density, `(level − x̃)·2r`, not a
  distance: on the 40 mm test cantilever after 12 iterations, a 6 mm grey
  gap read 0.375 mm outside, the fill counted it as up to 0.47 solid, and
  the check passed the design (compliance 8.77 N·mm against 25.7 on the
  density model). Generated shapes are now reinitialized to a signed
  distance (theory (11.1b)); the same check reads 3.85e4 N·mm and 332 MPa.
  Every voxel shape check also tests the **load path** (elements at least
  5% full must join each loaded node to a support) and fails a round
  that drops a load. Next to the surface the distance is capped at the
  nearest crossing interpolated between samples; without the cap, the
  ridge of a thin member (no gradient) came out several times as thick
  (0.62 mm became 3.54 mm), and the generative bracket came out at 105 g.
  **Results move**, through the correction rounds more than the shapes
  (on the same density, mass and stiffness change by under 2%):
  * generative bracket: 74.9 → 69.8 g at 1 mm, 122 MPa (was 124), tip
    0.308 mm (was 0.284), four check rounds instead of two;
  * `--goal stiffness`: 0.241 → 0.242 mm, 100 → 99.4 g;
  * motor mount, four cases: 158 → 185 g, returned from round 0. Its
    torque peak beside the rear bolt bosses, which the density model does
    not see, failed all three corrections (151 to 178 MPa at 2 mm);
  * motor mount, vertical case only: 149 → 150 g; still fails the
    lateral (0.255 mm) and torque (267 MPa) cases.
* **`jig.validate` refuses supports that leave the part free**, naming
  the motion as the voxel model does, instead of failing in PARDISO. It
  holds **loose pieces** of a generated shape (islands that touch no
  support) still and reports them; a loose piece that carries a load is
  refused.
* **fTetWild's mesh differs from run to run**, so the body-fitted beam
  numbers are now ranges over 15 meshes. The four-point test had held x on
  a strip no node need lie on, and failed in 1 of 30 runs (a free turn)
  or read 1.4–1.7% stiff in 2 of 30 (a clamped end). It now holds x by a
  soft spring at midspan.
* **Run events 1.5:** a `validation` event carries the body-fitted check's
  responses and its mesh's surface (vertices, triangles, nodal von Mises),
  the first surface mesh in the schema. Sections after `check` in
  docs/icd.md are renumbered. **1.6:** `check` gains `unsupported_loads`
  (and `feasible` requires a load path); the result gains
  `validation_failure`, announced by a warning `note`.
* **CalculiX is now a dependency of the tests.** The 10-node element
  matches CalculiX 2.24's C3D10 to its 7 printed digits.
  `uv run jig-install-calculix` installs CalculiX from conda-forge through
  a pinned micromamba, and needs no conda. The first test that needs `ccx`
  runs it.
* **New dependency:** pytetwild (fTetWild, MPL-2.0).
* **Departures from the sources, labelled.** The theory manual and the
  docstrings now say where five methods depart from their sources and why
  each is kept: `surface-nets` is naive surface nets, Gibson's method
  without its constrained relaxation (the name stays); optimality
  criteria's floor `max(z, 1e-3)` and bisection on the linearized
  constraint (top88's own when the constraint is linear); GCMMA's relative
  acceptance test; the continuation schedule (beta doubled, move limit
  proportional to 4/beta), which is jig's choice; and the smoothed fill
  (5.2), adapted from the finite cell method's sharp indicator. Wording
  only: no result moves. Theory manual §5.2, §9.5, §10.3, §10.4, §11.1,
  §13.4.

## 0.3.0 (2026-12-07)

Since v0.2 (`e54bafa`, 2026-12-04): 42 commits. jig can now model how a
part is fastened (bolts with their own stiffness and preload, heat-set
inserts, springs) and limit what its fixings carry. Parts can be printed,
anisotropic materials, judged by a failure index. Designs can be checked
under several load cases at once. A bracket evaluation is 7 times
faster on PARDISO, and repeatable bit for bit. Every run streams events that a
viewer, a recorder and a sweep can follow.

Every result below is from the shape check (the generated or optimized
shape re-analysed on a finer grid), not from the density model, unless it
says otherwise.

### Upgrading from 0.2

These changes can break code or change results written for 0.2:

* **The package is now `jig`**, not `formwork`: `import jig`, and
  `pip install jig`. The code behaves the same.
* **`backend` defaults to `"auto"`**, not `"numpy"`, in `evaluate`,
  `analysis`, `optimize`, `verify` and `generate`. `auto` is `numpy` when
  PARDISO is installed, `jax-cg` when only JAX is, and `numpy` with SuperLU
  otherwise; `$JIG_BACKEND` overrides it. Pass `backend="numpy"` to keep
  0.2's behaviour on a machine without PARDISO.
* **Supports that leave a part free to move are refused** with a
  `ModelError` that names the free motion ("free to slide along y").
  0.2 solved such models with SuperLU and returned wrong numbers. A
  40 × 10 × 4 mm plate held in z at one end read 51.4 MPa, against
  216 MPa fully held.
* **Errors have types.** `jig.ModelError` (a `ValueError`) is bad input
  and `jig.SolverError` (a `LinAlgError`) a solver failure; both derive
  from `jig.JigError`. Declarations check their values when built.
  `from_dict` raises `ModelError` for an unknown node type or field,
  where 0.2 raised `KeyError` or `TypeError`.
* **New core dependencies:** PyVista (imported only by the viewer) and
  threadpoolctl. The `view` extra is gone.
* **Examples moved** to `examples/<name>/<name>.py`, each with a README.
  They write to `out/` beside themselves, and outputs are no longer
  committed.
* **Generated shapes are cut to the domain box.** A mating face on a
  domain wall now comes out flat, where 0.2 let the surface bulge up to
  half a voxel past it. The analysis never counted that material, so no
  result moves, but exported meshes differ.
* **NumPy's OpenBLAS runs on one thread** inside `optimize`, `generate`,
  `verify` and `Study.evaluate`, and is restored afterwards. Results
  changed in their last bits with the core count otherwise.
* **Interface responses for one load case carry it in their label**
  (`pull_out[ins][a]`), so one per case no longer collide.

### Fasteners and joints

* **`Fastener`** sizes a `BoltHole`: ISO 4762 socket, ISO 7380 button,
  ISO 10642 countersunk or ISO 4017 hex head, an optional ISO 7089 washer,
  and the tool's diameter and reach. The boss is at least `seat` (1 mm)
  wider than what bears on it, washer included. A countersunk head is cut
  as a 90° cone flush with the seat, and a hex head's path clears a drive
  socket. `size="M6"` alone is a socket-head screw, with the same
  geometry as 0.2.
* **Bolts as springs.** `BoltHole(stiffness=, preload=)` models the bolt
  as a spring under its head, the face held against the wall.
  `tension()` and `clamp()` are the bolt's tension and the face's
  remaining clamp force, preload included. `Fastener` gives
  `axial_stiffness(grip)` (VDI 2230; 273 kN/mm for an M6 over 8 mm),
  `stress_area` and `proof_load(grade)` (ISO 898-1, 11.7 kN for M6 8.8).
  On a test block pulled off the wall, tension minus clamp equals the pull
  to 1e-9, and the bolt takes Φ = 0.059 of it.
* **Heat-set inserts.** `HeatSetInsert` cuts the pilot hole, puts the
  brass insert in it, and either holds the part at its screw or carries a
  force and moment in through it. `preload` adds the screw's tension.
  `pull_out()` and `torque_out()` are the responses to limit against the
  insert's rating.
* **Inclusions.** `Study(inclusions=[Inclusion(name, shape, material)])`
  bonds bodies of a stiffer material into the part, left out of its mass
  and stress (theory §5.5). A plastic bar with a brass segment matches the
  closed form within 4% at 2 mm and 0.5% at 1 mm. `jig.materials` gains
  `BRASS_C36000`.
* **Reactions.** `ReactionForce(region, direction)` and
  `ReactionMoment(region, direction, about=)` read what the supports in a
  region carry, with exact gradients (theory §7.5).
* **Springs.** `Spring(region, stiffness)` holds a region on springs of a
  total stiffness in N/mm along each axis. A part on soft springs sinks by
  the closed form to 1e-5, and a cantilever propped on a tip spring shares
  its load as predicted to 4e-8.
* **Generative bracket `--mount`:** `clamped` (default), `bolts` or
  `inserts` (PLA). With bolts it is 71 g (clamped: 75 g), the upper bolt
  at 6.13 kN of 7.78 kN allowed and its clamp at 3.77 kN of at least
  1 kN. In PLA with inserts it is 27 g (clamped: 33 g), with 191 N pull-out
  of 1000 N allowed. No fixing limit binds on this bracket.

### Loads and responses

* **Load cases.** Loads and responses take `case=`. One factorization
  serves every case. `Compliance` sums them, a stress limit covers the
  worst, and a `Displacement` names its case. Three cases cost 1.44 s
  against 1.37 s for one (generative bracket, 2.5 mm).
* **Remote loads.** `RemoteLoad` applies a force and moment at a point off
  the part, spread over a region as Nastran's RBE3 does.
  `LoadPad(about=, moment=)` uses it, and `Displacement(point=)` reads the
  motion of a point, rotation included.
* **Motor mount example:** a 10 kg servo under four cases. Designed for all
  four it is 158 g and meets every limit. Designed for the vertical case
  alone it is 149 g and fails two: lateral motion is 2.7 times its limit
  and torque stress 2.2 times.

### Materials

* **Printed (orthotropic) materials.** `OrthotropicMaterial` takes nine
  elastic constants and six strengths, and `oriented(raster, build)`
  places them for an FFF print.
* **`MaxFailureIndex`** limits stress against strength in each
  direction, with an optional compressive strength (Tsai-Wu). For an
  isotropic material it equals von Mises over yield. A four-point beam
  reads within 1.9% at 1.25 mm.
* `PLA_FFF_UNIDIRECTIONAL` is **provisional**. Its values come from
  secondary sources until checked against Song et al. (2017).
* **Generative bracket `--material pla`:** 33 g at failure index 0.500
  (limit 0.667) and 0.589 mm deflection.

### Optimization and generation

* **`optimize` checks its optimum on a finer grid** (`check_voxel`),
  re-aims any limit the shape reads over, and returns the best design that
  passed, as `generate` already did. The parametric bracket, with an 8 mm
  blend, is 115 g at 131 MPa and 0.392 mm on the 1 mm check.
* **Pluggable optimizers for `generate`:** `"mma"` (default), `"gcmma"`
  (Svanberg's globally convergent MMA) and `"oc"` (optimality criteria,
  for least compliance under one volume or mass limit).
  `benchmarks/optimizers.py` compares them. GCMMA's bracket was 15%
  lighter at 3 to 5 times the analyses, but on the stress cantilever only
  MMA's design passed, so MMA stays the default.
* **`jig.sweep`** (and `jig-run --sweep NAME=V1,V2`) runs a part at every
  combination of settings, one process per point. Points are cached and
  judged on their shape check.
* **Experimental shape stage**: `generate(shape_stage=True)` or
  `jig.refine(result)` optimizes a smooth B-spline surface with the shape
  model. It is off by default and **not yet usable**: its results can be
  wrong (README and `docs/design/shape-stage.md`).

### Solver and speed

* **PARDISO** (the `pardiso` extra, x86-64) replaces SuperLU as the
  default sparse solver. A bracket evaluation with gradients at 2.5 mm
  takes 1.7 s (0.2: 12 s). Without PARDISO, SuperLU with a nested
  dissection ordering takes 4.8 s.
* **Repeatable to the bit** on any number of threads, in double and single
  precision (not out of core). Before, two runs of the same code had given
  generative brackets reading 130.0 and 124.6 MPa on a 2 mm check.
* **All adjoints in one solve.** Adjoint solves are batched into one solver
  call, and runs without gradients solve none. The generative bracket's
  run dropped from 13 to 6 min.
* **Finer grids fit in memory.** PARDISO steps down to a single-precision
  factor, then out of core, when the double one would not fit 60% of
  memory. The bracket's 0.7 mm check (1.8M unknowns) now runs in 6 min on
  a 32 GB machine. Shape checks start in single precision: 55 s instead of
  85 s for the bracket at 1 mm.

### Run events, viewer and tools

* **Run events.** `optimize` and `generate` report every step to
  `on_event` listeners, and `Recorder` writes them to disk. The
  `jig.events` schema is at 1.4, specified in `docs/icd.md`.
* **`jig-view`** follows a recorded run live in 3D: design, latest shape
  check, and constraints per iteration.
* **`jig-run`** runs a `part.json`, a `study.json` or a script, records it,
  and with `--view` watches it.
* `realize(method=)` adds surface nets, dual contouring and marching-cubes
  variants, and `mesh_topology()` checks a mesh is closed and manifold.
  Marching cubes stays the default, because dual contouring leaves
  non-manifold edges.

### Documentation, tests and CI

* The theory manual covers every new model, with its derivation,
  verification (§13.1), known limits (§13.2) and open problems (§13.3).
* Design notes in `docs/design/` cover the shape stage, a body-fitted
  check and generating at 1 mm.
* 417 tests: 416 pass and 1 is skipped, because it opens a window.
  `scripts/test_report.py` writes a local report.
* GitHub Actions runs the smoke tests on `dev` and on pull requests, and
  the full suite with coverage and a wheel build on `main`.

### Known limitations

* **Bolt-boss stress doesn't converge.** The generative bracket's peak
  stress sits where generated material meets a bolt boss, and it climbs
  as the check grid refines. The blend there is half a voxel wide, so it
  shrinks with the grid. A fillet of fixed size is on the roadmap (item 6,
  theory P8).
* **Joints are linear.** Springs pull as well as they push, and a bolted
  face is glued to the wall, so a joint is right only while `clamp()`
  stays positive. The preload's squeeze of the boss is not analysed.
* **The density model reads stress low** against the shape, so `generate`
  needs check rounds to correct it.
* **The shape stage is experimental** and can return wrong results.
* **PARDISO out of core crashed once.** In one of nine full test runs on
  Windows, `test_new_supports_rebuild_the_pattern[pardiso:ooc]` stopped
  with an access violation inside MKL's numeric factorization. It passed
  in the other eight, and in 15 runs of `tests/test_sparse.py` alone. The
  cause is not found. Out of core is used only when a single-precision
  factor would not fit in memory, or when `JIG_PARDISO_MODE=ooc` is set.
