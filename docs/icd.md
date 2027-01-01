# Run events: interface control document

**Schema:** `jig.events` version **1.9**
**Reference implementation:** [`src/jig/events.py`](../src/jig/events.py) and [`src/jig/recorder.py`](../src/jig/recorder.py)
**Conformance tests:** [`tests/test_events.py`](../tests/test_events.py)

This document specifies what jig's optimization drivers report while they run,
and the two encodings that carry those reports out of the process. Use it to
build anything that watches a run: a viewer, a dashboard, a job service, or a
web client. "MUST", "SHOULD" and "MAY" carry their RFC 2119 meanings.

## 1. Scope

In scope:

* the **events** that `jig.optimize` (parametric), `jig.generate`
  (generative) and `jig.refine` (its shape stage, 1.4) emit, and the data
  each carries (§4);
* the **grids and fields** those events reference (§5, §6);
* two **encodings**: a self-contained binary message, for sockets and queues
  (§7.2), and a run directory on disk (§7.3);
* the **contract** between a driver and the listeners it calls (§8, §9), and
  how the schema may change (§10).

Out of scope for 1.9: surface meshes of evaluations and voxel checks (the
body-fitted check's surface is in scope, §4.7), an HTTP or websocket API,
and authentication. §11 describes how those are meant to sit on top of this
interface.

## 2. Architecture

```
  optimize / generate                       (the drivers: physics and optimizers)
        |
        |  Emitter: numbers events, copies arrays, calls listeners in order
        v
  listeners  ---------------------------------------------------------------
    ConsoleListener      prints progress (what verbose=True adds)
    Recorder(root)       writes <root>/<run id>/  (run.json, events.jsonl, arrays.bin)
    any callable         e.g. encode(event) -> websocket / queue
        |
        v
  consumers in other processes
    RunReader(path).follow()   tails a run directory while it is written
    decode(message)            reads one binary message
```

The design keeps three boundaries:

1. **The drivers know nothing about consumers.** They describe what happened
   in a fixed vocabulary. The core needs only NumPy, SciPy and Numba.
2. **Events are data, not objects.** Every event is a JSON header plus
   optional typed arrays. A client in any language can read it without
   importing jig.
3. **Transport is separate from content.** The binary message and the run
   directory carry the same header; only where the array bytes live differs.

## 3. Conventions

* **Units:** mm, N, MPa, kg, s, and (1.7) °C and W. Each response's unit is declared once, in
  `run.started` (`responses[].unit`).
* **Labels:** responses are keyed by label, the same keys as
  `Evaluation.responses` and the result's `history`. Labels are unique within
  a run.
* **Numbers:** headers are strict JSON. A value that is not a finite number
  (NaN, ±∞) is sent as `null`.
* **Indices** (evaluation `index`, `round`, check `round`) count from 0.
* **Times:** `t` is seconds since the run's emitter was created, from a
  monotonic clock. Wall-clock times are ISO 8601 in UTC
  (`started_at`, `finished_at`).

## 4. Events

### 4.1 Envelope

Every event has these fields:

| Field | Type | Meaning |
|---|---|---|
| `type` | string | One of the types in §4.2–§4.9. |
| `run` | string | Run id: the `run_id` argument of the driver, or a random 32-character hex id. |
| `seq` | integer | Position in the run's stream: 0, 1, 2, … with no gaps. |
| `t` | number | Seconds since the start of the run. Never decreases. |
| `data` | object | The type's fields, below. |
| `arrays` | object | Name → array. In memory, NumPy arrays; on the wire, array references (§6). Empty for most types. |

A field marked *opt.* below may be absent; every other field MUST be present.

### 4.2 `run.started`

Always the first event. It describes the problem completely enough to
reproduce it.

| Field | Type | Meaning |
|---|---|---|
| `schema` | string | `"jig.events"` |
| `version` | string | Schema version, `"1.9"` |
| `kind` | string | `"optimize"`, `"generate"` or (1.4) `"refine"` |
| `jig` | string | jig version that produced the run |
| `started_at` | string | Wall-clock start, ISO 8601 UTC |
| `name` | string | The study's or part's `name` |
| `backend` | string | Analysis backend, e.g. `"numpy"` |
| `settings` | object | The driver's keyword arguments (`rounds`, `maxiter`, … and (1.3) `check_voxel`, `check_rounds`, `check_tol` for `optimize`; `maxiter`, `beta_max`, `check_voxel`, … for `generate`), with defaults resolved. `generate` (1.1): `optimizer` is `{name, …options}`, e.g. `{"name": "mma", "move": 0.05, …}`; `move` repeats the optimizer's move limit, or is null if it has none. `generate` with its shape stage (1.4): `shape_stage` is `{iters, voxel, spacing}`, `null` where the default applies. `generate` (1.5): `validate`, the body-fitted check's element size in mm, or `null` without one; (1.6) it is on by default, and then `validate` is `null` and `validate_auto` is `true`: the size is chosen when the check runs, from the design (the `validation` event's `size`). `refine` (1.4): `iters`, `voxel`, `spacing`, `check_voxel`, …; (1.10) `min_thickness`, mm, `null` where the default applies |
| `definition` | object | `Study.to_dict()` or `Part.to_dict()`: `jig.from_dict` rebuilds it |
| `objective` | object | `{label, sense: "min" \| "max", unit}` |
| `constraints` | array | The constraints as written: `{label, sense: "<=" \| ">=", limit, unit}` |
| `responses` | array | Every response evaluated: `{label, kind, unit, internal, field}`. `internal` is true for the regional stress constraints that `generate` adds; reports leave those out. `field`, *opt.* (1.9): the field (§5.3) whose largest value the response is, so that its limit applies to that field; absent for a response that is no such peak, or reads only a region |
| `design` | object | `optimize`: `{params: [{name, lo, hi, unit, initial}]}`. `generate`: `{n_design, filter_radius, internal: [labels]}`. `refine` (1.4): `{spacing, internal: [labels]}`, `spacing` null for the default |

### 4.3 `grid`

Declares a voxel grid that later events reference by `id` (§5). Each grid is
declared once per run, before its first use.

| Field | Type | Meaning |
|---|---|---|
| `id` | string | `"analysis"` for the optimization grid; `"check@<h>"` (e.g. `"check@2"`) for a shape-check grid; `"shape"` for the shape stage's grid (1.4) |
| `role` | string | `"analysis"`, `"check"` or (1.4) `"shape"` |
| `shape` | [int, int, int] | Elements along x, y, z: `[nx, ny, nz]` |
| `origin` | [number ×3] | Minimum corner, mm |
| `h` | number | Element edge length, mm |
| `mirror` | string or null | Symmetry axis (`"y"`) if the grid holds half the part (§5.2) |

Arrays: for `generate`'s analysis grid, `state` (`|u1`, one per element):
0 = design variable, 1 = fixed solid (an interface), 2 = fixed void (bores,
keep-outs, outside the envelope).

### 4.4 `round.started`

Starts a round. In `optimize`, a round is one SLSQP run after the stress
aggregates are recalibrated; a pass is `rounds` of them. With `check_voxel`
(1.3), each check *k* that re-aims a target starts another pass, so rounds
*k*·`rounds` … carry on the numbering. In `generate`, round 0 is the main run
and round *k* > 0 is the refinement after shape check *k* − 1 re-aimed the
targets. The shape stage (1.4) numbers its rounds afresh from 0 and marks
them with `stage`: in `generate` with `shape_stage`, the density stage runs
its rounds (up to 1.17 one, without a check), then the shape stage's follow.

| Field | Type | Meaning |
|---|---|---|
| `round` | integer | Round index |
| `rounds` | integer, *opt.* | `optimize`: number of rounds in a pass |
| `targets` | object, *opt.* | `generate`, and `optimize` with `check_voxel` (1.3): label → the limit the analysis grid aims at in this round (the density model in `generate`; [theory §12](theory.md)). If a response has several limits, the target of the last of them in `constraints` |
| `retargeted` | [string], *opt.* | With `targets`: labels whose target changed for this round; `[]` when none did |
| `body_fitted` | object, *opt.* | (1.13) In `generate`, when the body-fitted check of the shape before is what re-aimed the targets: label → what that check read, for each constraint. Such a round is followed by a `check`, and by no `validation` of its own |
| `stage` | string, *opt.* | `"shape"` for a round of the shape stage (1.4); absent otherwise |

### 4.5 `evaluation`

One analysis of a design the optimizer asked for. Evaluations correspond
one-to-one with the result's `history`: event `index` *i* is `history[i]`.
In `optimize` these are function evaluations, line-search steps included.
In `generate` each is one optimizer step (one MMA iteration by default);
analyses the optimizer makes inside a step are counted in `optimizer.probes`,
not emitted. In the shape stage (1.4) each is one MMA step on the spline's
coefficients, analysed on the `"shape"` grid.

| Field | Type | Meaning |
|---|---|---|
| `index` | integer | Position in `history` |
| `round` | integer | Round it belongs to |
| `grid` | string | Grid of its arrays (`"analysis"`) |
| `responses` | object | label → value, every response including internal ones |
| `values` | object, *opt.* | `optimize`: parameter name → value (mm, or the param's unit) |
| `beta` | number, *opt.* | `generate`: projection sharpness β |
| `change` | number, *opt.* | `generate`: largest change of a design variable in this step; in the shape stage, of a spline coefficient, in mm |
| `grey` | number, *opt.* | `generate`: mean 4ρ(1 − ρ) over design voxels; 0 is crisp |
| `optimizer` | object, *opt.* | `generate` (1.1): the optimizer's state after this step (`Optimizer.info()`; MMA: `{move}`) plus `probes`, the extra analyses it made within the step (0 for MMA) |
| `stage` | string, *opt.* | `"shape"` for the shape stage (1.4), which has no `beta` or `grey`; absent for the density stage and `optimize` |
| `warnings` | array of strings, *opt.* | `optimize` (1.8): where this design left the range a model is valid in, one sentence for people each, such as a Reynolds number outside a correlation's or (1.9) a shape that reaches past the analysed domain. Absent when there are none |

Arrays: the fields `rho` and those of the study's physics, such as
`von_mises` (§5.3).

### 4.6 `check`

One re-analysis of the design on a finer grid. These numbers, not the
optimization grid's, are what the design is judged on, unless the run ends
with a body-fitted check (`validation`, §4.7). `generate` checks the
generated **shape**; `optimize` (1.3, with `check_voxel`) checks the
parametric design at its current values.

| Field | Type | Meaning |
|---|---|---|
| `round` | integer | Check index. In `generate`, check *k* ends round *k*; in `optimize`, it ends pass *k* (§4.4); in the shape stage, its round *k* |
| `iterations` | integer | Evaluations so far |
| `voxel` | number | Check grid's element size, mm |
| `grid` | string | Check grid id |
| `level` | number, *opt.* | `generate`: filtered-density level the shape was cut at |
| `values` | object, *opt.* | `optimize` (1.3): parameter name → value of the design checked |
| `targets` | object | label → target the analysis grid aimed at in this round, as in `round.started` (§4.4) |
| `model` | object | label → the analysis grid's value for each constraint (the density model's in `generate`) |
| `shape` | object | label → the design's value on the check grid, for every response |
| `feasible` | boolean | Every constraint met on the check grid within `check_tol` (a fraction of the limit's magnitude, or for a limit of 0 an amount in the response's unit) and (1.6) every load carried to a support, and (1.7) every heat source to a heat sink |
| `error` | object, *opt.* | (1.17) label → how far each constraint's value on the check grid may be off, in its unit, from a second analysis with voxels twice as large ([theory §12.2](theory.md)). A label is missing where that cannot be told. Consumers SHOULD show it beside the value. (1.17) `feasible` holds each constraint to its value moved by this towards the limit |
| `pieces` | integer, *opt.* | (1.18) How many pieces of the part something holds, read on the check's sub-cell samples; `feasible` is false above 1. Absent without elasticity |
| `loose_volume` | number, *opt.* | (1.18) mm³ in pieces that nothing holds |
| `apart` | array of strings, *opt.* | (1.18) `generate`: the interfaces on a piece other than the largest |
| `necks` | object, *opt.* | (1.20) `generate`: interface → mm, the most that the neck it hangs by can be wide, for those under one voxel of the check; `feasible` is then false, since the check cannot tell the stress there. Absent where there are none |
| `buckling` | object, *opt.* | (1.18) As `validation`'s (§4.7), `{min, factors, not_checked?}`, with `error`: load case → how much less its factor may be; `feasible` counts it |
| `unsupported_loads` | integer, *opt.* | (1.6) Loaded nodes that reach no support through material (elements at least 5% full); `feasible` is false when it is above 0. (1.7) Counts the sources of every physics that names its sinks, such as heated nodes cut off from every heat sink. Present in `generate` and `refine` checks |
| `stage` | string, *opt.* | `"shape"` for a check of the shape stage's spline shape (1.4), which has no `level` |
| `warnings` | array of strings, *opt.* | (1.8) As for `evaluation` (§4.5). `feasible` does not depend on them, so consumers SHOULD show them beside it |

Arrays: `rho` and the physics' fields on the check grid (§5.3).

### 4.7 `validation`

(1.5) The body-fitted check: `generate(validate=...)` analyses the returned
shape once more, after its voxel check and its shape stage, on 10-node
tetrahedra that follow the shape's surface ([theory §11.3](theory.md)).
When a run has one, it is what the design is judged on, ahead of the
`check` events. At most one per run, after the last `check` and before
`run.finished`. (1.13) The run may have corrected earlier shapes by the same
check; what it read on those is in `round.started` (§4.4) and in the result's
`checks`. This event is always the returned shape's.

| Field | Type | Meaning |
|---|---|---|
| `iterations` | integer | Evaluations so far |
| `size` | number | Target element edge length, mm |
| `responses` | object | label → the shape's value on the tetrahedral mesh, for every response the check can compute (1.7: the others are in `not_checked`). Stress responses are the peak averaged nodal value |
| `unaveraged` | object | Stress response label → the peak of the elements' own nodal values, before averaging. The gap to `responses` shows whether the mesh resolves the stress |
| `not_checked` | object, *opt.* | (1.7) Response label → why this check has no value for it, such as a physics without a body-fitted model. Consumers MUST NOT show these as passed on this check |
| `feasible` | boolean | Every constraint met within `check_tol`. (1.7) A constraint in `not_checked` is judged on the last voxel check instead; without one, `feasible` is false. (1.12) Also false when a load case in `buckling` has a factor below 1 or below `min` (within `check_tol`), or was not checked |
| `buckling` | object, *opt.* | (1.12) With elasticity: `{factors, min, not_checked}`. `factors`: load case (`""` for the only one) → the factor on the case's whole stress at which the part buckles; `null`: no mode below 1000. `min`: the least factor asked for, at least 1. `not_checked`, *opt.*: load case → why it has no factor; consumers MUST NOT show it as passed |
| `mesh` | object | `{size, surface_resolution, elements, nodes, unknowns, surface_error_max, surface_error_mean, symmetry_reaction, loose_pieces, loose_volume, solver}`: lengths in mm, `symmetry_reaction` in N, `loose_volume` in mm³. `loose_pieces` counts pieces of the part that touch no support; the check holds them still. (1.14) `pieces` counts those that do touch one: above 1 the shape is no single part, and `feasible` is false |
| `seconds` | number | Time the check took |

Arrays: the surface of the analysed mesh, for drawing. It is the whole part,
even with `symmetry` (no mirror, §5.2), and references no grid.

| Name | dtype | Shape | Meaning |
|---|---|---|---|
| `vertices` | `<f8` | (n, 3) | Mesh nodes on the surface, mm |
| `triangles` | `<u4` | (m, 3) | Indices into `vertices`, wound so the normal points out of the part. Each curved face of the mesh is four triangles through its midside nodes |
| `von_mises` | `<f8` | (n,) | Averaged nodal von Mises stress at each vertex, MPa; the largest over the load cases. NaN (as a float) at vertices only an inclusion holds. (1.7) Absent if the study has no elasticity |
| `failure_index` | `<f8` | (n,) | (1.9) With a `MaxFailureIndex` in the study: the failure index of the averaged nodal stress at each vertex, over the strength left at its temperature; the largest over the load cases. NaN at vertices only an inclusion holds |
| `temperature` | `<f8` | (n,) | (1.7) With heat conduction: temperature at each vertex, °C; the largest over the load cases. NaN at vertices only an inclusion holds |

### 4.8 `note`

A message for people, with no fixed meaning to programs.

| Field | Type | Meaning |
|---|---|---|
| `text` | string | The message |
| `level` | string, *opt.* | `"info"` or `"warning"` |

(1.6) `generate` emits a `"warning"` note when the body-fitted check
refuses its shape because a load reaches no support; there is then no
`validation` event, and the result has `validation_failure`. Consumers
MUST accept notes of any text.

### 4.9 `run.finished`

Always the last event, sent exactly once, including when the run fails or is
cancelled.

| Field | Type | Meaning |
|---|---|---|
| `status` | string | `"converged"`, `"stopped"` (iteration limit), `"failed"` (an exception) or `"cancelled"` (§9.3) |
| `message` | string | The optimizer's message, or the error |
| `seconds` | number | Run time |
| `grid` | string, *opt.* | Grid of the arrays; present when the run completed |
| `result` | object, *opt.* | `OptResult.to_dict()` or `GenerationResult.to_dict()` without `study`/`part` and `history` (those are already in `run.started` and the evaluations); present when the run completed. After a shape stage (1.4) it has `stage`: `{voxel, spacing, n_design, origin, coefficients, iterations, first, reinits, seconds}`, and (1.10) `min_thickness`, the thinnest member asked for in mm (0: no limit), with, unless 0, `thinnest`, the thinnest found (`null`: none thinner than asked), and `thick_enough`, whether that is within 10% of it. With a body-fitted check (1.5) it has `validation`: the `validation` event's data without `iterations`; (1.6) when that check refused the shape, `validation_failure` instead, the reason as a string. (1.8) Its `checks`, and an `optimize` result itself, have `warnings` where there are some (§4.5). (1.11) `not_modelled`: the ways the part can fail that no model looked at, e.g. `["buckling", "creep", "fatigue", "vibration"]`, whatever `feasible` says; empty for a study of heat alone. (1.12) Without `"buckling"` when a body-fitted check found every load case's factor. An `optimize` result's `feasible` is false for a study with a `min_buckling_factor` above 1, which nothing in that run checks. (1.12) `print_check`, present when the part's `Process` has a `build` direction: what overhangs on the returned shape, `{build, max_overhang, tolerance, area, plate_area, patches: [{area, center, steepest, reach, island}], islands, unsupportable: [{interfaces, area, center}]}`, with areas in mm², angles in degrees from the vertical, `center` and `reach` in mm, `patches` largest first, `islands` the number of places that start in mid-air, and `unsupportable` the required solids over required voids. No `feasible` counts it |

Arrays, when the run completed: `rho` and the physics' fields (§5.3) of the final design on
the grid named by `grid`: the analysis grid, or after a shape stage (1.4)
the `"shape"` grid.

## 5. Grids and fields

### 5.1 Element order

A grid has `nx × ny × nz` cubic elements of edge `h`. Element (i, j, k) spans
`origin + h·[i, j, k]` to `origin + h·[i+1, j+1, k+1]`, and its index is

    e = i + nx · (j + ny · k)

so x varies fastest. A field is a 1-D array of length `nx·ny·nz` in this
order. As a 3-D array it is `values.reshape((nx, ny, nz), order="F")` in
NumPy, or equally `values.reshape((nz, ny, nx))` in C order
(`jig.events.as_volume`, `element_centers`).

### 5.2 Mirror symmetry

If `mirror` is `"y"`, the grid covers only the half of the part with
y ≥ `origin[1]`. The whole part is that half plus its reflection in the
plane y = `origin[1]`. Responses in events are always for the whole part.

### 5.3 Fields

| Name | Unit | Analysis grid | Check grid |
|---|---|---|---|
| `rho` | – | `optimize`: fraction of the element inside the shape. `generate`: physical density ρ̄ after filter and projection. Shape stage (1.4): fraction of the element inside the spline shape | Fraction of the element inside the generated shape |
| `von_mises` | MPa | `optimize`: peak surface-recovered stress of the element. `generate`: element-centre stress for solid material, **not** scaled by density. Shape stage (1.4): as `optimize` | Peak surface-recovered stress of the element |
| `failure_index` | – | (1.9) The material's failure index of the same stress as `von_mises`, over the strength left at the element's temperature | As `von_mises` |
| `temperature` | °C | (1.7) Mean of the element's eight nodal temperatures | As on the analysis grid |

`rho` is always there. The other fields come from the study's physics (1.7):
`von_mises` from elasticity, `temperature` from heat conduction, and each is
absent when its physics is not part of the study, so a study of heat alone
has no `von_mises`. `failure_index` (1.9) is there when the study has a
`MaxFailureIndex` response. A user's own physics MAY add fields under names of its
own, one finite or NaN value per element; jig sends them as they are and
their unit and meaning are the plugin's to document. Consumers MUST ignore
the ones they do not know (§10), or MAY show them by name. A temperature in a void element is that of
the nearly insulating void, so viewers SHOULD show it, as `von_mises`, only
where `rho` ≥ 0.5.

Surface-recovered stress is 0 where an element cannot be read ([theory §8](theory.md)).
In `generate`, `von_mises` and `failure_index` in void elements are
meaningless, because the strain there is held only by the void stiffness. Viewers SHOULD show them only
where `rho` ≥ 0.5.

**Limits (1.9).** A viewer that colours a field against a limit SHOULD use the
lowest `<=` limit in `constraints` whose response names that field
(`run.started` `responses[].field`), and none if there is none. The unit is
not enough to tell: a pressure drop is in MPa too. The field also covers what
a response leaves out (`ignore_near_bcs`) and, for a limit on one load case,
the other cases, so a colour above the limit is a place to look at, and the
response's value is the verdict.

With several load cases ([theory §3.7](theory.md)), `von_mises` (1.7:
`temperature`, 1.9: `failure_index`) is the envelope (1.2): in each element, the largest value over all load cases. Its
unit and its meaning for a single load case are unchanged. Responses that
read one case carry the case in their label, e.g. `max_von_mises[side]`;
the run's load cases are in `run.started` `definition`.

## 6. Arrays

Each array is little-endian, C-contiguous, and has one of these dtypes
(NumPy `dtype.str`): `<f4`, `<f8`, `<i4`, `<i8`, `<u4`, `|u1`. Booleans are
sent as `|u1`. On the wire, an array is a reference:

```json
{"dtype": "<f4", "shape": [5184], "offset": 41472, "nbytes": 20736}
```

`offset` is a byte offset whose base depends on the encoding (§7.2, §7.3);
every offset is a multiple of 8.

In memory, `Event.arrays` holds read-only copies made at emit time, so a
listener MAY keep them after it returns.

## 7. Encodings

### 7.1 In process

A listener is called with an `Event`: `type`, `run`, `seq`, `t`, `data` and
`arrays`. `Event.header(refs)` gives the JSON form.

### 7.2 Binary message

`jig.events.encode(event)` gives one self-contained message, the unit to send
over a websocket (binary frame), a queue or a pipe. `decode` reverses it.

```
offset 0   "JIG1"                    4 bytes, magic and frame version
offset 4   header length n           u32, little-endian
offset 8   header                    n bytes, UTF-8 JSON: the envelope (§4.1)
           zero padding              to the next multiple of 8
           array section             each array's bytes, each padded to 8
```

Array offsets count from the start of the array section. The header is
compact JSON (no whitespace).

### 7.3 Run directory

`Recorder(root)` writes each run it hears to `<root>/<run id>/`:

| File | Content |
|---|---|
| `run.json` | Manifest: `schema`, `version`, `run`, `kind`, `name`, `jig`, `started_at`, `status`, `files`; when finished also `message`, `seconds`, `events` (count) and `finished_at`. `status` is `"running"` until `run.finished` is recorded. Rewritten whole by atomic rename, never in place. |
| `events.jsonl` | One header per line, in `seq` order, with array references (§6) |
| `arrays.bin` | The array bytes, appended; offsets count from the start of the file |

The writer follows this order so that a reader can tail the run safely: an
event's array bytes are written and flushed before its header line, and each
line ends with `\n`. A reader MUST ignore a last line without `\n` (it is
still being written) and MAY then read the arrays of every complete line.
`RunReader(path).follow()` does this.

Two recorder options thin a run without changing its stream:

* `fields_every=n` keeps the arrays of every n-th `evaluation` only. The
  event is still recorded, with `arrays: {}`.
* `float32=True` (the default) stores `<f8` arrays as `<f4`.

For scale: the generative example's analysis grid has 5,184 elements
(3.3 mm), so one evaluation's two fields take 41 kB as `<f4`, and a 300-
iteration run about 12 MB. Its 2 mm check grid has 24,000 elements.

## 8. Stream invariants

Every run's stream satisfies these; `tests/test_events.py` checks each one:

1. The first event is `run.started` and the last is `run.finished`. Each
   occurs exactly once.
2. `seq` runs 0, 1, 2, … without gaps, and `t` never decreases.
3. All events of a run carry the same `run`.
4. A `grid` event comes before any event whose `grid` field names it, and
   every array of that event has one value per element of that grid.
5. `evaluation` indices run 0, 1, 2, … and match the result's `history`.
   A `refine` run (1.4) continues its input's history: its indices start at
   the input's number of iterations, and the result's `history` holds both.
6. A run that raises still ends with `run.finished` (`"failed"` or
   `"cancelled"`), unless it raised before `run.started`, in which case
   there are no events at all.
7. Every header is strict JSON (§3).

## 9. Listener contract

### 9.1 Calling

* A listener is any callable taking one `Event`. Pass one or a list as
  `on_event=` to `optimize` or `generate`. `verbose=True` puts a
  `ConsoleListener` first.
* Listeners are called **synchronously**, on the driver's thread, in the
  order given, for every event. A slow listener slows the run. One that
  needs to do slow work (network I/O, rendering) SHOULD hand events to a
  queue and return.
* A listener MUST NOT modify `data`. Arrays are read-only.
* With no listeners (`verbose=False`, no `on_event`), the drivers build no
  events and copy no arrays.

### 9.2 Errors

An exception from a listener ends the run. The driver sends `run.finished`
with status `"failed"` to every listener, ignoring any errors they raise
while it does so, then re-raises the original exception to its caller. A
viewer that must never stop a run should catch its own errors.

### 9.3 Cancellation

A listener stops a run by raising `jig.CancelRun("reason")`. The driver sends
`run.finished` with status `"cancelled"` and the reason as `message`, then
re-raises `CancelRun`. A `KeyboardInterrupt` is reported the same way. A job
service cancels a run by having its listener raise `CancelRun` at the next
event once a cancel flag is set. Events come at least once per iteration, so
the run stops within one analysis.

## 10. Versioning

The schema version is `MAJOR.MINOR`.

* **Minor** changes add things: new event types, new optional fields, new
  array names, new `status` or `role` values. Consumers MUST ignore event
  types, fields and arrays they do not know, so they keep working.
* **Major** changes are anything else: removing or renaming a field, changing
  a type, unit or meaning, or changing an encoding. `RunReader` refuses a
  run directory whose major version differs from its own.
* The binary message's magic (`JIG1`) versions the framing only, separately
  from the schema.
* Producers MUST NOT emit a field this document does not specify; specify it
  first (a minor version), then emit it.

When the schema changes, update this document, `SCHEMA_VERSION` in
`events.py`, and `tests/test_events.py` in the same commit.

| Version | Change |
|---|---|
| 1.0 | First release. |
| 1.1 | `generate`'s optimizer is pluggable: `run.started` `settings.optimizer`, and the optional `evaluation` field `optimizer` (§4.5). |
| 1.2 | Load cases: with several, the `von_mises` field is the envelope over them (§5.3). Single-case runs are unchanged, so this defines the field for new input rather than changing it, and is minor. |
| 1.3 | `optimize` can check its design on a finer grid (`check_voxel`): it emits `check` events, with the new optional field `values`, and `round.started` carries `targets` and `retargeted` (§4.4, §4.6). `check`'s `level` is optional, present for `generate` as before. |
| 1.4 | The shape stage: the run kind `"refine"`, the grid role `"shape"`, the optional field `stage` on `round.started`, `evaluation` and `check`, and `stage` in the result. `generate(shape_stage=True)` emits the stage's events in its own stream (§4.4, §4.5, §4.6, §4.9). |
| 1.5 | The body-fitted check: the event type `validation`, with the tetrahedral mesh's surface as arrays (§4.7); `generate`'s setting `validate` (§4.2) and `validation` in the result (§4.9). Section numbers after §4.6 moved down by one. |
| 1.6 | The load path: `check`'s optional field `unsupported_loads`, and `feasible` false when a load reaches no support (§4.6); `validation_failure` in the result and a warning `note` when the body-fitted check refuses the shape (§4.8, §4.9). `generate`'s `validate` is on by default, with the setting `validate_auto` (§4.2). |
| 1.7 | Physics beyond elasticity: the field `temperature`, fields of a user's own physics, and `von_mises` only with elasticity (§5.3, §4.7). `validation`'s optional `not_checked`, and its `feasible` for those constraints (§4.7); `unsupported_loads` also counts heat sources (§4.6). Runs of elastic studies are unchanged, so this is minor. |
| 1.8 | Flow models with a range of validity: the optional field `warnings` on `evaluation` and `check` and in the result (§4.5, §4.6, §4.9). `validation`'s `not_checked` also names what its tetrahedra have no flow model for. |
| 1.9 | Which field a limit applies to: the optional `field` of an entry of `run.started` `responses` (§4.2, §5.3). The field `failure_index` (§4.7, §5.3). `warnings` also reports a shape that reaches past its domain (§4.5). |
| 1.10 | The shape stage's minimum member thickness: `refine`'s setting `min_thickness` (§4.2), and `min_thickness`, `thinnest` and `thick_enough` in the result's `stage` (§4.9). `definition`'s `Process` has `min_thickness`. |
| 1.11 | What a verdict leaves out: `not_modelled` in the result (§4.9). `warnings` also reports supports and forces the grid could not place on their region (§4.5). |
| 1.12 | Buckling: `validation`'s optional field `buckling`, and its `feasible` (§4.7); `not_modelled` without `"buckling"` where it was checked (§4.9). `definition`'s `Study` and `Part` have `min_buckling_factor`. `not_modelled` names `"creep"`. Printing: `print_check` in the result (§4.9). `definition`'s `Process` has `build` and `max_overhang`. |
| 1.13 | Correction by the body-fitted check: `generate`'s setting `validate_rounds` (§4.2), `body_fitted` on `round.started` (§4.4), and in an entry of the result's `checks` (label → value, or `null` if that check refused the shape because a load reaches no support). `chosen_round` of a run in which no round passed is the round closest to passing, not the last. |
| 1.14 | `pieces` in `validation`'s `mesh`, and its `feasible` false above 1 (§4.7). |
| 1.15 | Contact: `definition`'s `Study` and `Part` have `contacts`, its `Spring` has `preload` and `sleeve`, and its `BoltHole` has `contact`. |
| 1.16 | Contact between bodies: in `definition`, a `Contact`'s `against` can be a `Body`, and it has `of`; `Spring` has `anchor_on` and `anchor`, `BoltHole` has `through` and `nut`. A response read off a body has the label `body.label` and the kind `BodyResponse`. |
| 1.17 | `error` in `check` (§4.6) and in an entry of the result's `checks`, and `feasible` counts it. In `generate` with a least-mass or least-volume objective, the last rounds may move only the surface level: such a round has `round.started` with an empty `retargeted` and its `check`, and no `evaluation`. A round that was worse than an earlier one is undone, so a round's `targets` may start from any earlier round's. |
| 1.18 | `pieces`, `loose_volume`, `apart` and `buckling` in `check` (§4.6) and in the result's `checks`; `not_modelled` without `"buckling"` where a check read it. `generate` runs the shape stage by default where there is a `check_voxel`; its density stage then makes checks of its own first, which carry no `stage`. The result's `checks` are those of the stage its design is from: when that is the density stage's after all, the result has no `stage`, and `run.finished`'s `grid` is `"analysis"`. |
| 1.19 | Mounts: `generate` adds a constraint `share[<mount>]` (kind `MountShare`, no unit) for each required mount to `constraints`, `responses` and the `definition`'s; `definition`'s `BoltHole` and `HeatSetInsert` have `required`, its `Part` `mount_share`. Optional mounts that were left out are in the result's `dropped` (names, *opt.*) and a `note`, and not in the `definition`. A check's `feasible` is false when it has `apart`. |
| 1.20 | `necks` in `check` (§4.6) and in the result's `checks`. `generate`'s check is not `feasible` where an interface hangs by less than a voxel. |

## 11. Building on this interface (informative)

The intended path to a browser client, consistent with §1's scope:

* **Job service.** A web API accepts a `Study` or `Part` as JSON
  (`to_dict`), queues it, and runs `optimize` or `generate` in a worker
  process with `run_id=<job id>` and `on_event=[Recorder(runs), publish]`.
  `publish` sends `encode(event)` to a message channel. `CancelRun` carries
  cancel requests back into the worker.
* **Live updates.** The API relays the channel to subscribed websocket
  clients as binary frames. A client that connects late replays the run
  directory first, then switches to live frames.
* **Viewer.** The browser decodes frames (§7.2: a JSON header, then typed
  arrays readable directly as `Float32Array` views) and draws surfaces with
  WebGL. Schema 1.9 carries one surface mesh, the body-fitted check's
  (`validation`, §4.7: vertices, triangles and per-vertex stress). For
  evaluations and voxel checks, the planned addition is the same arrays on a
  `mesh` event as a minor version, extracted from `rho` at 0.5 for
  evaluations and from the shape's SDF for checks. A client can also contour
  `rho` itself.
* **Grids are declared once** so that a client can allocate its volume
  texture or contouring buffers at `grid` and stream only values afterwards.

A desktop consumer already exists: `jig-view` ([`src/jig/view.py`](../src/jig/view.py),
the `view` extra) follows a run directory with `RunReader.follow` and draws
it with PyVista. It applies §5 as a browser client would: it reflects
mirrored grids (§5.2), contours `rho` at 0.5, and colours the surface only
with stress from elements at or above a solid threshold (§5.3). It uses
only what this document specifies, through `RunReader` and the §5 helpers
in `events.py`, so it doubles as a check that the schema is enough to draw
a run.
