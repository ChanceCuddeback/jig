---
name: add-response
description: Checklist for adding a new physical response (objective or constraint quantity, e.g. reaction force, strain energy in a region, buckling-free proxy) to jig, so it works on every backend, is differentiated correctly, tested, and documented. Use whenever a new Response subclass, or a new way of computing an existing one, is added.
---

# Add a response

A response is a declaration in `responses.py` with one method, `evaluate`,
that computes it and its partials on every backend. Nothing else in jig
changes. Do every step; a response that works on one backend or is
untested is not done.

Only a response on the optimizers' hot path (stress, compliance,
displacement) gets a version per backend instead (steps 2b and 3). Start
with `evaluate`, and move to those only if a profile says so.

## 1. Declare it (`src/jig/responses.py`)

* A `@dataclass(eq=False)` subclass of `Response` with a default `name`
  (results are keyed by label, and labels must be unique per study).
* Only declarative data: regions, directions, exponents. **No solver state**:
  anything the optimizer adjusts (like a stress scale) lives on the
  `Analysis`, so optimizing never mutates the user's study.
* Removing or renaming a field later: list the old name in `_legacy_fields`
  so saved studies still load.
* `unit`; `reads`, the states it needs (`("displacement",)`,
  `("temperature",)`): a study without a physics that provides them is then
  refused with a clear message; `one_case = True` if it reads one load case;
  `aggregate = True` if it is a smooth estimate of a peak that the drivers
  should recalibrate; `peak_of = "<field>"` if it is the largest value of an
  element field, so the viewer colours that field up to its limit.
* Export it from `src/jig/__init__.py`.

## 2a. `evaluate(self, view)`

Returns `(value, {name: partial}, peak or None)` from a `ResponseView`
(`physics/base.py`), in NumPy. `name` is a material field (`"fill"`,
`"vol"`, `"ws"`) or a state, and the partial has that array's shape.
Examples: `MeanTemperature`, `MaxTemperature`.

* Return `dR/d(state)` and stop there. Do not solve an adjoint: the backend
  carries every response's state partials back through the physics in one
  call (theory §7.8), and solves none when no gradients are asked for.
* Use `view.cases(self)` for the load cases, `view.sym_factor` for extensive
  quantities, `view.discretization.mean_weights(region)` for regional means.
* Weight nodal quantities by `view.node_fill()`: void has states too.
* Read a *peak* at the stress samples (`Discretization.at_samples`), weighted
  by `view.fill`, as `MaxTemperature` does. Nodes just outside a loaded or
  heated surface carry on the gradient beyond it.

## 2b. NumPy implementation (`backends/numpy_backend.py`)

Register with `@NumpyBackend.implements(MyResponse)`. The function gets the
analysis after the solve and returns `(value, {name: partial}, peak or None)`:

* fields: `"vol"` (Ne,), `"scale"` (Ne, Q), `"ws"` (Ne, S) — see the module
  docstring and `docs/theory.md` §5.3. Return partials only for the fields
  the response depends on; the backend chains them to the design (shape
  parameters or densities).
* Dependence on a state: return its partial under the state's name, such
  as `{"displacement": an.state_rows("displacement", cases, dR_du)}` with
  `dR_du` one row per load case the response reads, beside any explicit
  partial such as `"scale"` (theory §7.4, §7.8). As in 2a, do not solve the
  adjoint yourself.
* Extensive quantities (mass, volume, compliance) multiply by
  `an.sym_factor`; regional means must count the mirror image (see
  `Discretization.mean_displacement_vector`).
* It must work for both models (`an.model.kind` is `"shape"` or `"density"`)
  or raise a clear error for the one it cannot support.

## 3. JAX implementation (`backends/jax_backend.py`)

Mirror the NumPy math in `_respond`; JAX differentiates it. Values and
gradients must match NumPy to solver tolerance.

## 4. The body-fitted check (`body_fitted.py`)

Register a reading on the tetrahedra with `@reads(MyResponse)` (a response
outside jig defines `check_body_fitted(self, mesh_model)`). Without one the
response is reported as `not_checked` and judged on the voxel check.

## 5. Tests

* `tests/test_study.py`: add it to the finite-difference gradient test
  (central differences at a *generic* design point, `value + 0.0137 * range`,
  never round numbers; see the `physics-change` skill).
* `tests/test_backends.py`: JAX matches NumPy, values and gradients.
* `tests/test_generative.py`: if `generate` can use it, a density-gradient
  finite-difference case.
* If it has a closed-form reference, a case in `tests/test_validation.py`
  (aligned and cut geometry).
* Serialization: a study using it round-trips through JSON.

## 6. Document it

* `docs/theory.md`: a subsection in §7 (definition, sensitivity, equation
  number), its symbols in §1 and §14 (follow the `theory-manual` skill).
* README: the "Adding a response" snippet if the pattern changed, and any
  limits of the response under "Accuracy and limits".

Run `uv run pytest -q` before calling it done.
