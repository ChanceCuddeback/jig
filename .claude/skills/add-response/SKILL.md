---
name: add-response
description: Checklist for adding a new physical response (objective or constraint quantity, e.g. reaction force, strain energy in a region, buckling-free proxy) to jig, so it works on every backend, is differentiated correctly, tested, and documented. Use whenever a new Response subclass, or a new way of computing an existing one, is added.
---

# Add a response

A response is a declaration in `responses.py` plus one implementation per
backend. Nothing else in jig changes. Do every step; a response that
works on one backend or is untested is not done.

## 1. Declare it (`src/jig/responses.py`)

* A `@dataclass(eq=False)` subclass of `Response` with a default `name`
  (results are keyed by label, and labels must be unique per study).
* Only declarative data: regions, directions, exponents. **No solver state**:
  anything the optimizer adjusts (like a stress scale) lives on the
  `Analysis`, so optimizing never mutates the user's study.
* Removing or renaming a field later: list the old name in `_legacy_fields`
  so saved studies still load.
* Export it from `src/jig/__init__.py`.

## 2. NumPy implementation (`backends/numpy_backend.py`)

Register with `@NumpyBackend.implements(MyResponse)`. The function gets the
analysis after the solve and returns `(value, {field: dR/dfield}, peak or None)`:

* fields: `"vol"` (Ne,), `"scale"` (Ne, Q), `"ws"` (Ne, S) — see the module
  docstring and `docs/theory.md` §5.3. Return partials only for the fields
  the response depends on; the backend chains them to the design (shape
  parameters or densities).
* Dependence on `u`: return
  `{"scale": an.adjoint_term(dR_du, u, explicit=dR_dscale_explicit)}`
  (theory §7.4), with `dR_du` and `u` one row per load case the response
  reads. Do not solve the adjoint yourself: the backend solves every
  response's adjoints in one call after all have run (many right-hand
  sides at once cost several times less each), and none when no gradients
  are asked for.
* Extensive quantities (mass, volume, compliance) multiply by
  `an.sym_factor`; regional means must count the mirror image (see
  `Discretization.mean_displacement_vector`).
* It must work for both models (`an.model.kind` is `"shape"` or `"density"`)
  or raise a clear error for the one it cannot support.

## 3. JAX implementation (`backends/jax_backend.py`)

Mirror the NumPy math in `_respond`; JAX differentiates it. Values and
gradients must match NumPy to solver tolerance.

## 4. Tests

* `tests/test_study.py`: add it to the finite-difference gradient test
  (central differences at a *generic* design point, `value + 0.0137 * range`,
  never round numbers; see the `physics-change` skill).
* `tests/test_backends.py`: JAX matches NumPy, values and gradients.
* `tests/test_generative.py`: if `generate` can use it, a density-gradient
  finite-difference case.
* If it has a closed-form reference, a case in `tests/test_validation.py`
  (aligned and cut geometry).
* Serialization: a study using it round-trips through JSON.

## 5. Document it

* `docs/theory.md`: a subsection in §7 (definition, sensitivity, equation
  number), its symbols in §1 and §14 (follow the `theory-manual` skill).
* README: the "Adding a response" snippet if the pattern changed, and any
  limits of the response under "Accuracy and limits".

Run `uv run pytest -q` before calling it done.
