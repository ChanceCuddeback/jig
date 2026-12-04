---
name: physics-change
description: Guardrails for changing formwork's analysis — anything under src/formwork/physics/, the analysis backends, material models, stress measures, sensitivities, filters or projection. Covers validating against closed-form references, gradient checks that don't fool you, grid convergence, and a physics review checklist. Use before and after such a change, and when reviewing one.
---

# Changing the physics

Every number formwork reports rests on this layer. A change is done when it
is validated, its gradients are checked, and the documented accuracy still
holds (or the documents say what changed).

## Before you edit

1. Run the validation suite and keep the output as the baseline:
   `uv run pytest tests/test_validation.py -q` (≈1 min). For numbers, not
   just pass/fail, evaluate the cases directly
   (`tests/test_validation.py::four_point`, `plate_with_hole`) at h = 2.5 and
   1.25 mm, aligned and cut, and print the errors.
2. Note which tables quote those numbers: README "Analysis model" →
   "Validation", and `docs/theory.md` §13.1.

## While editing

* Keep the geometry → fields → physics split: backends compute response
  partials with respect to the model fields (`vol`, `scale`, `ws`), and the
  chain to design variables happens outside (theory §5.5, §6, §9.4). Do not
  let physics code see design parameters.
* Change NumPy and JAX together; the JAX `_forward` mirrors the fill function
  and must stay identical.
* Anything that is solver state (scales, caches) lives on the `Analysis`,
  never on the user's declarations.

## Gradient checks that don't lie

* Central differences, relative step ~1e-4 of the parameter range.
* **Evaluate at a generic point** (e.g. `p.value + 0.0137 * range`). Round
  dimensions line faces up with sub-cell centres, where SDF medial surfaces
  have kinks and one-sided derivatives differ by ~1% (theory §13.2). A
  mismatch at a round number is not by itself a bug; a mismatch at a generic
  point is.
* Check both the shape path (`Analysis.run`, d/dθ) and the density path
  (`run_density` through filter and projection, several β).

## Validate after

* Re-run the validation numbers. Aligned **and** cut geometry: aligned cases
  hide discretization error.
* Grid convergence: errors must fall as h halves. A stress that grows without
  bound on refinement is a singularity (supports, loads, sharp re-entrant
  corners), not a result.
* Volume: interior faces within 0.6% / 0.1% (coarse / fine).
* Full suite: `uv run pytest -q` (≈3 min).
* If results can move, refresh the examples (`refresh-examples` skill).

## Change a tolerance only with its documentation

Test tolerances in `tests/test_validation.py` are the accuracy the README
quotes. Tighten or loosen them only in the same change that updates the
README tables and `docs/theory.md` §13.1, and say why.

## Physics review checklist

Ask of every change, and write the answers into the commit message or PR:

- [ ] **Units**: mm, N, MPa, kg/m³; mass conversion 1e-9.
- [ ] **Void**: does anything read strain or stress from material held only
      by `emin`? (The anchoring rule exists because it did.)
- [ ] **Singularities**: clamped faces and nodal loads have unbounded stress
      at their edges; is a peak there being reported or optimized?
- [ ] **Symmetry**: still correct with `symmetry="y"`: loads and supports
      mirrored, extensive responses ×2, means over the full region?
- [ ] **Boundary**: faces on the domain boundary lose half their fill ramp.
- [ ] **Consistency**: is the gradient exact, or knowingly approximate (like
      the stress normalization)? Say which in the theory manual.
- [ ] **Model gap**: does it change the density model vs shape ratio μ
      (theory §12)? Check a generative run's rounds.
- [ ] **Cost**: time a solve on the bracket at 2.5 mm before and after.
