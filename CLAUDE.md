# jig

Declarative, differentiable CAD + FEA + optimization for mechanical parts.
The README explains the user-facing API; `docs/theory.md` is the theory
manual for all the math.

## Commands

```bash
uv sync                      # install (Python 3.13 via uv)
uv run pytest -q -n 2 --dist loadfile   # full suite, ~9 min on 2 cores, 6 GB
uv run pytest -q -m smoke -n 2 --dist loadfile   # the smoke tests CI runs on dev, ~1.5 min
uv run pytest --cov          # ... with coverage (config in pyproject.toml)
uv run scripts/test_report.py               # full suite + report in reports/tests/ (gitignored)
uv run scripts/test_report.py --profile     # ... with cProfile hotspots
uv run pytest tests/test_validation.py -q   # analysis accuracy, ~1 min
uv run examples/bracket/bracket.py --quick  # smoke test, <1 min
uv sync --extra jax --extra pardiso  # + JAX backend, PARDISO solver
uv run jig-view <runs dir> --screenshot x.png   # render a recorded run off screen
uv run benchmarks/surfaces.py --quick       # compare the meshers; report in reports/benchmarks/
uv run benchmarks/optimizers.py --quick     # compare generate's optimizers, ~6 min (full: ~1 h)
```

## Architecture rules

* A `Study` or `Part` is a pure declaration (serializable, hashable).
  Solver state — stress scales, caches, factorizations — lives on the
  `Analysis`. Optimizing or generating must never mutate the user's objects.
* Geometry → material fields → physics. Backends compute response partials
  with respect to the fields (`vol`, `scale`, `ws`, `fill`); the chain to
  design variables is applied outside the physics.
* Every physics, elasticity included, goes through the interface in
  `physics/base.py` (`Physics`, `PhysicsSolver`, `Condition`,
  `Response.evaluate`), which users' plug-ins use too: no private shortcut
  for jig's own. What a check cannot compute is reported as not checked,
  never as passed (`Validation.not_checked`).
* The analysis core needs only NumPy, SciPy and Numba (PyVista, also a
  dependency, is imported only by the viewer). Compiled loops live in
  `kernels.py`: plain numerics on arrays, one thread, each tested against a
  NumPy or SciPy reference in `tests/test_kernels.py`. JAX and PicoGK are optional backends;
  every response must work on the NumPy and JAX backends alike. The
  body-fitted check (`validate`) also needs pytetwild, and CalculiX
  (`ccx`, installed by `jig-install-calculix`) is a reference the tests
  compare against: never call it inside `optimize` or `generate`, and only
  ever as a separate program (it is GPL).
* Responses are keyed by label; labels must be unique in a study.
* `symmetry="y"` models are whole-part descriptions; never silently
  symmetrize an asymmetric load or support.
* Drivers report progress only through run events (`events.py`), never
  `print`. `docs/icd.md` is the contract for everything that consumes them:
  change an event's fields only together with the ICD, `SCHEMA_VERSION`
  and `tests/test_events.py`, following its versioning rules (§10).

## Working rules

* Make changes to tracked files in a git worktree, not the main checkout:
  follow the `worktrees` skill. Several sessions share this repo.
* Branches: finished work merges into `dev`; `main` moves only when the
  user promotes `dev`. CI (`.github/workflows/ci.yml`) runs the smoke tests
  on `dev` and pull requests, and the full suite with coverage plus a wheel
  build on `main`. Push only when the user asks.
* The **shape check** (`verify`, `generate(check_voxel=...)`) is what a
  design is judged on, never the density model's own numbers; the
  **body-fitted check** (`generate(validate=...)`, `jig.validate`) comes
  ahead of it when it was run.
* Physics changes: follow the `physics-change` skill. New responses:
  `add-response`. Math or `docs/theory.md`: `theory-manual`. Results and
  README numbers: `refresh-examples` and `jig-writing`.
* Long runs (examples, convergence studies) go in the background, one job
  per background command, outputs in the session scratchpad — never in the
  repo until they are final.
* Units: mm, N, MPa, kg/m³.
