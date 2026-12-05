---
name: refresh-examples
description: Re-run jig's example scripts (examples/bracket/bracket.py, examples/bracket_generative/bracket_generative.py and its --goal stiffness variant) and bring each example's README and the top-level README's "Examples" table in line with the new numbers. Use after any change that can move results (physics, backends, optimizers, generate, the examples themselves), or when asked to regenerate, refresh or update the example results.
---

# Refresh the example results

Each example's README (`examples/<name>/README.md`) and the top-level
README's "Examples" table are claims about the code. Refresh them together,
from one set of runs, whenever the code that produced them changes.

Example outputs (JSON, STL, PNG) are **never committed**: `examples/*/out/`
is gitignored, and users generate them by running the example. Only the
numbers in the READMEs change.

## Run

Runs are slow (parametric ~6 min, generative ~11 min, stiffness ~5 min), so
run them in the background, **each in its own background command** (one
command that starts two background jobs has lost the second). Send outputs
and logs to the session scratchpad:

```bash
uv run python -u examples/bracket/bracket.py --out "<scratchpad>/bracket" > "<scratchpad>/bracket.log" 2>&1
uv run python -u examples/bracket_generative/bracket_generative.py --out "<scratchpad>/generative" > "<scratchpad>/generative.log" 2>&1
uv run python -u examples/bracket_generative/bracket_generative.py --goal stiffness --out "<scratchpad>/stiffness" > "<scratchpad>/stiffness.log" 2>&1
```

The log is the run's stdout; quote numbers from it and from `result.json`.
Wait for the completion notification; do not poll.

For a quick smoke test (not for README numbers), run the example with
`--quick`.

## Read the results honestly

* **The shape check is the result**, not the optimizer's own numbers:
  parametric: the `Verification on a finer grid` block; generative: the
  `Constraints, on the generated shape` block and the per-round lines. A
  `VIOLATED` or failed check is reported as such, with its cause.
* **Do a grid-convergence check before explaining a stress number.** Re-run
  `jig.verify` on the returned design at two or three voxel sizes (e.g. 2.5,
  2.0, 1.67 mm). A peak that keeps climbing is a real, under-resolved stress
  concentration (find where: `ev.fields["von_mises"]`); one that settles is
  converged. Say which in the README.
* Mass and deflection should agree across grids to a few percent; if they do
  not, something is wrong with the model, not the design.
* Look at the plots and the STL in the scratchpad before describing the
  shape; they are not committed, so the prose is all a reader gets.

## Update the READMEs

Change these together, from these runs only:

* `examples/bracket_generative/README.md`: the comparison table (generated
  vs parametric check values, with the grid each was checked on), the round
  table under "Check and correct" (model target, shape stress, shape
  deflection per round), the convergence sentence, the run time, and the
  `--goal stiffness` paragraph.
* `examples/bracket/README.md`: initial / optimized / check table, run time
  and grids, and the explanation of the check.
* Top-level README: the "Examples" summary table, and run times in "Install
  and run".
* Each example README's "Run" block and the scripts' own docstrings
  (`Run:` lines with times).

Then run the full test suite (`uv run pytest -q`, ~3 min) and report the new
numbers next to the old ones. Follow the `jig-writing` skill for the
prose.
