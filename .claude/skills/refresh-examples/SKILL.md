---
name: refresh-examples
description: Re-run formwork's example scripts (examples/bracket.py, examples/bracket_generative.py and its --goal stiffness variant), copy their outputs into examples/results, and bring the README's result sections in line with the new numbers. Use after any change that can move results (physics, backends, optimizers, generate, the examples themselves), or when asked to regenerate, refresh or update the example results.
---

# Refresh the example results

The committed results in `examples/results/` and the README's result
sections are claims about the code. Refresh them together, from one set of
runs, whenever the code that produced them changes.

## Run

Runs are slow (parametric ~6 min, generative ~11 min, stiffness ~5 min), so
run them in the background, **each in its own background command** (one
command that starts two background jobs has lost the second). Use the
session scratchpad as `--out-root`, never the repo:

```bash
uv run python .claude/skills/refresh-examples/refresh_example.py bracket    --out-root "<scratchpad>"
uv run python .claude/skills/refresh-examples/refresh_example.py generative --out-root "<scratchpad>"
uv run python .claude/skills/refresh-examples/refresh_example.py stiffness  --out-root "<scratchpad>"
```

The script runs the example, writes `<out-root>/<name>.log`, copies the
outputs to `examples/results/` under the names the repo uses, rewrites local
paths in the log to the example's default `out/...` directory, and prints the
end of the log. `--no-copy` runs without touching the repo; `--copy-only`
copies a finished run. Wait for the completion notification; do not poll.

For a quick smoke test (not for committed results), run the example directly
with `--quick`.

## Read the results honestly

* **The shape check is the result**, not the optimizer's own numbers:
  parametric: the `Verification on a finer grid` block; generative: the
  `Constraints, on the generated shape` block and the per-round lines. A
  `VIOLATED` or failed check is reported as such, with its cause.
* **Do a grid-convergence check before explaining a stress number.** Re-run
  `fw.verify` on the returned design at two or three voxel sizes (e.g. 2.5,
  2.0, 1.67 mm). A peak that keeps climbing is a real, under-resolved stress
  concentration (find where: `ev.fields["von_mises"]`); one that settles is
  converged. Say which in the README.
* Mass and deflection should agree across grids to a few percent; if they do
  not, something is wrong with the model, not the design.

## Update the README

Change these together, from these runs only:

* "Generative bracket result": the comparison table (generated vs parametric
  check values, with the grid each was checked on), the round table under
  "Check and correct" (model target, shape stress, shape deflection per
  round), the convergence sentence, the run time, and the `--goal stiffness`
  paragraph.
* "Bracket result": initial / optimized / check table, run time and grids,
  and the explanation of the check.
* "Install and run": run times and grid descriptions of each command.
* The examples' own docstrings (`Run:` lines with times).

Then run the full test suite (`uv run pytest -q`, ~3 min) and report the new
numbers next to the old ones. Follow the `formwork-writing` skill for the
prose.
