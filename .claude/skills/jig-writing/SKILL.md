---
name: jig-writing
description: House style for jig's prose — README, docs/, example docstrings, run reports, commit messages and summaries of results. Use whenever writing or revising any of them, especially text that quotes numbers from analyses, validations or optimization runs.
---

# Writing for jig

Readers use these numbers to decide whether to trust a part. Write so they
can check every claim.

## Numbers

* Units on every number: mm, N, MPa, g or kg, s or min.
* Errors as value / reference − 1, signed: "−6.1%", not "6% off".
* Say where each number came from: which grid, which model (density model
  or the shape), which round. "128 MPa on the shape at 2 mm" — not "128 MPa".
* Round to what the method supports: 3 significant figures for stresses and
  deflections, whole grams for mass.
* Quote the run, don't remember it: copy numbers from the log or result
  JSON of the run you are describing.

## Honesty

* Say "fails" or "VIOLATED" when something fails, and give the cause
  ("the 4 mm fillet is under-resolved at 2.5 mm; the peak climbs 132 → 167 →
  179 MPa as the grid refines").
* When a model changes, show before and after; when an earlier claim was
  wrong, say so plainly and replace it.
* Every limitation gets its reason and, if there is one, the workaround.
* Never present the density model's numbers as the part's.

## Style

* Plain sentences, active voice, short paragraphs. Lead with the result,
  then the explanation.
* Tables for comparisons; bullets for lists of independent facts; prose for
  reasoning.
* Name things the way the code does (`check_voxel`, `MaxVonMises`) in
  backticks; link files with relative paths.
* No hype words ("powerful", "seamless", "robust" as praise).

## Keep the sources in step

The same fact often lives in several places. Change them together:

* Example READMEs (`examples/<name>/README.md`) ↔ the README "Examples"
  summary table ↔ the examples' `Run:` docstrings (times, grids) ↔ the
  run logs they were taken from.
* README validation table ↔ `docs/theory.md` §13.1 ↔ tolerances in
  `tests/test_validation.py`.
* Test count in "Install and run" ↔ `uv run pytest` output.
* Math in prose ↔ `docs/theory.md` (use the `theory-manual` skill's notation).
* Run events: `docs/icd.md` ↔ `src/jig/events.py` (`SCHEMA_VERSION`) ↔
  what the drivers emit ↔ `tests/test_events.py` ↔ README "Watching a run".

## Commit messages

Imperative subject under ~70 characters. Body: what changed, why, and the
measured effect (accuracy, run time, results) with numbers.
