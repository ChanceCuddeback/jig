---
name: worktrees
description: Make every change to jig in its own git worktree so parallel Claude sessions, subagents and the user's own edits never clash in the main checkout. Use before editing any tracked file, when starting a task that will change code, docs, tests or results, when several sessions or agents work on the repo at once, and when finishing, merging or cleaning up work done in a worktree.
---

# Work in a worktree

Several sessions often work on this repo at once. In the main checkout they
overwrite each other's files, stage each other's changes and switch
branches under each other (it has happened: a package rename landed in the
middle of another session's change, and seven files had to be split by hand
to commit the two separately). A worktree gives each task its own directory
and branch over the same repository.

## When

* **Any change to tracked files** starts in a worktree: code, tests, docs,
  skills, example READMEs.
* Read-only work (questions, reviews, running tests on the current code)
  can stay in the main checkout.
* The user can override this ("just edit it here"). Do what they say.

## Start

1. Look before you start: `git worktree list` (other work in progress) and
   `git status` plus `git branch --show-current` in the main checkout. If the
   main checkout has changes you did not make, leave them alone and say so.
2. Make the worktree:
   * a new session: `claude -w <topic>`;
   * from inside a session: the `EnterWorktree` tool;
   * subagents that edit files: `isolation: worktree`.

   Worktrees live in `.claude/worktrees/<topic>/` on branch
   `worktree-<topic>`. `.claude/settings.json` sets `worktree.baseRef` to
   `"head"`, so a new worktree starts from the main checkout's current
   commit, which is `dev` (see "Branches" below). (The default, `"fresh"`,
   starts from `origin/main`, which lags behind.) Check that this is the
   branch the work should land on.

   On Windows, `EnterWorktree` with a `name` can create the worktree but then
   refuse to enter it, because the session's path and git's spell the drive
   letter differently (`c:\…` vs `C:/…`). Enter it with
   `path: "C:/…/.claude/worktrees/<topic>"`, spelled as `git worktree list`
   prints it.
3. Give the worktree its own environment before running anything:

   ```bash
   uv sync --extra jax --extra pardiso
   ```

   `.venv/` is per worktree and gitignored, so a new worktree has none. A bare
   `uv run` would create one *without* the extras, and the JAX
   tests would then be skipped rather than run (and the solver falls back
   to SuperLU, several times slower). uv's cache makes this quick.
   The `VIRTUAL_ENV ... does not match` warning means uv is correctly using
   the worktree's `.venv` and ignoring the main checkout's.

## While working

* Stay inside the worktree. Do not edit files in the main checkout or in
  another worktree.
* Inside a worktree, Claude Code refuses shell commands it cannot verify
  stay in the worktree: chained commands, heredoc scripts that write files,
  and anything that looks like git with extra steps. Use the Edit and Write
  tools for file changes, and plain single commands for git.
* Long runs (examples, convergence studies) still write to the session
  scratchpad, never into the repo, until they are final (`refresh-examples`).
* Commit only when the user asks.

## Branches

* `dev` is where finished work lands. The main checkout stays on `dev`.
* `main` moves only when the user promotes `dev` to it. GitHub
  (`origin`, `ChanceCuddeback/jig`) runs the full suite and builds the
  wheel on every push to `main`, and only the smoke tests
  (`uv run pytest -m smoke`, a few minutes) on pushes to `dev` and on pull
  requests: `.github/workflows/ci.yml`.

## Finish

When the user asks to merge:

1. In the worktree, bring the branch up to date with `dev` and run the full
   suite there. CI runs only the smoke tests on `dev`, so this local run
   is the full check before `main`:

   ```bash
   git rebase dev
   uv run scripts/test_report.py
   ```

   It runs the full suite and writes a report to `reports/tests/` in the
   main checkout. Read its top lines: skipped tests (missing extras) and
   "Newly failing" or "Slower" entries since the previous report need a
   word in your summary to the user.

2. Fast-forward `dev`. Git will not update a branch that is checked out
   in another worktree from here, so merge in the main checkout (on `dev`),
   and only if its `git status` is clean. If it is not, stop and ask the
   user:

   ```bash
   git -C <main checkout> merge --ff-only worktree-<topic>
   ```

3. Clean up: `git worktree remove .claude/worktrees/<topic>` and
   `git branch -d worktree-<topic>`. Ending a `claude -w` session offers the
   same, but it keeps a worktree that still holds changes.

4. Push only when the user asks: `git push origin dev`.

Report what was merged, onto which branch, and the test result. Never say
work is on `dev` or `main` without checking `git branch --show-current`.

## Promote dev to main

Only when the user asks. `main` only ever fast-forwards to `dev`:

```bash
git fetch origin
git fetch . dev:main          # fast-forwards main to dev; refuses if main has diverged
git push origin main dev
```

The push to `main` starts the full suite and the build on GitHub. Watch it
with `gh run watch` and report the result.

## Reference

Claude Code docs: [worktrees](https://code.claude.com/docs/en/worktrees.md)
(the `-w` flag, cleanup, `worktree.baseRef`, `.worktreeinclude`),
[subagents](https://code.claude.com/docs/en/sub-agents.md) (`isolation`).
This repo needs no `.worktreeinclude`, because it has no gitignored secrets
or config to copy.
