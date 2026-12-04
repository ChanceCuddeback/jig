"""Run one formwork example and copy its outputs into examples/results.

    uv run python .claude/skills/refresh-examples/refresh_example.py bracket    --out-root <scratch dir>
    uv run python .claude/skills/refresh-examples/refresh_example.py generative --out-root <scratch dir>
    uv run python .claude/skills/refresh-examples/refresh_example.py stiffness  --out-root <scratch dir>

Add ``--copy-only`` to copy a run that already finished in <out-root>/<name>
without running it again, and ``--no-copy`` to run without touching
examples/results.  The run's stdout is the run log; local paths in it are
(any path ending in one of the run's output files) are rewritten to the
example's default ``out/...`` directory before it is copied,
so committed logs carry no machine paths.

Run each example in its own background command: one command that starts two
background jobs has lost the second before.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "examples" / "results"

# name -> (script, extra args, default out dir, {file in out dir: file in results}, log name)
EXAMPLES = {
    "bracket": (
        "examples/bracket.py", [], "out/bracket",
        {"study.json": "study.json", "result.json": "result.json",
         "bracket_comparison.png": "bracket_comparison.png",
         "bracket_history.png": "bracket_history.png",
         "bracket_stress.png": "bracket_stress.png",
         "bracket_optimized.stl": "bracket_optimized.stl"},
        "run_log.txt"),
    "generative": (
        "examples/bracket_generative.py", [], "out/bracket_generative",
        {"part.json": "generative_part.json", "result.json": "generative_result.json",
         "bracket_generative.png": "bracket_generative.png",
         "bracket_generative.stl": "bracket_generative.stl",
         "bracket_generative_history.png": "bracket_generative_history.png"},
        "generative_run_log.txt"),
    "stiffness": (
        "examples/bracket_generative.py", ["--goal", "stiffness"], "out/bracket_generative_stiffness",
        {"part.json": "generative_stiffness_part.json",
         "result.json": "generative_stiffness_result.json",
         "bracket_generative.png": "bracket_generative_stiffness.png",
         "bracket_generative.stl": "bracket_generative_stiffness.stl",
         "bracket_generative_history.png": "bracket_generative_stiffness_history.png"},
        "generative_stiffness_run_log.txt"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("example", choices=sorted(EXAMPLES))
    ap.add_argument("--out-root", required=True, help="scratch directory for the run")
    ap.add_argument("--copy-only", action="store_true", help="copy an existing run, do not run")
    ap.add_argument("--no-copy", action="store_true", help="run only, leave examples/results alone")
    ap.add_argument("--backend", default=None, help="pass --backend to the example")
    args = ap.parse_args()

    script, extra, default_out, files, log_name = EXAMPLES[args.example]
    out = Path(args.out_root).resolve() / args.example
    log = out.parent / f"{args.example}.log"

    if not args.copy_only:
        out.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-u", script, *extra, "--out", str(out)]
        if args.backend:
            cmd += ["--backend", args.backend]
        print("running:", " ".join(cmd), flush=True)
        with log.open("w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc:
            print(f"example failed (exit {rc}); see {log}")
            return rc

    if args.no_copy:
        print(f"done; outputs in {out}, log {log}")
        return 0

    missing = [f for f in files if not (out / f).exists()]
    if missing or not log.exists():
        print(f"incomplete run in {out}: missing {missing or [log.name]}")
        return 1
    for src, dst in files.items():
        shutil.copy2(out / src, RESULTS / dst)
    text = log.read_text(encoding="utf-8")
    # Any path (Windows or POSIX) ending in an output file name -> out/<example>/<file>.
    names = sorted({*files, "bracket_initial.stl", "shape.json"}, key=len, reverse=True)
    text = re.sub(r"(?:[A-Za-z]:)?[^\s>]*[\\/](" + "|".join(map(re.escape, names)) + r")\b",
                  lambda m: f"{default_out}/{m.group(1)}", text)
    (RESULTS / log_name).write_text(text, encoding="utf-8")
    print(f"copied {len(files)} files and {log_name} into {RESULTS.relative_to(REPO)}")
    print("--- end of log ---")
    print("\n".join(text.rstrip().splitlines()[-30:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
