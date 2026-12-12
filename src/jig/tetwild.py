"""fTetWild (pytetwild) in a child process.

fTetWild sometimes crashes with an access violation inside
``pytetwild.tetrahedralize``: 2 crashes in 130 meshings of the four-point
beam at 2 mm (2026-12-11, Windows).  A native crash cannot be caught; it
ends the process, and with it a whole ``generate`` run.  So each meshing
runs in its own process, and a crash is retried: fTetWild's mesh differs
from run to run (theory §13.2), so the next attempt meets a different one.
Starting the process costs 1.5–2 s (measured on the test suite's small
meshes), against seconds to minutes of meshing on a real part.

Run as ``python -m jig.tetwild <dir>``: reads ``<dir>/in.npz``, writes
``<dir>/out.npz``, or ``<dir>/error.txt`` and exit code 2 for a Python
error (not retried).
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .errors import ModelError, SolverError

#: Retries after a crash (not after a Python error, which would repeat).
CRASH_RETRIES = 2
_PYTHON_ERROR = 2


def tetrahedralize(verts: np.ndarray, faces: np.ndarray, edge_length_abs: float, epsilon: float,
                   disable_filtering: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """``pytetwild.tetrahedralize(verts, faces, ...)`` in a child process,
    retried up to ``CRASH_RETRIES`` times if it crashes.  Returns
    ``(nodes, tets)``."""
    with tempfile.TemporaryDirectory(prefix="jig-tetwild-") as d:
        d = Path(d)
        np.savez(d / "in.npz", verts=verts, faces=faces, edge_length_abs=edge_length_abs,
                 epsilon=epsilon, disable_filtering=disable_filtering)
        for _ in range(1 + CRASH_RETRIES):
            # fTetWild writes __tracked_surface.stl to its working directory: d.
            p = subprocess.run([sys.executable, "-m", "jig.tetwild", str(d)], cwd=d,
                               capture_output=True, text=True)
            if p.returncode == 0:
                with np.load(d / "out.npz") as r:
                    return r["nodes"], r["tets"]
            if p.returncode == _PYTHON_ERROR:
                raise ModelError(f"fTetWild failed: {(d / 'error.txt').read_text().strip()}")
        raise SolverError(f"fTetWild crashed {1 + CRASH_RETRIES} times in a row (exit code "
                          f"{p.returncode}); last output: {p.stderr.strip()[-400:]}")


def _main(d: str) -> int:
    d = Path(d)
    try:
        import pytetwild
        with np.load(d / "in.npz") as a:
            nodes, tets = pytetwild.tetrahedralize(
                a["verts"], a["faces"], edge_length_abs=float(a["edge_length_abs"]),
                epsilon=float(a["epsilon"]), quiet=True,
                disable_filtering=bool(a["disable_filtering"]))
    except Exception as e:          # a Python error: report it, do not retry
        (d / "error.txt").write_text(f"{type(e).__name__}: {e}")
        return _PYTHON_ERROR
    np.savez(d / "out.npz", nodes=nodes, tets=tets)
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1]))
