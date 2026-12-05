"""Shared test setup.

* Make each example's script importable by name (``from bracket import
  build_study``).  Examples live in ``examples/<name>/<name>.py``; putting
  each folder on the path lets tests reuse the examples' study and part
  definitions.
* Run on the NumPy backend unless a test names another.  The library
  defaults to ``jax-cg`` when JAX is installed, but the tests use small grids,
  where JAX's compile time would dominate, and check the model rather than
  the solver.  tests/test_backends.py checks the default and holds the other
  backends to NumPy's numbers.  ``JIG_BACKEND=jax-cg uv run pytest`` runs the
  suite on the default instead.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("JIG_BACKEND", "numpy")

for _folder in sorted((Path(__file__).resolve().parents[1] / "examples").iterdir()):
    if (_folder / f"{_folder.name}.py").exists():
        sys.path.insert(0, str(_folder))
