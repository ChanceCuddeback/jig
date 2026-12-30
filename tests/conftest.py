"""Shared test setup.

* Make each example's script importable by name (``from bracket import
  build_study``).  Examples live in ``examples/<name>/<name>.py``; putting
  each folder on the path lets tests reuse the examples' study and part
  definitions.
* Run on the NumPy backend unless a test names another.  The library
  picks ``jax-cg`` when JAX is installed and PARDISO is not, but the tests use small grids,
  where JAX's compile time would dominate, and check the model rather than
  the solver.  tests/test_backends.py checks the default and holds the other
  backends to NumPy's numbers.  ``JIG_BACKEND=jax-cg uv run pytest`` runs the
  suite on the default instead.
* Mark the tests in ``SMOKE_FILES`` as ``smoke``: the quick subset that CI
  runs on pushes to ``dev`` and on pull requests (``uv run pytest -m
  smoke``).  Pushes to ``main`` run everything.
"""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("JIG_BACKEND", "numpy")

# Unit tests of the model, solvers, meshers and events, and the conformance
# tests of the standard methods: about 20 s together.
SMOKE_FILES = {"test_ad.py", "test_backends.py", "test_conformance.py", "test_errors.py",
               "test_events.py", "test_fasteners.py", "test_fem.py", "test_kernels.py",
               "test_regions.py", "test_shapes.py", "test_sparse.py", "test_surfaces.py", "test_tet.py"}


def pytest_collection_modifyitems(items):
    for item in items:
        if item.path.name in SMOKE_FILES:
            item.add_marker(pytest.mark.smoke)

for _folder in sorted((Path(__file__).resolve().parents[1] / "examples").iterdir()):
    if (_folder / f"{_folder.name}.py").exists():
        sys.path.insert(0, str(_folder))
