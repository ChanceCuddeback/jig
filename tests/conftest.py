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
* Give memory back after each test file, so that the whole suite fits in 8 GB
  with two workers (``-n 2``).
"""

import ctypes
import gc
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("JIG_BACKEND", "numpy")

# Unit tests of the model, solvers, meshers and events, and the conformance
# tests of the standard methods: about 1.5 min on two workers.
SMOKE_FILES = {"test_ad.py", "test_backends.py", "test_conformance.py", "test_errors.py",
               "test_events.py", "test_fasteners.py", "test_fem.py", "test_kernels.py",
               "test_regions.py", "test_shapes.py", "test_sparse.py", "test_surfaces.py", "test_tet.py"}


def pytest_collection_modifyitems(items):
    for item in items:
        if item.path.name in SMOKE_FILES:
            item.add_marker(pytest.mark.smoke)


@pytest.fixture(scope="module", autouse=True)
def _give_memory_back():
    """Factorizations sit in reference cycles until Python's collector runs,
    and glibc keeps what they freed: 3 GB after the body-fitted tests."""
    yield
    if "jax" in sys.modules:
        sys.modules["jax"].clear_caches()       # compiled programs, up to 1 GB over the suite
    gc.collect()
    if sys.platform == "linux":
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except AttributeError:      # not glibc
            pass


for _folder in sorted((Path(__file__).resolve().parents[1] / "examples").iterdir()):
    if (_folder / f"{_folder.name}.py").exists():
        sys.path.insert(0, str(_folder))
