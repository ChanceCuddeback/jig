"""Pluggable backends.  See ``base.py`` for the interfaces.

Analysis (responses + gradients):  "numpy", with PARDISO if installed, else SuperLU
Realization (manufacturable part): "mesh"
"""

from . import mesh, numpy_backend  # noqa: F401  (registers backends)
from .base import (Analysis, AnalysisBackend, Evaluation, Realized, RealizationBackend,
                   available_backends, default_analysis_backend, get_analysis_backend,
                   get_realization_backend, register_analysis, register_realization)
from .mesh import MeshBackend, TriMesh, mesh_topology, realize_mesh, sample_sdf
from .numpy_backend import NumpyBackend


def realize(shape, values: dict, domain, backend="mesh", **options) -> Realized:
    """Build ``shape`` at ``values`` with a realization backend.

    ``realize(..., resolution=1.0)`` meshes with marching cubes (default);
    ``realize(..., method="dual-contouring")`` picks another mesher (see
    ``jig.backends.contour``).
    """
    return get_realization_backend(backend).realize(shape, values, domain, **options)


__all__ = [
    "Analysis", "AnalysisBackend", "Evaluation", "Realized", "RealizationBackend",
    "NumpyBackend", "MeshBackend", "TriMesh",
    "available_backends", "default_analysis_backend", "get_analysis_backend", "get_realization_backend",
    "register_analysis", "register_realization", "realize", "realize_mesh", "sample_sdf",
    "mesh_topology",
]
