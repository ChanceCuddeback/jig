"""Pluggable backends.  See ``base.py`` for the interfaces.

Analysis (responses + gradients):  "numpy" (built in), "jax" and "jax-cg" (extra: jax);
                                   "auto" (the default) is "numpy" with PARDISO installed, else
                                   "jax-cg" with JAX installed, else "numpy" (SuperLU)
Realization (manufacturable part): "mesh" (built in), "picogk" (extra: picogk)
"""

from . import jax_backend, mesh, numpy_backend, picogk  # noqa: F401  (registers backends)
from .base import (Analysis, AnalysisBackend, Evaluation, Realized, RealizationBackend,
                   available_backends, default_analysis_backend, get_analysis_backend,
                   get_realization_backend, register_analysis, register_realization)
from .jax_backend import JaxBackend
from .mesh import MeshBackend, TriMesh, mesh_topology, realize_mesh, sample_sdf
from .numpy_backend import NumpyBackend
from .picogk import PicoGKBackend


def realize(shape, values: dict, domain, backend="mesh", **options) -> Realized:
    """Build ``shape`` at ``values`` with a realization backend.

    ``realize(..., resolution=1.0)`` meshes with marching cubes (default);
    ``realize(..., method="dual-contouring")`` picks another mesher (see
    ``jig.backends.contour``);
    ``realize(..., backend="picogk", voxel_size=0.2)`` builds PicoGK voxels.
    """
    return get_realization_backend(backend).realize(shape, values, domain, **options)


__all__ = [
    "Analysis", "AnalysisBackend", "Evaluation", "Realized", "RealizationBackend",
    "NumpyBackend", "JaxBackend", "MeshBackend", "PicoGKBackend", "TriMesh",
    "available_backends", "default_analysis_backend", "get_analysis_backend", "get_realization_backend",
    "register_analysis", "register_realization", "realize", "realize_mesh", "sample_sdf",
    "mesh_topology",
]
