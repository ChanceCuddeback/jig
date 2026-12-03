"""Realization backend on LEAP 71's PicoGK kernel, via the PicoPie bindings.

    pip install picopie        # Apache-2.0, bundles the native PicoGK runtime

STATUS: written against the PicoPie 0.7 README but NOT yet run, because the
development sandbox could not install it.  PicoPie documents
``picopie.init(voxel_size_mm=...)``, ``Voxels`` booleans, ``to_mesh()`` and
``Mesh.save_stl``, but not how to build ``Voxels`` from an implicit function
or a mesh.  ``_to_voxels`` therefore probes a few likely entry points and, if
none exist, raises an error that lists what *is* available, so the one
missing call is quick to fill in.

Why bother when the NumPy backend already exports STL?  PicoGK's OpenVDB
level sets give robust offsets, smoothing, lattices and TPMS infill at
0.1-0.2 mm, plus .vdb and CLI slice output for printers.  The optimizer
picks the dimensions; PicoGK builds the production part.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import RealizationBackend, register_realization
from .mesh import realize_mesh

_IMPLICIT_CANDIDATES = ("from_implicit", "render_implicit", "from_sdf")
_MESH_CANDIDATES = ("from_mesh",)


def _require():
    try:
        import picopie  # noqa: F401
    except ImportError as e:  # pragma: no cover - depends on environment
        raise ImportError("PicoGK backend needs PicoPie: uv sync --extra picogk") from e
    return picopie


class PicoGKPart:
    """A realized PicoGK voxel body (``.voxels``) with formwork's Realized API."""

    def __init__(self, voxels):
        self.voxels = voxels

    def save_stl(self, path) -> Path:
        self.voxels.to_mesh().save_stl(str(path))
        return Path(path)

    def save_vdb(self, path) -> Path:
        self.voxels.save_vdb(str(path))
        return Path(path)


@register_realization
class PicoGKBackend(RealizationBackend):
    """Production voxel model on LEAP 71's PicoGK kernel (via PicoPie)."""

    name = "picogk"

    @classmethod
    def is_available(cls):
        import importlib.util
        return importlib.util.find_spec("picopie") is not None

    def realize(self, shape, values, domain, voxel_size: float = 0.2,
                prep_resolution: float = 0.5) -> PicoGKPart:
        picopie = _require()
        picopie.init(voxel_size_mm=voxel_size)
        return PicoGKPart(_to_voxels(picopie, shape, values, domain, prep_resolution))


def _to_voxels(picopie, shape, values, domain, prep_resolution):
    Voxels = picopie.Voxels
    lo, hi = np.array(domain.lo) - 2.0, np.array(domain.hi) + 2.0

    for name in _IMPLICIT_CANDIDATES:  # preferred: sample the SDF directly
        fn = getattr(Voxels, name, None)
        if fn is not None:
            def sdf(*p):
                pts = np.asarray(p[0] if len(p) == 1 else p, float).reshape(-1, 3)
                d = shape.evaluate(pts, values)
                return float(d[0]) if d.size == 1 else d
            return fn(sdf, (tuple(lo), tuple(hi)))

    # fallback: hand PicoGK a fine marching-cubes mesh and let it voxelize
    mesh = realize_mesh(shape, values, domain, resolution=prep_resolution)
    tmp = Path(".formwork_tmp.stl")
    mesh.save_stl(tmp)
    Mesh = picopie.Mesh
    loader = getattr(Mesh, "load_stl", None) or getattr(Mesh, "from_stl", None)
    for name in _MESH_CANDIDATES:
        fn = getattr(Voxels, name, None)
        if fn is not None and loader is not None:
            return fn(loader(str(tmp)))

    raise NotImplementedError(
        "Could not find a PicoPie entry point for implicit or mesh voxelization.\n"
        f"  Voxels has: {[a for a in dir(Voxels) if not a.startswith('_')]}\n"
        f"  Mesh has:   {[a for a in dir(Mesh) if not a.startswith('_')]}\n"
        "Edit formwork/backends/picogk.py:_to_voxels to call the right one.")


def realize_picogk(shape, values: dict, domain, voxel_size: float = 0.2,
                   stl_path=None, vdb_path=None, prep_resolution: float = 0.5):
    """Build the part as PicoGK Voxels; optionally save STL and/or OpenVDB."""
    part = PicoGKBackend().realize(shape, values, domain, voxel_size, prep_resolution)
    if stl_path:
        part.save_stl(stl_path)
    if vdb_path:
        part.save_vdb(vdb_path)
    return part.voxels
