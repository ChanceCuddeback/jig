"""Realization backend in pure NumPy/scikit-image: SDF -> watertight triangle mesh.

This is the always-available path.  It samples the SDF on a regular grid and
runs marching cubes.  For production-quality voxel operations (very fine
resolution, lattices, OpenVDB output) use the PicoGK backend.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .base import RealizationBackend, register_realization


@dataclass
class TriMesh:
    vertices: np.ndarray  # (V, 3) float, mm
    faces: np.ndarray     # (F, 3) int, counter-clockwise seen from outside

    def volume(self) -> float:
        v = self.vertices[self.faces]
        return float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0)

    def area(self) -> float:
        v = self.vertices[self.faces]
        return float(np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum() / 2)

    def bounds(self):
        return self.vertices.min(0), self.vertices.max(0)

    def save_stl(self, path) -> Path:
        path = Path(path)
        v = self.vertices[self.faces].astype(np.float32)
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
        rec = np.zeros(len(v), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"], rec["v"] = n, v
        with open(path, "wb") as fh:
            fh.write(b"formwork binary STL".ljust(80, b" "))
            fh.write(struct.pack("<I", len(v)))
            fh.write(rec.tobytes())
        return path


def sample_sdf(shape, values: dict, lo, hi, resolution: float):
    """SDF sampled on a grid covering [lo, hi]; returns (field, origin)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / resolution).astype(int) + 1
    axes = [lo[i] + resolution * np.arange(n[i]) for i in range(3)]
    field = np.empty(tuple(n))
    X, Y = np.meshgrid(axes[0], axes[1], indexing="ij")
    for k, z in enumerate(axes[2]):  # slice-by-slice keeps memory flat
        pts = np.stack([X, Y, np.full_like(X, z)], -1)
        field[:, :, k] = shape.evaluate(pts, values)
    return field, lo


@register_realization
class MeshBackend(RealizationBackend):
    """Marching cubes on a sampled SDF (scikit-image).  Always available."""

    name = "mesh"

    def realize(self, shape, values, domain, resolution: float = 1.0) -> TriMesh:
        return realize_mesh(shape, values, domain, resolution)


def realize_mesh(shape, values: dict, domain, resolution: float = 1.0) -> TriMesh:
    """Mesh the zero level set of ``shape`` inside the domain box."""
    from skimage.measure import marching_cubes

    pad = 2 * resolution
    lo = np.array(domain.lo) - pad
    hi = np.array(domain.hi) + pad
    field, origin = sample_sdf(shape, values, lo, hi, resolution)
    field[[0, -1], :, :] = field[:, [0, -1], :] = field[:, :, [0, -1]] = resolution  # close it
    verts, faces, _, _ = marching_cubes(field, level=0.0, spacing=(resolution,) * 3)
    mesh = TriMesh(verts + origin, faces.astype(np.int64))
    if mesh.volume() < 0:  # make normals point outward
        mesh.faces = mesh.faces[:, ::-1].copy()
    return mesh
