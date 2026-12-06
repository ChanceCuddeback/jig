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

from ..errors import ModelError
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
            fh.write(b"jig binary STL".ljust(80, b" "))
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
    """A sampled SDF meshed by marching cubes or a dual method.  Always available."""

    name = "mesh"

    def realize(self, shape, values, domain, resolution: float = 1.0,
                method: str = "mc") -> TriMesh:
        return realize_mesh(shape, values, domain, resolution, method)


def realize_mesh(shape, values: dict, domain, resolution: float = 1.0,
                 method: str = "mc") -> TriMesh:
    """Mesh the zero level set of ``shape`` inside the domain box.

    ``method`` is one of ``contour.METHODS``: ``"mc"`` (marching cubes, the
    default), ``"mc-lorensen"``, ``"mc-project"``, ``"surface-nets"`` or
    ``"dual-contouring"``; see ``jig.backends.contour``."""
    from . import contour

    if method not in contour.METHODS:
        raise ModelError(f"method must be one of {contour.METHODS}, not {method!r}")
    h = resolution
    pad = 2 * h
    lo = np.array(domain.lo) - pad
    hi = np.array(domain.hi) + pad
    field, origin = sample_sdf(shape, values, lo, hi, h)
    field[[0, -1], :, :] = field[:, [0, -1], :] = field[:, :, [0, -1]] = h  # close it
    if method.startswith("mc"):
        verts, faces = contour.marching_cubes(
            field, h, "lorensen" if method == "mc-lorensen" else "lewiner")
        verts = verts + origin
        if method == "mc-project":
            verts = contour.project_to_surface(shape, values, verts, h)
    else:
        verts, faces = contour.dual_contour(
            field, h, "qef" if method == "dual-contouring" else "mean",
            shape=shape, values=values, origin=origin)
    mesh = TriMesh(verts, faces)
    if mesh.volume() < 0:  # make normals point outward
        mesh.faces = mesh.faces[:, ::-1].copy()
    return mesh


def mesh_topology(mesh: TriMesh) -> dict:
    """Whether ``mesh`` is a closed, oriented 2-manifold, and its shape class.

    ``boundary_edges`` (used by one face) and ``nonmanifold_edges`` (by more
    than two) must both be 0 for a printable part; ``misoriented_edges`` are
    edges whose two faces traverse them in the same direction.  ``genus`` is
    from the Euler characteristic, summed over ``components``: a solid ball
    is 0, a plate with one hole 1."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    f = mesh.faces
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    undirected = np.sort(directed, axis=1)
    edges, uses = np.unique(undirected, axis=0, return_counts=True)
    _, dir_uses = np.unique(directed, axis=0, return_counts=True)
    used = np.unique(f)
    nv = len(mesh.vertices)
    adj = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(nv, nv))
    _, labels = connected_components(adj, directed=False)
    components = len(np.unique(labels[used]))
    chi = len(used) - len(edges) + len(f)
    return {
        "vertices": int(len(used)), "faces": int(len(f)), "components": components,
        "boundary_edges": int(np.count_nonzero(uses == 1)),
        "nonmanifold_edges": int(np.count_nonzero(uses > 2)),
        "misoriented_edges": int(np.count_nonzero(dir_uses > 1)),
        "genus": (2 * components - chi) / 2,
        "closed": bool(np.all(uses == 2) and np.all(dir_uses == 1)),
    }
