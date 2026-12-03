"""Backend-independent discretization of a Study.

Everything here depends only on the analysis domain and the boundary-
condition regions, never on design-parameter values, so it is computed once
per Study (in NumPy) and shared by every analysis backend: the voxel grid,
element centres, element DOF map, fixed DOFs, the load vector, and region
node sets.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .fem import VoxelGrid, hex8_stiffness

if TYPE_CHECKING:  # pragma: no cover
    from ..responses import Region
    from ..study import Study

AXES = {"x": 0, "y": 1, "z": 2}


class Discretization:
    def __init__(self, study: "Study"):
        self.study = study
        self.material = study.material
        dom = study.domain
        lo, hi = np.array(dom.lo), np.array(dom.hi)
        self.sym_factor = 1.0
        if dom.symmetry:  # analyse the upper half only
            a = AXES[dom.symmetry]
            lo[a] = 0.5 * (lo[a] + hi[a])
            self.sym_factor = 2.0
        self.grid = VoxelGrid.covering(lo, hi, dom.voxel)
        self.nodes = self.grid.node_coords()
        self.centers = self.grid.element_centers()
        self.edof = self.grid.element_dofs()
        self.ndof = 3 * self.grid.n_nodes
        self.ke, self.B0, D1 = hex8_stiffness(self.grid.h, self.material.nu)
        self.D0 = D1 * self.material.E
        s = study.settings
        self.penal, self.emin = s.penal, s.emin
        self.projection_width = s.projection_width * self.grid.h  # mm
        self._region_cache: dict[int, np.ndarray] = {}
        self.fixed, self.F = self._boundary_conditions()
        mask = np.ones(self.ndof, bool)
        mask[self.fixed] = False
        self.free = np.flatnonzero(mask)

    # -- regions ---------------------------------------------------------------
    def _select(self, region: "Region", pts: np.ndarray) -> np.ndarray:
        """Nodes inside the selector.  Thin selectors (a face) can fall between
        node layers when the grid does not line up with them; then the
        nearest layer, within half a voxel, is taken instead."""
        d = region.selector.evaluate(pts)
        sel = d <= 1e-6 + 0.01 * self.grid.h
        if not sel.any():
            sel = d <= 0.5 * self.grid.h
            if sel.any():
                sel &= d <= d[sel].min() + 0.01 * self.grid.h
        return sel

    def region_nodes(self, region: "Region", allow_mirrored: bool = False) -> np.ndarray:
        """Grid nodes inside ``region``.  With a symmetry plane, a region that
        lies wholly on the mirrored side selects nothing here; that is allowed
        (its mirror image is the analysed one) only if ``allow_mirrored``."""
        key = id(region)
        if key not in self._region_cache:
            self._region_cache[key] = np.flatnonzero(self._select(region, self.nodes))
        nodes = self._region_cache[key]
        if nodes.size == 0:
            mirrored = self.symmetry_axis is not None and np.any(
                self._select(region, self._mirrored_nodes()))
            if not (mirrored and allow_mirrored):
                where = " (it lies on the mirrored side of the symmetry plane)" if mirrored else ""
                raise ValueError(f"region {region.name!r} selects no grid nodes{where}; "
                                 "enlarge its selector or refine the voxel size")
        return nodes

    @property
    def symmetry_axis(self) -> int | None:
        sym = self.study.domain.symmetry
        return AXES[sym] if sym else None

    def _mirrored_nodes(self) -> np.ndarray:
        a = self.symmetry_axis
        m = self.nodes.copy()
        m[:, a] = 2.0 * self.grid.origin[a] - m[:, a]
        return m

    def region_weights(self, region: "Region") -> tuple[np.ndarray, np.ndarray]:
        """Nodes of ``region`` in the analysed model and the share of a load
        spread evenly over the *full* region that each one carries.  Without
        symmetry the shares are 1/n.  With it, n counts the mirrored nodes
        too and nodes on the plane carry half, so the analysed half takes
        exactly its part of the load wherever the region sits."""
        nodes = self.region_nodes(region, allow_mirrored=True)
        a = self.symmetry_axis
        if a is None:
            return nodes, np.full(nodes.size, 1.0 / nodes.size)
        on_plane = np.abs(self.nodes[:, a] - self.grid.origin[a]) < 1e-9
        mirror_sel = self._select(region, self._mirrored_nodes()) & ~on_plane
        n_full = nodes.size + int(mirror_sel.sum())
        w = np.where(on_plane[nodes], 0.5, 1.0) / n_full
        return nodes, w

    def mean_displacement_vector(self, region: "Region", direction) -> np.ndarray:
        """``l`` such that ``l @ u`` is the mean displacement of ``region``
        along ``direction``."""
        nodes = self.region_nodes(region)
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        l = np.zeros(self.ndof)
        for i in range(3):
            l[3 * nodes + i] = d[i] / len(nodes)
        return l

    # -- supports and loads ------------------------------------------------------
    def _boundary_conditions(self):
        fixed = []
        F = np.zeros(self.ndof)
        for s in self.study.supports:
            nodes = self.region_nodes(s.region, allow_mirrored=True)
            for ax in s.dofs:
                fixed.append(3 * nodes + AXES[ax])
        if not any(f.size for f in fixed):
            raise ValueError("no supports: the structure is free to move")
        a = self.symmetry_axis
        if a is not None:  # mirror plane: no normal displacement
            plane = np.flatnonzero(np.abs(self.nodes[:, a] - self.grid.origin[a]) < 1e-9)
            fixed.append(3 * plane + a)
        for ld in self.study.loads:
            nodes, w = self.region_weights(ld.region)
            for i in range(3):
                F[3 * nodes + i] += ld.total[i] * w
        return np.unique(np.concatenate(fixed)), F
