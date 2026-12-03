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
    def region_nodes(self, region: "Region") -> np.ndarray:
        key = id(region)
        if key not in self._region_cache:
            d = region.selector.evaluate(self.nodes)
            nodes = np.flatnonzero(d <= 1e-6 + 0.01 * self.grid.h)
            if nodes.size == 0:
                raise ValueError(f"region {region.name!r} selects no grid nodes; "
                                 "enlarge its selector or refine the voxel size")
            self._region_cache[key] = nodes
        return self._region_cache[key]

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
            nodes = self.region_nodes(s.region)
            for ax in s.dofs:
                fixed.append(3 * nodes + AXES[ax])
        dom = self.study.domain
        if dom.symmetry:  # mirror plane: no normal displacement
            a = AXES[dom.symmetry]
            plane = np.flatnonzero(np.abs(self.nodes[:, a] - self.grid.origin[a]) < 1e-9)
            fixed.append(3 * plane + a)
        for ld in self.study.loads:
            nodes = self.region_nodes(ld.region)
            for i in range(3):
                F[3 * nodes + i] += ld.total[i] / self.sym_factor / len(nodes)
        if not fixed:
            raise ValueError("no supports: the structure is free to move")
        return np.unique(np.concatenate(fixed)), F
