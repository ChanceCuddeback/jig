"""Backend-independent discretization of a Study.

Everything here depends only on the analysis domain and the boundary-
condition regions, never on design-parameter values, so it is computed once
per Study (in NumPy) and shared by every analysis backend: the voxel grid,
element centres, element DOF map, fixed DOFs, the load vector, region node
sets, and the constant matrices of the two material models (see ``fem.py``):

* the **finite-cell** model for explicit shapes (``Analysis.run``): sub-cell
  stiffness basis ``K_sub``, sub-cell sample points and their ``D B``;
* the **density** model for topology optimization (``Analysis.run_density``):
  the element stiffness ``ke`` and the centre ``D B``.

``surface_stress`` recovers the peak of a stress measure on the surface of an
explicit shape; both backends report it as the true peak of a
``StressResponse``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .fem import _V, VoxelGrid, hex8_stiffness, stress_at, subcell_stiffness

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
        # D0 = E0 * D_hat in grid axes, from any ElasticMaterial.
        self.E0, D_hat = self.material.elasticity()
        self.ke, self.B0, self.D_hat = hex8_stiffness(self.grid.h, D_hat)
        self.D0 = self.E0 * self.D_hat
        s = study.settings
        self.penal, self.emin = s.penal, s.emin
        h = self.grid.h
        # Finite-cell model (explicit shapes).
        self.cells = int(s.cells)
        if self.cells < 1:
            raise ValueError("Settings.cells must be at least 1")
        self.K_sub, self.xi_sub, B_sub = subcell_stiffness(h, self.D_hat, self.cells)
        self.DB_sub = np.einsum("ab,qbi->qai", self.D0, B_sub)               # (Q, 6, 24)
        self.sub_points = (self.centers[:, None, :]
                           + self.xi_sub[None] * (h / 2.0)).reshape(-1, 3)    # (Ne*Q, 3)
        # Half-width of the inside/outside ramp at sub-cell points, mm (see
        # ``inside``): one sub-cell by default.
        self.projection_width = s.projection_width * h / self.cells
        # Density model (topology optimization).
        self.K_el = self.ke[None]                                              # (1, 24, 24)
        self.DB_el = (self.D0 @ self.B0)[None]                                 # (1, 6, 24)
        self._region_cache: dict[int, np.ndarray] = {}
        self.fixed, self.F = self._boundary_conditions()
        mask = np.ones(self.ndof, bool)
        mask[self.fixed] = False
        self.free = np.flatnonzero(mask)

    def inside(self, phi: np.ndarray, shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """How much of a sub-cell is inside the shape, from the SDF ``phi`` at
        its centre, and the derivative.

        The fill is ``H(-phi / w)`` with ``w`` = ``projection_width`` (one
        sub-cell by default) and ``H`` the integral of the hat function on
        [-1, 1]: 0 below -1, 1 above 1, a C1 piecewise quadratic between.
        Hats one sample apart sum to exactly 1, so the fills of a column of
        samples add up to a function that is *linear* in the position of a
        face across them: volume follows the geometry exactly, and every
        response is C1 in the design parameters, even where a face lines up
        with the samples (which is where round-number designs sit).  A
        sub-cell half a sub-cell inside the surface is 7/8 full.

        ``shift`` moves the ramp out by ``shift * w``; stress samples use 1, so
        a point on the surface counts fully.  The JAX backend mirrors this."""
        w = self.projection_width
        u = np.clip(shift - phi / w, -1.0, 1.0)
        H = np.where(u < 0, 0.5 * (1 + u) ** 2, 1 - 0.5 * (1 - u) ** 2)
        return H, -(1.0 - np.abs(u)) / w

    # -- regions ---------------------------------------------------------------
    def _select(self, region: "Region", mirrored: bool = False) -> np.ndarray:
        """Grid nodes inside the selector (with ``mirrored``: nodes whose mirror
        image is inside it).  Thin selectors (a face) can fall between node
        layers when the grid does not line up with them; then the nearest
        layer, within half a voxel, is taken instead.  With a symmetry plane
        that fallback looks at the whole model, both halves, so a region on
        the mirrored side is not snapped onto the plane."""
        key = ("distance", id(region))
        if key not in self._region_cache:
            d_h = region.selector.evaluate(self.nodes)
            d_m = (region.selector.evaluate(self._mirrored_nodes())
                   if self.symmetry_axis is not None else None)
            self._region_cache[key] = (d_h, d_m)
        d_h, d_m = self._region_cache[key]
        both = [d for d in (d_h, d_m) if d is not None]
        tol = 1e-6 + 0.01 * self.grid.h
        if not any(np.any(d <= tol) for d in both):
            nearest = min(float(d.min()) for d in both)
            if nearest <= 0.5 * self.grid.h:
                tol = nearest + 0.01 * self.grid.h
        return (d_m if mirrored else d_h) <= tol

    def region_nodes(self, region: "Region", allow_mirrored: bool = False) -> np.ndarray:
        """Grid nodes inside ``region``.  With a symmetry plane, a region that
        lies wholly on the mirrored side selects nothing here; that is allowed
        (its mirror image is the analysed one) only if ``allow_mirrored``."""
        key = id(region)
        if key not in self._region_cache:
            self._region_cache[key] = np.flatnonzero(self._select(region))
        nodes = self._region_cache[key]
        if nodes.size == 0:
            mirrored = self.symmetry_axis is not None and np.any(self._select(region, mirrored=True))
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
        on_plane = self._on_plane()
        mirror_sel = self._select(region, mirrored=True) & ~on_plane
        n_full = nodes.size + int(mirror_sel.sum())
        w = np.where(on_plane[nodes], 0.5, 1.0) / n_full
        return nodes, w

    def stress_mask(self, margin: float, within=None) -> np.ndarray:
        """1.0 for elements counted in stress responses, 0.0 for those whose
        centre is within ``margin`` mm of a support or load node, or outside
        the shape ``within``."""
        key = ("stress_mask", float(margin), id(within))
        if key not in self._region_cache:
            keep = np.ones(self.grid.n_elements)
            if margin > 0:
                from scipy.spatial import cKDTree
                bc = [self.region_nodes(s.region, allow_mirrored=True) for s in self.study.supports]
                bc += [self.region_weights(ld.region)[0] for ld in self.study.loads]
                bc = np.unique(np.concatenate(bc))
                if bc.size:
                    d, _ = cKDTree(self.nodes[bc]).query(self.centers)
                    keep[d <= margin] = 0.0
            if within is not None:
                keep[within.evaluate(self.centers) > 0] = 0.0
            self._region_cache[key] = keep
        return self._region_cache[key]

    def mean_displacement_vector(self, region: "Region", direction) -> np.ndarray:
        """``l`` such that ``l @ u`` is the mean displacement of ``region``
        along ``direction``.  With a symmetry plane the mean is over the
        *full* region: nodes of its mirror image count too (their
        displacement is the mirror of the analysed one), nodes on the plane
        once."""
        d = np.asarray(direction, float)
        d = d / np.linalg.norm(d)
        half = np.zeros(self.grid.n_nodes, bool)
        half[self.region_nodes(region, allow_mirrored=True)] = True
        l = np.zeros(self.ndof)
        a = self.symmetry_axis
        if a is None:
            for i in range(3):
                l[3 * np.flatnonzero(half) + i] = d[i] / half.sum()
            return l
        mirror = self._select(region, mirrored=True) & ~self._on_plane()
        n_full = int(half.sum() + mirror.sum())
        for i in range(3):
            sign = -1.0 if i == a else 1.0   # the mirror image moves the other way along the axis
            l[3 * np.arange(self.grid.n_nodes) + i] = d[i] * (half + sign * mirror) / n_full
        return l

    def _on_plane(self) -> np.ndarray:
        a = self.symmetry_axis
        return np.abs(self.nodes[:, a] - self.grid.origin[a]) < 1e-9

    def stress_form(self, response) -> np.ndarray:
        """The 6x6 quadratic form of a ``StressResponse``'s measure for this
        study's material."""
        return response.form(self.material)

    def surface_von_mises(self, shape, values: dict, u: np.ndarray, fill: np.ndarray) -> np.ndarray:
        """``surface_stress`` of von Mises stress."""
        return self.surface_stress(shape, values, u, fill, _V)

    def surface_stress(self, shape, values: dict, u: np.ndarray, fill: np.ndarray,
                       form: np.ndarray) -> np.ndarray:
        """Peak of the stress measure ``sqrt(s^T form s)`` in each element (Ne,)
        for an explicit shape.

        Stress is sampled at the sub-cell centres inside the material.  Samples
        within one sub-cell of the surface are first moved onto the surface
        along the SDF gradient (staying inside their element), so the peak is
        read where it occurs rather than half a sub-cell below.

        Only elements whose eight nodes all touch some material (an element
        with ``fill`` >= 5%) are read.  A node held only by the void stiffness
        (1e-6) moves arbitrarily, so the strain of an element that reaches
        such a node means nothing (say, one past the end of a bolt boss,
        reaching into the head clearance); its neighbours cover the same
        surface.  5% fill already makes a node ~1e4 times stiffer than void.

        No gradients: this is what responses *report*; their differentiable
        aggregates are recalibrated to it."""
        h, Q = self.grid.h, self.xi_sub.shape[0]
        node_ids = self.edof[:, ::3] // 3                                    # (Ne, 8)
        anchored = np.zeros(self.grid.n_nodes, bool)
        anchored[node_ids[np.asarray(fill) >= 0.05].ravel()] = True
        readable = anchored[node_ids].all(axis=1)
        pts = self.sub_points
        phi = shape.evaluate(pts, values)
        ue = u[self.edof]
        sig = np.einsum("ei,qai->eqa", ue, self.DB_sub).reshape(-1, 6)
        near = np.abs(phi) < h / self.cells
        idx = np.flatnonzero(near)
        if idx.size:
            p, eps = pts[idx], 1e-3 * h
            n = np.stack([(shape.evaluate(p + eps * e, values) - shape.evaluate(p - eps * e, values))
                          for e in np.eye(3)], 1) / (2 * eps)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            el = idx // Q
            xi = np.clip((p - phi[idx, None] * n - self.centers[el]) / (h / 2.0), -1.0, 1.0)
            sig[idx] = stress_at(ue[el], xi, h, self.D0)
        vm = np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", sig, form, sig), 0.0))
        vm *= (phi <= 0) | near
        return vm.reshape(-1, Q).max(axis=1) * readable

    # -- supports and loads ------------------------------------------------------
    def _boundary_conditions(self):
        a = self.symmetry_axis
        if a is not None:
            self._check_symmetric()
        fixed = []
        F = np.zeros(self.ndof)
        for s in self.study.supports:
            nodes = self.region_nodes(s.region, allow_mirrored=True)
            for ax in s.dofs:
                fixed.append(3 * nodes + AXES[ax])
        if not any(f.size for f in fixed):
            raise ValueError("no supports: the structure is free to move")
        if a is not None:  # mirror plane: no normal displacement
            fixed.append(3 * np.flatnonzero(self._on_plane()) + a)
        for ld in self.study.loads:
            nodes, w = self.region_weights(ld.region)
            for i in range(3):
                F[3 * nodes + i] += ld.total[i] * w
        return np.unique(np.concatenate(fixed)), F

    def _check_symmetric(self):
        """A symmetry plane analyses half the part and mirrors it, so it is
        only valid if the supports and loads are mirror-symmetric as a whole.
        A load on one side only, or a force across the plane, would be
        silently replaced by a symmetric pair: refuse instead."""
        a, sym = self.symmetry_axis, self.study.domain.symmetry
        on_plane = self._on_plane()
        hint = (f"symmetry={sym!r} analyses half the part and mirrors it, so loads and supports "
                f"must be mirror-symmetric about the plane {sym} = {self.grid.origin[a]:g}")
        here, there = np.zeros((self.grid.n_nodes, 3)), np.zeros((self.grid.n_nodes, 3))
        for ld in self.study.loads:
            sel_h = self._select(ld.region)
            sel_m = self._select(ld.region, mirrored=True)
            n_full = int(sel_h.sum() + (sel_m & ~on_plane).sum())
            if n_full == 0:
                continue  # region_nodes reports this case
            f = np.asarray(ld.total) / n_full
            here[sel_h] += f
            fm = f.copy()
            fm[a] = -fm[a]                       # seen from the analysed side
            there[sel_m] += fm
        scale = max(np.abs(here).max(), np.abs(there).max(), 1e-30)
        if np.abs(here - there).max() > 1e-9 * scale:
            names = [ld.region.name for ld in self.study.loads]
            raise ValueError(f"{hint}; the loads ({', '.join(names)}) are not.  Add the mirror "
                             "image of each one-sided load, or analyse the full part (symmetry=None)")
        for ax in "xyz":
            h_sel = np.zeros(self.grid.n_nodes, bool)
            m_sel = np.zeros(self.grid.n_nodes, bool)
            for s in self.study.supports:
                if ax in s.dofs:
                    h_sel |= self._select(s.region)
                    m_sel |= self._select(s.region, mirrored=True)
            if not np.array_equal(h_sel, m_sel):
                names = [s.region.name for s in self.study.supports]
                raise ValueError(f"{hint}; the supports ({', '.join(names)}) are not.  Add the "
                                 "mirror image of each one-sided support, or analyse the full part")
