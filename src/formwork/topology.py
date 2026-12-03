"""Generative design: find the material layout that satisfies a ``Part``.

Density-based topology optimization on the analysis grid:

    z (free voxels)  --frozen interfaces-->  x  --filter H-->  x~
        --projection(beta)-->  rho  --any analysis backend-->  responses

* Interfaces fix voxels: bosses and pads solid, bores, head access and
  keep-outs void.  Only the remaining voxels are design variables.
* The density filter (radius ~ ``Process.min_feature``) sets the smallest
  member size and removes checkerboarding.
* The projection pushes filtered densities toward 0/1.  Its sharpness
  ``beta`` doubles in steps (continuation) so the optimizer first finds a
  layout, then crisps it up.
* MMA (``mma.py``) handles one variable per voxel and a few constraints.

Backends only need ``Analysis.run_density``; the filter and projection
chain rule is applied here, in NumPy, so it works on every backend.

The result is turned back into a shape: a level set of the filtered density
(level chosen to keep the optimized amount of material), unioned with the
exact interface solids and cut by the exact interface voids, so bolt holes
come out round, not voxelized.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from . import geometry as G
from .backends import AnalysisBackend, Evaluation
from .interfaces import Part
from .mma import MMA
from .optimize import calibrate_stress, verify
from .physics.fem import VoxelGrid
from .responses import Mass, Maximize, MaxVonMises, Volume

# ---------------------------------------------------------------------------
# Filter and projection
# ---------------------------------------------------------------------------

def density_filter(grid: VoxelGrid, radius: float) -> sp.csr_matrix:
    """Linear 'hat' filter: row-normalized weights max(0, r - dist) between
    element centres.  Rows sum to 1."""
    nx, ny, nz = grid.shape
    ids = np.arange(grid.n_elements)
    i, j, k = ids % nx, (ids // nx) % ny, ids // (nx * ny)
    reach = int(np.ceil(radius / grid.h - 1e-9))
    rows, cols, vals = [], [], []
    for di in range(-reach, reach + 1):
        for dj in range(-reach, reach + 1):
            for dk in range(-reach, reach + 1):
                w = radius - grid.h * np.sqrt(di * di + dj * dj + dk * dk)
                if w <= 0:
                    continue
                ii, jj, kk = i + di, j + dj, k + dk
                ok = (ii >= 0) & (ii < nx) & (jj >= 0) & (jj < ny) & (kk >= 0) & (kk < nz)
                rows.append(ids[ok])
                cols.append((ii + nx * (jj + ny * kk))[ok])
                vals.append(np.full(ok.sum(), w))
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(grid.n_elements,) * 2)
    return sp.diags(1.0 / np.asarray(H.sum(1)).ravel()) @ H


def project(x, beta, eta=0.5):
    """Smoothed Heaviside (Wang et al. 2011) and its derivative."""
    tb, te = np.tanh(beta * eta), np.tanh(beta * (1 - eta))
    t = np.tanh(beta * (x - eta))
    return (tb + t) / (tb + te), beta * (1 - t * t) / (tb + te)


class DesignMap:
    """Design variables z (free voxels) -> element density rho, with the
    chain rule back from d/d(rho) to d/d(z)."""

    def __init__(self, part: Part, grid: VoxelGrid, centers: np.ndarray, radius: float):
        solid = np.zeros(len(centers), bool)
        void = np.zeros(len(centers), bool)
        for s in part.solids():
            solid |= s.evaluate(centers) <= 0
        for v in part.voids():
            void |= v.evaluate(centers) <= 0
        if part.envelope is not None:
            void |= part.envelope.evaluate(centers) > 0
        self.solid, self.void = solid & ~void, void
        self.free = ~(self.solid | self.void)
        if not self.free.any():
            raise ValueError("interfaces leave no free voxels to design")
        self.base = self.solid.astype(float)
        self.H = density_filter(grid, radius)
        self.HT = self.H.T.tocsr()
        self.radius = radius

    @property
    def n(self) -> int:
        return int(self.free.sum())

    def filtered(self, z) -> np.ndarray:
        """Filtered density x~ before projection.  The design is x~ >= 0.5."""
        x = self.base.copy()
        x[self.free] = z
        return self.H @ x

    def __call__(self, z, beta):
        xt = self.filtered(z)
        xp, dxp = project(xt, beta)
        rho = np.where(self.free, xp, self.base)
        fd = self.free * dxp

        def chain(g):
            return (self.HT @ (g * fd))[self.free]
        return rho, chain


# ---------------------------------------------------------------------------
# Density -> shape
# ---------------------------------------------------------------------------

def _shape_at_level(part, field_values, origin, h, radius, level, blend):
    field = G.SampledField(origin, h, (level - field_values) * 2.0 * radius)
    body = G.Union([field, *part.solids()], blend=blend)
    voids = part.voids()
    if voids:
        body = G.Difference(body, G.Union(voids))
    if part.envelope is not None:
        body = G.Intersection(body, part.envelope)
    return body


def density_to_shape(part: Part, grid: VoxelGrid, filtered: np.ndarray, rho: np.ndarray,
                     radius: float, blend: float | None = None, subsample: int = 3):
    """Shape for a design, with exact interfaces.  Returns ``(shape, level)``.

    The shape is a level set of the filtered density x~, trilinearly
    interpolated between element centres, unioned with the exact interface
    solids and cut by the exact voids.  ``(level - x~) * 2r`` has the right
    sign and roughly the right scale near the surface (x~ ramps over about
    the filter diameter); it is not a true distance far from it.

    The level is chosen so the shape holds as much material as the density
    model (``sum(rho)``), measured on a ``subsample``-times finer grid.  At
    exactly 0.5, members one or two voxels thick lose their partial-voxel
    edges and the part comes out lighter and softer than what was optimized.
    """
    h = grid.h
    vol = filtered.reshape(grid.shape, order="F")
    origin = np.asarray(grid.origin, float) + 0.5 * h        # first element centre
    if part.domain.symmetry:                                 # rebuild the mirrored half
        a = "xyz".index(part.domain.symmetry)
        origin[a] = grid.origin[a] - (vol.shape[a] - 0.5) * h
        vol = np.concatenate([np.flip(vol, a), vol], axis=a)
    vol = np.pad(vol, 1)                                     # empty border closes the part
    origin = tuple(origin - h)
    k = 0.5 * h if blend is None else blend

    # Sample points filling every analysed element.
    off = (np.arange(subsample) + 0.5) / subsample - 0.5
    sub = np.stack(np.meshgrid(off, off, off, indexing="ij"), -1).reshape(-1, 3) * h
    pts = (grid.element_centers()[:, None, :] + sub[None]).reshape(-1, 3)
    target = float(np.sum(rho)) * subsample ** 3
    lo, hi = 0.02, 0.98                                      # material falls as level rises
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        n = np.count_nonzero(_shape_at_level(part, vol, origin, h, radius, mid, k).evaluate(pts) <= 0)
        lo, hi = (mid, hi) if n > target else (lo, mid)
    level = 0.5 * (lo + hi)
    return _shape_at_level(part, vol, origin, h, radius, level, k), level


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

@dataclass
class GenerationResult:
    part: Part
    shape: G.Shape            # the generated design, as a regular Shape
    rho: np.ndarray           # final element densities on the analysis grid
    initial: Evaluation
    final: Evaluation
    design_map: DesignMap
    history: list = field(default_factory=list)
    converged: bool = False
    message: str = ""
    seconds: float = 0.0
    backend: str = ""
    level: float = 0.5        # filtered-density level the shape was cut at

    @property
    def grey(self) -> float:
        """Mean 4 rho (1 - rho) over free voxels: 0 = crisp, 1 = all grey."""
        r = self.rho[self.design_map.free]
        return float(np.mean(4 * r * (1 - r)))

    def check(self, voxel: float | None = None, backend="numpy") -> Evaluation:
        """Re-analyse the generated *shape* (not the density field) as an
        ordinary study.  This is the number to trust: it sees the smoothed
        surface and the exact holes."""
        study = self.part.to_study(self.shape)
        return verify(study, {}, voxel or self.part.domain.voxel, backend)

    def report(self) -> str:
        p = self.part
        rows = [f"Part '{p.name}' [{self.backend}]: {self.message} ({self.seconds:.0f} s, "
                f"{len(self.history)} iterations, {self.design_map.n} design voxels, "
                f"filter radius {self.design_map.radius:.2f} mm, grey {self.grey:.3f}, "
                f"surface at level {self.level:.2f})",
                "", "Responses (initial uniform density -> generated):"]
        for k in self.final.responses:
            a = self.initial.peaks.get(k, self.initial.responses[k])
            b = self.final.peaks.get(k, self.final.responses[k])
            rows.append(f"  {k:<22s} {a:10.4g} -> {b:10.4g}")
        if p.constraints:
            rows += ["", "Constraints:"]
            for c in p.constraints:
                v = self.final.peaks.get(c.response.label, self.final.responses[c.response.label])
                ok = _violation(c, v) <= 0.02
                rows.append(f"  [{'OK ' if ok else 'VIOLATED'}] {c.response.label} = {v:.4g} "
                            f"{c.sense} {c.limit:g}")
        return "\n".join(rows)

    def to_dict(self) -> dict:
        return {"part": self.part.to_dict(), "final_responses": self.final.responses,
                "initial_responses": self.initial.responses, "grey": self.grey, "level": self.level,
                "message": self.message, "history": self.history, "seconds": self.seconds,
                "backend": self.backend}


def _violation(c, v) -> float:
    return (v - c.limit) / abs(c.limit) if c.sense == "<=" else (c.limit - v) / abs(c.limit)


def _initial_fraction(part, an, dm) -> float:
    """Start from the density that meets a mass/volume budget, if there is one."""
    for c in part.constraints:
        if isinstance(c.response, (Mass, Volume)) and c.sense == "<=":
            lab = c.response.label
            empty = an.run_density(dm(np.zeros(dm.n), 1.0)[0], gradients=False).responses[lab]
            full = an.run_density(dm(np.ones(dm.n), 1.0)[0], gradients=False).responses[lab]
            return float(np.clip((c.limit - empty) / max(full - empty, 1e-30), 0.05, 0.95))
    return 0.5


def generate(part: Part, backend: "str | AnalysisBackend" = "numpy", maxiter: int = 200,
             beta_max: float = 16.0, beta_every: int = 40, move: float = 0.2,
             tol: float = 0.01, init: float | None = None, verbose: bool = True) -> GenerationResult:
    """Topology-optimize ``part``: one density variable per free voxel.

    ``beta`` (projection sharpness) starts at 1 and doubles every
    ``beta_every`` iterations, or sooner once the design stops changing,
    up to ``beta_max``.  The MMA move limit shrinks as ``move * 4 / beta``
    once beta passes 4, which keeps the sharp-projection phase stable.  Stops when the largest change in a design variable
    falls below ``tol`` at full sharpness, or after ``maxiter``.
    """
    t0 = time.time()
    study = part.to_study()
    an = study.analysis(backend)
    disc = an.discretization
    radius = max(part.process.min_feature, 1.5 * disc.grid.h)
    dm = DesignMap(part, disc.grid, disc.centers, radius)

    obj = study.objective.response.label
    sign = -1.0 if isinstance(study.objective, Maximize) else 1.0
    has_stress = any(isinstance(r, MaxVonMises) for r in study.responses())
    z = np.full(dm.n, _initial_fraction(part, an, dm) if init is None else init)
    opt = MMA(dm.n, max(len(part.constraints), 1), 0.0, 1.0, move=move)

    beta, since_beta, history = 1.0, 0, []
    initial = f_ref = None
    converged, message = False, f"stopped at maxiter={maxiter}"
    for it in range(maxiter):
        rho, chain = dm(z, beta)
        ev = an.run_density(rho)
        if has_stress and it % 10 == 0:
            calibrate_stress(study, ev)
            ev = an.run_density(rho)
        if initial is None:
            initial, f_ref = ev, abs(ev.responses[obj]) or 1.0

        f0 = sign * ev.responses[obj] / f_ref
        df0 = chain(sign * ev.gradients[obj] / f_ref)
        if part.constraints:
            g, dg = [], []
            for c in part.constraints:
                lab, s = c.response.label, (1.0 if c.sense == "<=" else -1.0)
                g.append(s * (ev.responses[lab] / c.limit - 1.0))
                dg.append(chain(s * ev.gradients[lab] / c.limit))
        else:  # MMA needs at least one constraint: an inactive dummy
            g, dg = [-1.0], [np.zeros(dm.n)]

        z_new = opt.step(z, f0, df0, np.array(g), np.vstack(dg))
        change = float(np.abs(z_new - z).max())
        z = z_new
        r = rho[dm.free]
        history.append({"iter": it, "beta": beta, "change": change,
                        "grey": float(np.mean(4 * r * (1 - r))), **ev.responses})
        if verbose:
            cons = "  ".join(f"{c.response.label}={ev.responses[c.response.label]:.4g}"
                             for c in part.constraints)
            print(f"  it {it:3d}  beta {beta:4.0f}  {obj}={ev.responses[obj]:.5g}  {cons}  "
                  f"change {change:.3f}", flush=True)

        since_beta += 1
        if beta < beta_max and (since_beta >= beta_every or change < tol):
            beta, since_beta = min(2 * beta, beta_max), 0
            # A steep projection turns small z steps into large rho jumps.
            opt.move = move * min(1.0, 4.0 / beta)
            opt.reset()
        elif beta >= beta_max and change < tol:
            converged, message = True, f"converged (max change {change:.4f} < {tol})"
            break

    rho, _ = dm(z, beta)
    final = an.run_density(rho, gradients=False)
    if has_stress:
        calibrate_stress(study, final)
    shape, level = density_to_shape(part, disc.grid, dm.filtered(z), rho, dm.radius)
    return GenerationResult(part, shape, rho, initial, final, dm, history, converged, message,
                            time.time() - t0, final.backend, level)
