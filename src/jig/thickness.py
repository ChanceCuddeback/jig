"""Member thickness of generated shapes: how thin they get, and the shape
stage's limit on it (theory manual §11.2, after Allaire, Jouve & Michailidis
2016).

From a point of the surface, go straight into the material.  A member at
least ``t`` thick still has material at every depth up to ``t``; a thinner
one has ended, and there the signed distance ``phi`` is positive, by as much
as is missing.  Two things that end material are no thin member:

* an interface's void within its own solid: the wall round a bolt hole is as
  thick as the interface says, and only the generated surface is asked in the
  first place.  Beside a screwdriver's channel nothing says so, and a shell
  there is a thin member like any other;
* a face more than 45 degrees off facing the one looked from: an edge, where
  generated material meets the design space's wall at a slant, say.
"""

from __future__ import annotations

import numpy as np

from . import geometry as G

P_THIN = 8          # the exponent of ``MinThickness``'s mean: near its worst point
THIN_TOL = 0.1      # how much of the thickness its thinnest neck may miss
MOST_SCALE = 5.0    # of the mean, to the thinnest neck
MIN_VOXELS = 2.0    # the thinnest member, in voxels, that the stage is let use
FACING = np.cos(np.radians(45.0))      # a face this far off is an edge, not a member's other side
OPPOSITE = np.cos(np.radians(25.0))    # what ``thinnest`` reads: at its narrowest a neck's faces are parallel


class MinThickness:
    """The shape stage's thickness constraint: ``value`` <= 0 where the
    generated members are ``t`` (mm) thick, to about THIN_TOL.

    ``stage`` is the ``refine.SplineShape``.  Its samples within one sub-cell
    of the surface stand for the surface, weighted by the hat function of
    their distance (their share of its area, as in Proposition 5.1), and each
    looks ``t`` deep in steps of a sub-cell.

    The gradient moves both faces of a thin member apart.  It leaves out the
    weights' own derivative, as the stage's stress gradient does and for the
    same reason: with it, the way to have no thin member is to cut it."""

    def __init__(self, stage, t: float):
        self.stage, self.t = stage, float(t)
        d = stage.analysis.discretization
        self.w = d.grid.h / d.cells
        voids = stage.part.voids()
        self.voids = G.Union(voids) if voids else None
        solids = stage.part.solids()
        self.solids = G.Union(solids) if solids else None
        steps = max(int(np.ceil(self.t / self.w)), 2)
        self.depths = self.t * np.arange(1, steps + 1) / steps
        self.scale = 1.0                # the worst neck's shortfall over the mean's

    def thinnest(self, c: np.ndarray) -> float | None:
        """The thinnest member (mm) at the coefficients ``c`` last given to
        ``stage.phi``, or None where none is thinner than ``t``.  Read
        between opposite faces, so a slanted edge does not count."""
        seen = self._look(c)
        if seen is None:
            return None
        along, phi, out = seen[-3:]
        out = out & (along.reshape(out.shape) > OPPOSITE)
        if not out.any():
            return None
        depth = np.broadcast_to(self.depths[:, None], out.shape)
        return float((depth - phi)[out].min())

    def _look(self, c):
        """Look into the material from each sample of the generated surface:
        the samples ``on`` it, their ``share`` of its area, the points looked
        at, the generated field's part in the SDF there (``kappa``), the SDF's
        slope ``along`` the line of sight, the SDF ``phi`` (depths, samples),
        and where a member has ended (``out``)."""
        s = self.stage
        dist, slopes, size = s.generated
        on = np.flatnonzero((np.abs(dist) < self.w) & (s.kappa > 0.5))
        if not on.size:
            return None
        share = 1.0 - np.abs(dist[on]) / self.w
        normal = np.stack([g[on] / size[on] for g in slopes], 1)
        foot = s.points[on] - dist[on, None] * normal
        K = len(self.depths)
        y = (foot[None] - self.depths[:, None, None] * normal[None]).reshape(-1, 3)
        phi, kappa, along = s.look(c, y, np.broadcast_to(-normal, (K,) + normal.shape).reshape(-1, 3))
        out = (phi > 0) & (along > FACING)
        if self.voids is not None and self.solids is not None and out.any():
            out[out] = (self.voids.evaluate(y[out], s.values) > 0) | (self.solids.evaluate(y[out], s.values) > self.w)
        return on, share, y, kappa, along, phi.reshape(K, -1), out.reshape(K, -1)

    def evaluate(self, c: np.ndarray, gradient: bool = True):
        """The constraint at the coefficients ``c`` last given to
        ``stage.phi``, and its gradient on the design vector."""
        s, seen, K = self.stage, self._look(c), len(self.depths)
        if seen is None:
            return -1.0, np.zeros(s.n_design)
        on, share, y, kappa, along, phi, ended = seen
        short = np.where(ended, phi, 0.0) / self.t
        total = K * share.sum()
        mean = float(((share * short ** P_THIN).sum() / total) ** (1.0 / P_THIN))
        # A mean over the whole surface hides one neck, so it is scaled to
        # read the thinnest one, as a stress aggregate is to its peak.
        if gradient and mean > 0.0:
            necks = short * (along.reshape(K, -1) > OPPOSITE)
            self.scale = max(0.5 * (self.scale + min(necks.max() / mean, MOST_SCALE)), 1.0)
        value = self.scale * mean / THIN_TOL - 1.0
        if not gradient or mean == 0.0:
            return value, np.zeros(s.n_design)
        dphi = self.scale * share * short ** (P_THIN - 1) / (total * mean ** (P_THIN - 1) * self.t * THIN_TOL)
        near = np.zeros(len(s.points))
        near[on] = (dphi * along.reshape(K, -1)).sum(0)          # this face: y moves with it
        g = s.chain(near, 1.0)[0]
        far = np.flatnonzero((dphi.ravel() > 0) & (kappa > 0))    # the face looked through
        if far.size:
            g = g + s.chain_at(c, y[far], dphi.ravel()[far] * kappa[far])
        return value, g
