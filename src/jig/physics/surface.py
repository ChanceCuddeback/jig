"""The part's own surface on the voxel grid (theory manual §5.6).

Convection, pressure and the flow models act on the surface of the part,
wherever the design puts it.  The finite-cell model has no surface mesh, but
it has ``fill``, how full of material each sub-cell is, and the surface is
where that changes.  ``SurfaceMeasure`` turns ``fill`` into the area each
sub-cell holds, and into that area as a vector, both with their transposes.

``fill`` is the only thing it reads.  So surface physics needs no material
field of its own, works on every backend, and works for a generated shape as
for a drawn one.

A condition on the surface is a ``SurfaceFilm`` (heat) or a
``SurfacePressure`` (force).  Both are open: subclass one and return a
``SurfaceField`` to add a correlation of your own.
"""

from __future__ import annotations

import numpy as np

from ..errors import ModelError
from .base import Condition

#: Difference of fill below which a sub-cell corner holds no surface; it
#: rounds off the kink of |x| at zero.
SMOOTH = 1e-4
#: Keeps 0 / 0 out of the shares where there is no material at all.
TINY = 1e-12


class SurfaceMeasure:
    """Area of a shape's surface in each sub-cell, from its ``fill``.

    The gradient of ``fill`` is taken at the sub-cells' corners, from the
    eight sub-cells around each, and handed back to them in proportion to
    ``fill**2``: to the ones that hold material.  (In equal parts, half of a
    pressure would push on empty sub-cells, whose nodes nothing holds.)
    Across a flat face the differences add up to exactly 1, so the vector
    area is exact; the scalar area is within 0.6% on smooth surfaces and
    loses about a tenth of a sub-cell at each sharp edge (§13.1).

    The domain's own boundary is not surface: where the part is cut off by
    the domain (an end face, a symmetry plane) nothing is counted."""

    def __init__(self, disc):
        self.disc, c = disc, disc.cells
        n = np.array(disc.grid.shape)
        self.shape = tuple(int(v) for v in n * c)
        self.w = disc.grid.h / c                          # sub-cell edge, mm
        e = np.arange(disc.grid.n_elements)
        ijk = np.stack([e % n[0], (e // n[0]) % n[1], e // (n[0] * n[1])], 1)
        o = np.stack(np.meshgrid(*[np.arange(c)] * 3, indexing="ij"), -1).reshape(-1, 3)
        #: (Ne, Q, 3) index of each sub-cell along the grid's axes.
        self.index = ijk[:, None] * c + o[None]
        self._flat = np.ravel_multi_index(tuple(np.moveaxis(self.index, -1, 0)), self.shape)

    # -- (Ne, Q) <-> the sub-cells as a 3D array --------------------------------
    def to_grid(self, a: np.ndarray) -> np.ndarray:
        out = np.empty(a.size)
        out[self._flat.ravel()] = a.ravel()
        return out.reshape(self.shape)

    def from_grid(self, a: np.ndarray) -> np.ndarray:
        return a.ravel()[self._flat]

    def solid(self, fill: np.ndarray) -> np.ndarray:
        """How full of any material a sub-cell is: the part's and an
        inclusion's, between which there is no surface."""
        return fill if self.disc.incl_fill is None else fill + self.disc.incl_fill

    def check(self, fill):
        if fill.shape != self._flat.shape:
            raise ModelError("conditions on the part's own surface need a shape; the density model "
                             "has no surface.  Use optimize on a parametric shape, or give the "
                             "Convection an area so that it acts on a fixed region")

    def _differences(self, fill):
        """Jump of fill across each sub-cell corner, along x, y and z."""
        H = self.to_grid(self.solid(fill))
        out = []
        for i in range(3):
            d = H
            for a in range(3):
                d = _difference(d, a) if a == i else _average(d, a)
            out.append(d)
        return out

    def _differences_T(self, corner) -> np.ndarray:
        total = 0.0
        for i in range(3):
            d = corner[i]
            for a in range(3):
                d = _difference_T(d, a) if a == i else _average_T(d, a)
            total = total + d
        return self.from_grid(total)

    def _hand_out(self, fill, jumps: list) -> np.ndarray:
        """Give each corner's values to the sub-cells around it, in
        proportion to fill**2: (Ne, Q, len(jumps))."""
        f2 = self.to_grid(self.solid(fill)) ** 2
        mean = _mean(f2) + TINY
        return self.w ** 2 * np.stack([self.from_grid(f2 * _share(j / mean)) for j in jumps], -1)

    def _hand_out_vjp(self, fill, jumps: list, grad) -> tuple[list, np.ndarray]:
        """(d/d(each of ``jumps``), d/dfill at fixed jumps) of
        ``sum(grad * _hand_out(fill, jumps))``."""
        f = self.to_grid(self.solid(fill))
        mean = _mean(f ** 2) + TINY
        djumps, df = [], np.zeros(f.shape)
        for i, j in enumerate(jumps):
            g = self.w ** 2 * self.to_grid(grad[..., i])
            per = _share_T(g * f ** 2) / mean
            djumps.append(per)
            df += 2 * f * (g * _share(j / mean) - _mean_T(per * j / mean))
        return djumps, self.from_grid(df)

    def area(self, fill: np.ndarray) -> np.ndarray:
        """Surface area (mm^2) in each sub-cell, (Ne, Q)."""
        self.check(fill)
        size = np.sqrt(sum(d * d for d in self._differences(fill)) + SMOOTH ** 2) - SMOOTH
        return self._hand_out(fill, [size])[..., 0]

    def area_vjp(self, fill: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """d/dfill of ``sum(grad * area(fill))``, (Ne, Q)."""
        ds = self._differences(fill)
        size = np.sqrt(sum(d * d for d in ds) + SMOOTH ** 2)
        (g,), explicit = self._hand_out_vjp(fill, [size - SMOOTH], grad[..., None])
        return explicit + self._differences_T([g / size * d for d in ds])

    def vector(self, fill: np.ndarray) -> np.ndarray:
        """Surface area as a vector (mm^2) pointing into the material, which
        is the way a pressure pushes, (Ne, Q, 3)."""
        self.check(fill)
        return self._hand_out(fill, self._differences(fill))

    def vector_vjp(self, fill: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """d/dfill of ``sum(grad * vector(fill))``."""
        g, explicit = self._hand_out_vjp(fill, self._differences(fill), grad)
        return explicit + self._differences_T(g)


# One-dimensional pieces along an axis, N samples <-> the N + 1 points between
# and beyond them.  Past the ends the last sample is repeated, so no jump is
# seen there: the domain's boundary is no surface, and a symmetry plane, whose
# mirror image the repeated sample is, is handled exactly.

def _pick(n: int, axis: int, s) -> tuple:
    return tuple(s if a == axis else slice(None) for a in range(n))


def _ends(a, axis):
    n = a.ndim
    return a[_pick(n, axis, slice(0, 1))], a[_pick(n, axis, slice(-1, None))]


def _difference(a, axis):
    first, _ = _ends(a, axis)
    zero = np.zeros_like(first)
    return np.concatenate([zero, np.diff(a, axis=axis), zero], axis)


def _difference_T(d, axis):
    d = d.copy()
    for e in _ends(d, axis):
        e[...] = 0.0
    return -np.diff(d, axis=axis)


def _average(a, axis):
    first, last = _ends(a, axis)
    inner = 0.5 * (a[_pick(a.ndim, axis, slice(1, None))] + a[_pick(a.ndim, axis, slice(None, -1))])
    return np.concatenate([first, inner, last], axis)


def _average_T(d, axis):
    out = _halves(d, axis)
    for o, e in zip(_ends(out, axis), _ends(d, axis)):
        o += 0.5 * e
    return out


def _halves(d, axis):
    return 0.5 * (d[_pick(d.ndim, axis, slice(1, None))] + d[_pick(d.ndim, axis, slice(None, -1))])


def _share(d):
    """Each corner's value to the sub-cells around it, an eighth each."""
    for a in range(3):
        d = _halves(d, a)
    return d


def _share_T(x):
    for a in range(3):
        zero = np.zeros_like(_ends(x, a)[0])
        x = 0.5 * (np.concatenate([x, zero], a) + np.concatenate([zero, x], a))
    return x


def _mean(a):
    """Mean of the sub-cells around each corner."""
    for i in range(3):
        a = _average(a, i)
    return a


def _mean_T(d):
    for i in range(3):
        d = _average_T(d, i)
    return d


# ---------------------------------------------------------------------------
# Conditions on the surface
# ---------------------------------------------------------------------------

class SurfaceField:
    """Values on the surface that a condition sets, possibly from the shape
    (a nozzle's pressure follows from its contour)."""

    def values(self, fill: np.ndarray) -> tuple:
        """The condition's values at every sub-cell, each (Ne, Q)."""
        raise NotImplementedError

    def vjp(self, fill: np.ndarray, grads: tuple) -> np.ndarray | None:
        """``grads``: dR/d(each of ``values``).  Returns dR/dfill, or None if
        the values do not depend on the shape."""
        return None

    def at(self, x: np.ndarray) -> tuple:
        """The same values at points ``x`` (n, 3) of the surface, each (n,):
        what the body-fitted check integrates (``on_mesh``)."""
        raise NotImplementedError

    def warnings(self, wall: float | None = None) -> list[str]:
        """Where the run just made left the model's range.  ``wall``: a film's
        mean wall temperature, deg C."""
        return []


class Given(SurfaceField):
    """Values that do not depend on the shape."""

    def __init__(self, *values):
        self._values = values

    def values(self, fill):
        return self._values


class GivenAt(SurfaceField):
    """Values at points of the surface from a function of the points."""

    def __init__(self, fn):
        self.at = fn


class SurfaceFilm(Condition):
    """Base of the conditions through which the part's surface exchanges heat
    with a fluid.  ``surface_field`` gives the film coefficient, in
    mW/(mm^2 K) (1 W/(m^2 K) is 1e-3 of them) and zero away from its
    surface, and the fluid's temperature in deg C."""

    physics = "HeatConduction"

    def surface_field(self, disc, measure: SurfaceMeasure) -> SurfaceField:
        raise NotImplementedError(f"{self.kind} does not implement surface_field()")

    def on_mesh(self, mesh_model) -> SurfaceField | None:
        """The same film for the body-fitted check: a field that implements
        ``at``, or None if there is none (its results are then reported as
        not checked).  ``mesh_model`` is a ``body_fitted.MeshModel``."""
        return None

    def coldest(self) -> float:
        """The lowest temperature (deg C) the fluid can have: what
        ``MaxTemperature`` measures the temperature rise from."""
        raise NotImplementedError(f"{self.kind} does not implement coldest()")


class SurfacePressure(Condition):
    """Base of the conditions that push on the part's surface.
    ``surface_field`` gives the pressure in MPa, zero away from its surface;
    positive pushes into the part."""

    physics = "SurfaceLoads"

    def surface_field(self, disc, measure: SurfaceMeasure) -> SurfaceField:
        raise NotImplementedError(f"{self.kind} does not implement surface_field()")

    def on_mesh(self, mesh_model) -> SurfaceField | None:
        """As ``SurfaceFilm.on_mesh``."""
        return None


def mesh_fields(conditions: list, mesh_model) -> list | None:
    """``[(condition, its on_mesh field)]``, or None if one has none.  A
    subclass that computes something else on the grid (its own
    ``surface_field``) does not inherit its parent's ``on_mesh``."""
    out = []
    for c in conditions:
        first = next(k for k in type(c).__mro__ if "on_mesh" in vars(k) or "surface_field" in vars(k))
        field = c.on_mesh(mesh_model) if "on_mesh" in vars(first) else None
        if field is None:
            return None
        out.append((c, field))
    return out


def region_mask(disc, region, one_side: bool = False) -> np.ndarray:
    """Which sub-cells lie in ``region``, (Ne, Q).  Under symmetry the
    region must be its own mirror image: only half of the surface is there to
    be counted.  ``one_side`` also allows one wholly on the analysed side,
    where its mirror image is a second thing of its own (a channel)."""
    key = ("sub-cells", id(region))
    if key not in disc._region_cache:
        pts = disc.sub_points
        mask = region.selector.evaluate(pts) <= 0
        a = disc.symmetry_axis
        if a is not None:
            image = pts.copy()
            image[:, a] = 2.0 * disc.grid.origin[a] - image[:, a]
            there = region.selector.evaluate(image) <= 0
            if not (np.array_equal(mask, there) or (one_side and not there.any())):
                raise ModelError(f"region {region.name!r} selects surface on one side of the symmetry "
                                 "plane only; make it mirror-symmetric, or analyse the full part "
                                 "(symmetry=None)")
        if not mask.any():
            raise ModelError(f"region {region.name!r} holds no sub-cells of the grid; enlarge it")
        disc._region_cache[key] = mask.reshape(disc.grid.n_elements, -1)
    return disc._region_cache[key]
