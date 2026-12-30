"""Printing a part: what overhangs, keeping it out of generated parts, and
which way up to print (theory manual §9.6).

Angles are measured from the vertical, that is from the build direction: 0
degrees is an upright wall, 90 degrees a flat ceiling.  A surface that faces
down *overhangs* when it leans over by more than the limit, 45 degrees
unless you say otherwise.

* ``OverhangFilter``: the density stage's limit (``Process(build="+z",
  max_overhang=45)``), Langelaar's additive manufacturing filter.
* ``overhangs(design, build)``: measures a finished surface, any shape's.
* ``print_orientations(design)``: the six ways to lay the part on the plate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np

from . import kernels
from .errors import ModelError
from .geometry import Offset, Shape
from .interfaces import _axis
from .materials import AXES, OrthotropicMaterial

DIRECTIONS = ("+x", "-x", "+y", "-y", "+z", "-z")
DEFAULT_OVERHANG = 45.0    # degrees from the vertical, where nothing else was asked
TOLERANCE = 5.0            # degrees past the limit that ``overhangs`` lets pass
FIRST_LAYER = 0.3          # mm: a face this close to the plate rests on it

# The filter's smooth maximum and minimum (Langelaar 2016, 2017).
P_HELD = 40.0
Q_HELD = P_HELD + np.log(5.0) / np.log(0.5)      # five equal voxels of 0.5 hold up 0.5
EPS_MIN = 1e-4 / 4.0                              # his epsilon, 1e-4, is 4 c
P_SOLIDS, ROUND = 8.0, 0.05                       # the measure of unsupported solids (9.9)


# ---------------------------------------------------------------------------
# The density stage
# ---------------------------------------------------------------------------

class OverhangFilter:
    """Langelaar's additive manufacturing filter on a density grid.

    Layer by layer from the plate up, a voxel can be no denser than the
    densest of the five below it (the one underneath and its four
    neighbours): on cubic voxels, an overhang of at most 45 degrees.
    ``print(x)`` maps a blueprint density to the printed one and
    ``pull_back`` its sensitivities, exactly.

    * ``solid`` voxels (bosses, pads) are always there, and hold up what is
      above them.  ``unsupported`` measures how many of them have nothing
      underneath, for the optimizer to bring down.  Those that nothing can
      hold up, because the space below them must stay empty, are left out
      of it and listed in ``unsupportable``.
    * The plate is under the lowest layer that may hold material at all: the
      design space's own bottom, wherever the domain begins.
    * A mirror plane that contains the build direction needs nothing but the
      image voxels.  One across it makes the upper half the lower half's
      image, so every layer needs support from both sides: the filter sweeps
      towards the plane, then away from it.  The second sweep undoes nothing
      of the first: the voxel that holds one up from outside is itself held
      up by that one from inside."""

    def __init__(self, shape, build: str, solid: np.ndarray, void: np.ndarray,
                 symmetry: str | None = None):
        letter, n = _axis(build)
        self.shape, self.build, self.symmetry = tuple(shape), build, symmetry
        self.axis = AXES.index(letter)
        self.across = symmetry == letter
        kind = np.zeros(len(solid), np.int8)
        kind[solid], kind[void] = 1, 2
        # The sweeps: whether each runs from high to low index, and its first layer.
        down = [True, False] if self.across else [n[self.axis] < 0]
        self.kinds = {d: self._layers(kind, d) for d in down}
        self.base = {d: int(np.argmax((self.kinds[d] != 2).any(axis=(1, 2)))) for d in down}
        if self.across:
            self.base[False] = 0            # the mirror plane: held up by its own image
        self.directions = down
        plane = [a for a in range(3) if a != self.axis]
        self.mirrors = tuple(symmetry == AXES[a] for a in plane)
        self.args = (*self.mirrors, P_HELD, Q_HELD, EPS_MIN)

        full, held = self._exact(np.where(void, 0.0, 1.0))
        self.lost = {d: solid & (held[d] <= 0) for d in down}      # nothing can hold these up
        self._find_seats(solid)

    # -- grid order <-> layers, bottom first --------------------------------------
    def _layers(self, v, down):
        a = np.moveaxis(np.asarray(v).reshape(self.shape, order="F"), self.axis, 0)
        return np.ascontiguousarray(a[::-1] if down else a)

    def _flat(self, a, down):
        return np.moveaxis(a[::-1] if down else a, 0, self.axis).ravel(order="F")

    # -- blueprint -> print -----------------------------------------------------------
    def print(self, x: np.ndarray):
        """The printed density, and what ``pull_back`` needs."""
        tape = []
        for d in self.directions:
            a = self._layers(np.asarray(x, float), d)
            xi, s = kernels.print_sweep(a, self.kinds[d], self.base[d], *self.args)
            tape.append((d, a, xi, s))
            x = self._flat(xi, d)
        return x, tape

    def pull_back(self, g: np.ndarray, tape) -> np.ndarray:
        """dR/d(blueprint) from dR/d(printed)."""
        for d, a, xi, s in reversed(tape):
            lam = self._layers(np.asarray(g, float), d)
            g = self._flat(kernels.print_sweep_adjoint(lam, a, xi, s, self.kinds[d], self.base[d],
                                                       *self.args), d)
        return g

    def _exact(self, x):
        """The filter with the exact minimum and maximum: ``(printed,
        {direction: how well each voxel is held up})``."""
        held = {}
        for d in self.directions:
            xi, s = kernels.print_sweep_exact(self._layers(x, d), self.kinds[d], self.base[d])
            x, held[d] = self._flat(xi, d), self._flat(s, d)
        return x, held

    def printable(self, filtered: np.ndarray) -> np.ndarray:
        """``filtered`` lowered to what can be printed: for any level, its
        free voxels above that level are held up.  The solids keep the
        filtered value, which only shapes the surface next to them.  Below
        the plate's layer, where nothing can be, the field goes on as it is
        in that layer, so that the part's foot comes out flat on the plate
        (``on_plate`` does the same past the grid's edge)."""
        d = self.directions[0]
        out = np.where(self._flat(self.kinds[d], d) == 1, filtered,
                       np.minimum(filtered, self._exact(filtered)[0]))
        layers = self._layers(out, d).copy()
        layers[:self.base[d]] = layers[self.base[d]]
        return self._flat(layers, d)

    def on_plate(self, padded: np.ndarray) -> np.ndarray:
        """A whole part's sampled field with one sample added all round: the
        added layer on the plate's side repeats its neighbour."""
        v = np.moveaxis(padded, self.axis, 0).copy()
        if self.across or not self.directions[0]:
            v[0] = v[1]
        if self.directions[0]:                 # high to low; across the mirror plane, both
            v[-1] = v[-2]
        return np.moveaxis(v, 0, self.axis)

    # -- required solids ----------------------------------------------------------------
    def _find_seats(self, solid):
        """The solids that generated material has to hold up, and the five
        voxels below each (-1 past the grid)."""
        ids = np.arange(len(solid)).reshape(self.shape, order="F")
        mine, below = [], []
        for d in self.directions:
            need = np.flatnonzero(solid & ~self.lost[d])
            at = np.stack(np.unravel_index(need, self.shape, order="F"), 1)
            layer = self.shape[self.axis] - 1 - at[:, self.axis] if d else at[:, self.axis]
            need, at = need[layer > self.base[d]], at[layer > self.base[d]]
            at[:, self.axis] += 1 if d else -1
            around = []
            for a, step in [(0, 0)] + [(a, s) for a in range(3) if a != self.axis for s in (-1, 1)]:
                n = at.copy()
                n[:, a] += step
                if self.symmetry == AXES[a]:
                    n[n[:, a] < 0, a] = 0                    # the image of the first voxel
                ok = ((n >= 0) & (n < self.shape)).all(axis=1)
                around.append(np.where(ok, ids[tuple(np.where(ok[:, None], n, 0).T)], -1))
            around = np.stack(around, 1).reshape(-1, 5)
            on_solid = (solid[around] & (around >= 0)).any(axis=1)
            mine.append(need[~on_solid])
            below.append(around[~on_solid])
        self.seats, self.below = np.concatenate(mine), np.concatenate(below)

    def unsupported(self, rho: np.ndarray):
        """How far the required solids are from being held up, 0 to 1, near
        its worst voxel (9.9), and the derivative with respect to the
        printed density."""
        grad = np.zeros(len(rho))
        if not len(self.seats):
            return 0.0, grad
        v = np.where(self.below >= 0, rho[self.below], 0.0)
        total = (v ** P_HELD).sum(axis=1)
        s = np.minimum(total ** (1.0 / Q_HELD), 1.0)
        gap = 1.0 - s
        mean = np.mean(gap ** P_SOLIDS) + ROUND ** P_SOLIDS
        value = mean ** (1.0 / P_SOLIDS)
        dgap = gap ** (P_SOLIDS - 1) * mean ** (1.0 / P_SOLIDS - 1.0) / len(s)
        live = (s < 1.0) & (total > 0)
        # As in ``kernels.print_sweep_adjoint``: shares first, no large powers.
        share = np.divide(v ** P_HELD, total[:, None], out=np.zeros_like(v), where=live[:, None])
        slope = np.divide(share, v, out=np.zeros_like(v), where=v > 0)
        w = -dgap * P_HELD / Q_HELD * s
        np.add.at(grad, self.below[self.below >= 0], (w[:, None] * slope)[self.below >= 0])
        return float(value - ROUND), grad

    def unsupportable(self, part, centers: np.ndarray, h: float) -> list[dict]:
        """The undersides of required solids that stay in the air whatever is
        designed: ``{"interfaces", "area", "center"}`` for each patch of the
        whole part, largest first."""
        from scipy.ndimage import label
        grids = [self.lost[d].reshape(self.shape, order="F") for d in self.directions]
        lost, first = grids[-1], centers.reshape(*self.shape, 3, order="F")[0, 0, 0].copy()
        if self.symmetry:                       # the whole part: the lower half is the image
            a = AXES.index(self.symmetry)
            lost = np.concatenate([np.flip(grids[0], a), lost], axis=a)
            first[a] -= self.shape[a] * h
        labels, count = label(lost, np.ones((3, 3, 3)))
        out = []
        for k in range(1, count + 1):
            pts = first + h * np.argwhere(labels == k)
            names = [i.name for i in part.interfaces
                     if (s := i.solid()) is not None and (s.evaluate(pts) <= 0).any()]
            out.append({"interfaces": names, "area": float(len(pts) * h * h),
                        "center": [float(c) for c in pts.mean(0)]})
        return sorted(out, key=lambda r: -r["area"])


# ---------------------------------------------------------------------------
# The surface
# ---------------------------------------------------------------------------

@dataclass
class PrintCheck:
    """What of a surface overhangs, printed along ``build`` (``overhangs``)."""

    build: str
    max_overhang: float       # degrees from the vertical
    tolerance: float          # degrees past it that were let pass
    area: float               # mm^2 that overhang
    plate_area: float         # mm^2 that rest on the plate
    # Each connected overhanging patch, largest first: area (mm^2), center,
    # steepest (degrees), reach (mm from its edge to its innermost point: a
    # bridge of span s has reach s / 2), island (it starts in mid-air).
    patches: list = field(default_factory=list)
    islands: int = 0          # places, patches or points, that start in mid-air
    unsupportable: list = field(default_factory=list)   # generate's: ``OverhangFilter.unsupportable``

    @property
    def largest(self) -> float:
        """The largest patch's area, mm^2."""
        return self.patches[0]["area"] if self.patches else 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    def report(self, most: int = 5) -> str:
        rows = [f"Printed along {self.build}: {self.area:.4g} mm^2 overhang by more than "
                f"{self.max_overhang:g} degrees from the vertical (+{self.tolerance:g} tolerance), "
                f"in {len(self.patches)} patch(es); {self.plate_area:.4g} mm^2 on the plate"]
        for p in self.patches[:most]:
            x, y, z = p["center"]
            rows.append(f"  {p['area']:8.4g} mm^2 at ({x:.1f}, {y:.1f}, {z:.1f}), up to "
                        f"{p['steepest']:.0f} degrees, {p['reach']:.2g} mm from its edge at most"
                        + ("; STARTS IN MID-AIR" if p["island"] else ""))
        if len(self.patches) > most:
            rest = self.patches[most:]
            rows.append(f"  and {len(rest)} smaller, {sum(p['area'] for p in rest):.3g} mm^2 in all")
        if self.islands:
            rows.append(f"  {self.islands} place(s) start in mid-air")
        for u in self.unsupportable:
            x, y, z = u["center"]
            rows.append(f"  {', '.join(u['interfaces'])}: about {u['area']:.3g} mm^2 of required solid at "
                        f"({x:.1f}, {y:.1f}, {z:.1f}) has space below it that must stay empty: no "
                        "design can hold it up")
        return "\n".join(rows)


def _surface(design, domain, values, resolution):
    """``design`` as a triangle mesh."""
    from .backends import TriMesh, realize
    from .study import Study
    from .topology import GenerationResult
    if isinstance(design, TriMesh):
        return design
    if isinstance(design, GenerationResult):
        design, domain = design.shape, domain or design.part.domain
    elif isinstance(design, Study):
        design, domain, values = (design.geometry, domain or design.domain,
                                  design.initial_values() | (values or {}))
    if not isinstance(design, Shape):
        raise ModelError("overhangs measures a mesh, a shape, a Study or a generate result, "
                         f"not {type(design).__name__}")
    if domain is None:
        raise ModelError("overhangs needs the shape's domain: overhangs(shape, build, domain=part.domain)")
    resolution = resolution or min(1.0, domain.voxel / 2)
    # Samples exactly on the surface, as where two boxes touch, would leave a
    # double skin inside the part: a hair of growth puts them inside it.
    return realize(Offset(design, 1e-4 * resolution), values or {}, domain, resolution=resolution)


def overhangs(design, build: str, max_overhang: float = DEFAULT_OVERHANG, *, domain=None,
              values: dict | None = None, resolution: float | None = None,
              tolerance: float = TOLERANCE, first_layer: float = FIRST_LAYER) -> PrintCheck:
    """The surface of ``design`` that overhangs when printed along ``build``.

    ``design`` is a mesh (``realize``), a ``Shape`` with its ``domain``, a
    ``Study`` (at ``values``) or a ``generate`` result; shapes are meshed
    every ``resolution`` mm (default half a voxel, 1 mm at most).

    A face counts when it faces down and leans more than ``max_overhang``
    degrees from the vertical, plus ``tolerance``: a surface designed at the
    limit is wavy by a few degrees.  The part stands on its own lowest point,
    and faces wholly within ``first_layer`` mm of it rest on the plate and do
    not count.  Nothing else is left out: short bridges and the roofs of
    small holes print well, so look at each patch's ``reach`` and place."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    letter, up = _axis(build)
    if not 0 <= max_overhang < 90:
        raise ModelError(f"max_overhang is an angle from the vertical, 0 to 90 degrees, not {max_overhang}")
    mesh = _surface(design, domain, values, resolution)
    # Marching cubes leaves triangles of no area; they face nowhere.
    v, f = mesh.vertices, mesh.faces
    if not len(f):
        raise ModelError("overhangs: the design is empty")
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    size = np.linalg.norm(n, axis=1)
    f, n, size = f[size > 1e-12], n[size > 1e-12], size[size > 1e-12]
    area, lean = size / 2, np.degrees(np.arcsin(np.clip(-(n @ up) / size, -1, 1)))
    height = v @ up
    height = height - height[f].min()
    on_plate = (height[f].max(axis=1) <= first_layer) & (lean > 0)
    bad = (lean > max_overhang + tolerance) & ~on_plate

    # Patches: overhanging faces joined through their edges.
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(f)), 3)
    ids = np.unique(edges, axis=0, return_inverse=True)[1].ravel()
    join = coo_matrix((np.ones(len(ids)), (owner, ids))).tocsr()
    mine = np.flatnonzero(bad)
    count, label = connected_components(join[mine] @ join[mine].T, directed=False) if len(mine) else (0, [])

    # A low point with no surface below it starts in mid-air; ``lowest`` is
    # each vertex's lowest neighbour.
    a, b = np.concatenate([edges, edges[:, ::-1]]).T
    lowest = np.full(len(v), np.inf)
    np.minimum.at(lowest, a, height[b])
    flat = 1e-6 * max(height.max(), 1.0)
    uses = np.bincount(ids, weights=bad[owner].astype(float))   # overhanging faces per edge
    in_patch, patches = np.zeros(len(v), bool), []
    for k in range(count):
        faces = mine[label == k]
        verts = np.unique(f[faces])
        in_patch[verts] = True
        rim = (uses[ids] == 1) & np.isin(owner, faces)
        mid = v[f[faces]].mean(axis=1)
        w = area[faces]
        reach = float(cKDTree(v[edges[rim]].mean(axis=1)).query(mid)[0].max()) if rim.any() else 0.0
        patches.append({"area": float(w.sum()), "center": [float(c) for c in w @ mid / w.sum()],
                        "steepest": float(lean[faces].max()), "reach": reach,
                        "island": bool(lowest[verts].min() >= height[verts].min() - flat
                                       and height[verts].min() > first_layer)})
    patches.sort(key=lambda p: -p["area"])
    facing = np.zeros(len(v))
    np.add.at(facing, f.ravel(), np.repeat(n @ up, 3))
    points = (lowest > height + flat) & np.isfinite(lowest) & (height > first_layer) & (facing < 0) & ~in_patch
    return PrintCheck(build, float(max_overhang), float(tolerance), float(area[bad].sum()),
                      float(area[on_plate].sum()), patches,
                      sum(p["island"] for p in patches) + int(points.sum()))


def check_print(part, shape, design_map) -> PrintCheck | None:
    """``overhangs`` of a generated ``shape`` as its part's ``Process`` asks,
    or None if that has no build direction.  ``design_map``: the density
    stage's (``topology.DesignMap``)."""
    p = part.process
    if p.build is None:
        return None
    check = overhangs(shape, p.build, p.max_overhang or DEFAULT_OVERHANG, domain=part.domain)
    if design_map.support is not None:
        check.unsupportable = design_map.support.unsupportable(part, design_map.centers, design_map.grid.h)
    return check


# ---------------------------------------------------------------------------
# Which way up
# ---------------------------------------------------------------------------

@dataclass
class PrintOrientations:
    """The six ways to print a design (``print_orientations``), best first."""

    rows: list          # of dicts: build, overhang, largest, islands, failure_index,
                        # feasible, responses, overhang_rank, strength_rank, check
    voxel: float        # mm, the grid of the analyses

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, k):
        return self.rows[k]

    def report(self) -> str:
        out = [f"Print orientations (analysed at {self.voxel:g} mm; overhang rank / strength rank):",
               "  build  overhang  largest patch  in mid-air  failure index  limits"]
        for r in self.rows:
            out.append(f"  {r['build']:<5s} {r['overhang']:6.0f} mm^2 {r['largest']:9.0f} mm^2 {r['islands']:11d}"
                       f" {r['failure_index']:14.3f}  {'met' if r['feasible'] else 'NOT MET':<8s}"
                       f"({r['overhang_rank']} / {r['strength_rank']})")
        return "\n".join(out)


def print_orientations(design, values: dict | None = None, *, max_overhang: float | None = None,
                       voxel: float | None = None, backend="auto", check_tol: float = 0.02,
                       **overhang_options) -> PrintOrientations:
    """Rank the six axis directions to print a finished ``design`` in (a
    ``generate`` result, or a ``Study`` at ``values``), by overhanging area
    and by failure index with the layers turned to match.

    The design does not change; only the material's axis 3 follows the
    build direction.  Its axis 1, the rasters, stays where it is if it can,
    else it takes the old build axis.  Up and down are the same to the
    layers, so a printed material costs three analyses on the ``voxel`` grid
    (default the study's own) and an isotropic one a single analysis.  The
    failure index is the study's own ``MaxFailureIndex`` if it has one, so
    that it leaves the same margins out, else one over the whole part.

    Order: the study's limits met (within ``check_tol``) and the index below
    1 first, then the least overhang, then the lowest index."""
    from .limits import over_limit
    from .optimize import verify
    from .responses import MaxFailureIndex
    from .topology import GenerationResult, _value
    if isinstance(design, GenerationResult):
        limit = design.part.process.max_overhang
        study = design.part.to_study(design.shape)
    else:
        limit, study = None, design
    values = study.initial_values() | (values or {})
    index = next((r for r in study.responses() if isinstance(r, MaxFailureIndex)), None)
    if index is None:
        index = MaxFailureIndex(name="failure_index")
        study = replace(study, monitor=[*study.monitor, index])
    voxel = float(voxel or study.domain.voxel)
    printed = isinstance(study.material, OrthotropicMaterial)
    mesh = _surface(study, None, values, overhang_options.pop("resolution", None))

    runs = {}
    for axis in AXES if printed else AXES[:1]:
        material = study.material
        if printed and axis != material.axes[2]:
            raster = material.axes[0] if material.axes[0] != axis else material.axes[2]
            material = material.oriented(raster=raster, build=axis)
        ev = verify(replace(study, material=material), values, voxel, backend)
        read = {k: _value(ev, k) for k in ev.responses}
        runs[axis] = read, all(over_limit(c, read[c.response.label]) <= check_tol
                               for c in study.constraints) and read[index.label] <= 1.0
    rows = []
    for build in DIRECTIONS:
        read, feasible = runs[build[1] if printed else AXES[0]]
        check = overhangs(mesh, build, max_overhang or limit or DEFAULT_OVERHANG, **overhang_options)
        rows.append({"build": build, "overhang": check.area, "largest": check.largest,
                     "islands": check.islands, "failure_index": read[index.label],
                     "feasible": feasible, "responses": read, "check": check})
    for name, key in (("overhang_rank", "overhang"), ("strength_rank", "failure_index")):
        for r in rows:                          # equal values share a rank
            r[name] = 1 + sum(o[key] < r[key] * (1 - 1e-9) for o in rows)
    rows.sort(key=lambda r: (not r["feasible"], r["overhang_rank"], r["strength_rank"]))
    return PrintOrientations(rows, voxel)
