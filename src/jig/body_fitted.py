"""Body-fitted check: analyse the exported part with 10-node tetrahedra.

``validate(study, values, size)`` takes the shape the STL is written from,
meshes it with tetrahedra that follow its surface, and analyses it with the
study's material, supports, loads and responses, independently of the
voxel model that optimized it (docs/design/body-fitted-check.md):

1. **Surface.** The SDF of the part (with its inclusions) sampled at
   spacing ``h_m`` and contoured by dual contouring (Ju et al. 2002), which
   keeps sharp edges and corners (``realize_mesh``).
2. **Tetrahedra.** fTetWild (Hu et al. 2020, ``pytetwild``) within an
   envelope ``h_m / 4`` of that surface, target edge ``size``.
3. **Quadratic elements.** A node on every edge (``tet10_from_tet4``); the
   boundary nodes, corners and midside nodes, moved onto the true surface,
   so curved faces are curved in the model.  A node whose move would turn
   an element's Jacobian negative stays where it was.
4. **Boundary conditions** from the study's regions (``Region`` selectors),
   as the voxel model reads them, but consistent with the mesh:

   * ``Fixed``: every mesh node inside the selector;
   * ``Force``: a uniform traction over the region's boundary faces,
     ``F / A``, integrated into consistent nodal loads; on a region with no
     boundary faces (a line or a slab through the part), an even share per
     node, as on the voxel grid;
   * ``RemoteLoad``: the continuous form of (3.4a), a traction
     ``(F + (J^-1 M) x r) / A`` over the faces with ``J`` their polar area
     inertia, so it adds up to the force and moment exactly;
   * ``Spring``: the total stiffness spread over the faces by area (HRZ
     lumping), on the diagonal;
   * an ``Inclusion`` gives its material to the elements whose centroid is
     inside it.

5. **Responses** (``Validation``): mass and volume of the part's elements;
   compliance; mean displacement over the region's faces by area (or an
   RBE3 point); reactions from ``F - K u``; and stress responses as the
   peak **averaged nodal** value of their measure, the stress Ansys and
   OptiStruct report, outside ``ignore_near_bcs`` and inside ``within``.
   The peak of the unaveraged element values is reported beside it; their
   spread shows whether the mesh resolves the stress.

6. **Buckling** (``physics/buckling.py``, theory manual §11.4): the least
   factor on each load case's stress at which the part buckles, always
   computed for a loaded part (``Validation.buckling``).  Below 1, or below
   the study's ``min_buckling_factor``, the design fails.

7. **Other physics.**  Each physics of the study is solved in turn by the
   model its ``prepare_body_fitted`` returns, on the same mesh.  Heat
   conduction has one (``TetHeat``), and its temperature strains the
   elastic model.  What has no body-fitted model is listed in
   ``Validation.not_checked``.

The study describes the whole part even with ``symmetry``; the whole part
is meshed and analysed, held against the rigid modes that only the symmetry
plane removed (``_symmetry_holds``), so that it can buckle out of the plane.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np

from .backends.base import Evaluation
from .bodies import BodyResponse
from .errors import LoadPathError, ModelError, SolverError
from .limits import not_modelled_note, violation
from .physics.fem import VON_MISES
from .physics.tet import (TetConduction, TetElastic, TetField, TetMesh, at_gauss, boundary_faces, face_areas,
                          face_loads, face_points, nodal_average, tet10_from_tet4, thermal_load, triangle_functions,
                          TRI_L, TRI_W)
from .responses import (Compliance, Displacement, Mass, MaxFailureIndex, MaxTemperature,
                        MeanTemperature, ReactionForce, ReactionMoment, StressResponse, Volume)
from .threads import serial_blas

AXES = {"x": 0, "y": 1, "z": 2}


@dataclass
class Validation(Evaluation):
    """An ``Evaluation`` of the exported part on 10-node tetrahedra.

    ``responses``/``peaks``: stress responses are the peak averaged nodal
    value; ``unaveraged`` holds the peak of the elements' own nodal values.
    ``mesh``: the analysed mesh; ``nodal``: per-node fields (``von_mises``,
    ``failure_index`` and ``temperature`` where the study has them, the
    largest over the load cases, and each stress response's measure);
    ``mesh_info``: sizes and the surface error; ``timings``: seconds per
    stage."""

    mesh: TetMesh | None = None
    unaveraged: dict = field(default_factory=dict)
    nodal: dict = field(default_factory=dict)
    mesh_info: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    #: label -> why this check has no value for the response
    not_checked: dict = field(default_factory=dict)
    #: load case -> its buckling factor (``inf``: no mode below
    #: ``buckling.FACTOR_MAX``), or -> why there is none
    buckling: dict = field(default_factory=dict)
    buckling_unchecked: dict = field(default_factory=dict)
    min_buckling_factor: float = 1.0        # the study's

    def buckling_met(self, tol: float = 0.0) -> bool:
        """Every load case was checked for buckling and keeps the least factor
        asked for, within ``tol`` (a fraction of it), and in any case 1:
        below that the part collapses under its load."""
        return not self.buckling_unchecked and all(self._buckling_ok(f, tol) for f in self.buckling.values())

    @property
    def one_piece(self) -> bool:
        """Whether everything a support holds is joined (``mesh_info["pieces"]``)."""
        return self.mesh_info.get("pieces", 1) <= 1

    def _buckling_ok(self, factor: float, tol: float) -> bool:
        return factor >= 1 and violation(factor, self.min_buckling_factor, ">=") <= tol

    def buckling_rows(self, tol: float = 0.0) -> list[str]:
        """The factors as a report's lines, one per load case."""
        from .physics.buckling import FACTOR_MAX
        rows = []
        for case, f in self.buckling.items():
            tag = "VIOLATED" if not self._buckling_ok(f, tol) else \
                "OK " if f >= self.min_buckling_factor else "OK*"
            value = f"{f:.4g}" if np.isfinite(f) else f"none below {FACTOR_MAX:g}"
            rows.append(f"  [{tag}] buckling_factor{f'[{case}]' if case else ''} = {value} "
                        f">= {self.min_buckling_factor:g}"
                        + ("  (buckles below its load)" if f < 1 else ""))
        return rows + [f"  [NOT CHECKED] buckling_factor{f'[{case}]' if case else ''}: {why}"
                       for case, why in self.buckling_unchecked.items()]

    def summary(self) -> str:
        lines = [f"  {k:<28s} {v:12.5g}" + (f"   (unaveraged {self.unaveraged[k]:.5g})"
                                             if k in self.unaveraged else "")
                 for k, v in self.responses.items()]
        lines += [f"  OUTSIDE ITS RANGE: {w}" for w in self.warnings]
        lines += [f"  {k:<28s}   NOT CHECKED: {why}" for k, why in self.not_checked.items()]
        lines += self.buckling_rows() + not_modelled_note(self)
        i = self.mesh_info
        lines.append(f"  mesh: {i['elements']} tetrahedra, {i['unknowns']} unknowns, "
                     f"size {i['size']:g} mm; surface within {i['surface_error_max']:.3g} mm")
        if i.get("loose_pieces"):
            lines.append(f"  LOOSE: {i['loose_pieces']} piece(s), {i['loose_volume']:.4g} mm^3, touch "
                         "no support (held still, counted in the mass)")
        return "\n".join(lines)

    def surface(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The boundary of the analysed mesh, for drawing: ``(vertices (n,
        3), triangles (m, 3), von_mises (n,))``.  Each curved 6-node face
        is drawn as the four flat triangles through its midside nodes; the
        stress is the averaged nodal von Mises (the largest over the load
        cases; NaN at nodes only inclusions hold, and everywhere in a study
        without elasticity)."""
        vertices, triangles, fields = self.surface_fields()
        return vertices, triangles, fields.get("von_mises", np.full(len(vertices), np.nan))

    def surface_fields(self) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """``surface`` with every physics' field at the vertices by name:
        ``von_mises`` (MPa), ``failure_index`` and ``temperature`` (deg C), the
        largest over the load cases, where the study has them."""
        faces, _ = boundary_faces(self.mesh)
        a, b, c, ab, bc, ca = faces.T
        tris = np.stack([np.stack(t, 1) for t in
                         ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))], 1).reshape(-1, 3)
        used, tris = np.unique(tris, return_inverse=True)
        return self.mesh.nodes[used], tris.reshape(-1, 3), {
            k: self.nodal[k][used] for k in ("von_mises", "failure_index", "temperature")
            if k in self.nodal}

    def to_dict(self) -> dict:
        """The numbers, as plain data: what ``GenerationResult.to_dict`` and
        the ``validation`` event carry."""
        return {"size": self.mesh_info["size"], "responses": dict(self.responses),
                "unaveraged": dict(self.unaveraged), "mesh": dict(self.mesh_info),
                **({"not_checked": dict(self.not_checked)} if self.not_checked else {}),
                **({"buckling": {
                    "min": self.min_buckling_factor,
                    "factors": {k: f if np.isfinite(f) else None for k, f in self.buckling.items()},
                    **({"not_checked": dict(self.buckling_unchecked)} if self.buckling_unchecked else {})}}
                   if self.buckling or self.buckling_unchecked else {}),
                "seconds": float(sum(self.timings.values()))}


# -- geometry -----------------------------------------------------------------------

def solid(study):
    """The shape that is meshed: the part, with its inclusions."""
    from .geometry import union
    if not study.inclusions:
        return study.geometry
    return union(study.geometry, *[inc.shape for inc in study.inclusions])


def cut_to_domain(shape, values: dict, domain, size: float):
    """``shape`` with what lies outside the domain cut off, as the voxel grid
    cuts it.  A shape inside its domain is returned as it is, also one whose
    faces lie on the domain's."""
    from .geometry import Intersection, box_between
    from .physics.discretize import past_domain
    if past_domain(shape, values, replace(domain, cuts=()), size):
        return Intersection(shape, box_between(domain.lo, domain.hi))
    return shape


def surface_mesh(shape, values: dict, domain, h: float,
                 method: str = "dual-contouring") -> tuple[np.ndarray, np.ndarray]:
    """Closed triangle surface of ``shape`` in the domain at spacing ``h``
    (``realize_mesh``).  Dual contouring by default: it puts vertices on
    sharp edges and corners, where marching cubes bevels them (a 10 mm
    square beam meshed at 1 mm lost 2.5% of its I that way)."""
    from .backends.mesh import realize_mesh
    tri = realize_mesh(shape, values, domain, h, method)
    if len(tri.faces) == 0:
        raise ModelError("the part is empty: its SDF is positive everywhere in the domain")
    return np.asarray(tri.vertices, float), np.ascontiguousarray(tri.faces, np.int32)


def tet_mesh(shape, values: dict, verts: np.ndarray, faces: np.ndarray, size: float,
             envelope: float, interfaces: tuple = ()) -> TetMesh:
    """10-node tetrahedra of the surface ``(verts, faces)``: fTetWild with
    target edge ``size`` and envelope ``envelope`` (mm), midside nodes added,
    boundary corners projected onto ``shape``'s zero level set (Newton steps
    capped at ``size / 4``) and snapped to its sharp edges
    (``_snap_to_features``), boundary midside nodes projected from the
    middle of their corners, where that keeps every element valid.

    ``interfaces``: more closed surfaces ``(verts, faces)`` inside the solid
    (an inclusion's) for the elements to conform to.  fTetWild then keeps
    its whole background mesh, cut along every surface, and the elements
    inside ``shape`` are kept by their centroids."""
    from . import tetwild
    from .backends.contour import project_to_surface
    diag = float(np.linalg.norm(verts.max(0) - verts.min(0)))
    for v, f in interfaces:
        faces = np.concatenate([faces, f + len(verts)]).astype(np.int32)
        verts = np.concatenate([verts, v])
    # In a child process: fTetWild occasionally crashes, which would end ours (tetwild.py).
    nodes, tets = tetwild.tetrahedralize(verts, faces, edge_length_abs=size,
                                         epsilon=envelope / diag,
                                         disable_filtering=bool(interfaces))
    if interfaces:
        tets = tets[shape.evaluate(nodes[tets].mean(1), values) < 0]
    if len(tets) == 0:
        raise ModelError("fTetWild produced no tetrahedra; the surface may be too thin for "
                         f"size={size} mm")
    used = np.unique(tets)
    remap = np.full(len(nodes), -1)
    remap[used] = np.arange(used.size)
    mesh = tet10_from_tet4(nodes[used], remap[tets])
    faces6, _ = boundary_faces(mesh)
    X = mesh.nodes.copy()
    corners = np.unique(faces6[:, :3])
    X[corners] = project_to_surface(shape, values, X[corners], 0.5 * size, iters=3)
    X[corners] = _snap_to_features(shape, values, X, faces6, corners, size)
    # Planes meet off a curved surface (a fillet, or a hole's rim): back onto it.
    X[corners] = project_to_surface(shape, values, X[corners], 0.5 * size, iters=3)
    mids = faces6[:, 3:].ravel()
    ends = faces6[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    mids, first = np.unique(mids, return_index=True)
    X[mids] = project_to_surface(shape, values, 0.5 * (X[ends[first, 0]] + X[ends[first, 1]]),
                                 0.5 * size, iters=3)
    on = np.concatenate([corners, mids])
    return _move_keeping_valid(mesh, on, X[on])


# Normals further apart than this make a sharp edge (CAD's usual feature angle).
FEATURE_ANGLE = 40.0


def _snap_to_features(shape, values, X: np.ndarray, faces6: np.ndarray, corners: np.ndarray,
                      size: float) -> np.ndarray:
    """Boundary corners (already on the surface) moved onto the sharp edges
    and corners near them: each goes to the least-squares point of the
    tangent planes of its boundary faces (at their centroids projected onto
    the surface), the QEF of dual contouring (Ju et al. 2002) solved about
    the node itself.  Eigenvalues below tan^2(FEATURE_ANGLE / 2) of the
    largest are dropped, so on a face (one direction) or a smooth curve the
    node stays put; at an edge it moves onto the edge, at a corner onto
    the corner.  Moves are capped at ``size / 2``."""
    from .backends.contour import project_to_surface, sdf_gradient
    c = project_to_surface(shape, values, X[faces6[:, :3]].mean(1), 0.5 * size, iters=3)
    n = sdf_gradient(shape, values, c, 1e-4 * size)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    A = np.zeros((len(X), 3, 3))
    b = np.zeros((len(X), 3))
    for k in range(3):
        np.add.at(A, faces6[:, k], n[:, :, None] * n[:, None, :])
        np.add.at(b, faces6[:, k], n * np.einsum("ij,ij->i", n, c)[:, None])
    A, b, x0 = A[corners], b[corners], X[corners]
    w, V = np.linalg.eigh(A)
    keep = w > np.tan(np.radians(FEATURE_ANGLE / 2)) ** 2 * w[:, -1:]
    winv = np.where(keep, 1.0 / np.where(keep, w, 1.0), 0.0)
    r = b - np.einsum("kij,kj->ki", A, x0)
    step = np.einsum("kij,kj->ki", V, winv * np.einsum("kji,kj->ki", V, r))
    s = np.linalg.norm(step, axis=1, keepdims=True)
    return x0 + step * np.minimum(1.0, 0.5 * size / np.maximum(s, 1e-300))


def _valid(mesh: TetMesh, elements: np.ndarray) -> np.ndarray:
    """Elements whose Jacobian, at the Gauss points and the corners, is above
    1e-3 of the straight element's (6 times its corner volume)."""
    from .physics.tet import GAUSS_XI, shape_derivatives
    xi = np.concatenate([GAUSS_XI, [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]])
    X = mesh.nodes[mesh.tets[elements]]                                   # (E, 10, 3)
    det = np.linalg.det(np.einsum("gaj,eai->egij", shape_derivatives(xi), X))
    floor = 6e-3 * np.abs(TetMesh(mesh.nodes, mesh.tets[elements]).corner_volumes())[:, None]
    return (det > floor).all(1)


def _move_keeping_valid(mesh: TetMesh, nodes: np.ndarray, target: np.ndarray) -> TetMesh:
    """Move the boundary ``nodes`` to ``target``, and every other midside
    node to the middle of its edge's corners, so that only elements with a
    curved boundary face are curved (an element curved inside would fail
    the patch test, test_tet.py).  The moved nodes of any element that
    became invalid go half way back, up to five times, then all the way,
    until no element is invalid."""
    from .physics.tet import EDGES
    on = np.zeros(mesh.n_nodes, bool)
    on[nodes] = True
    mid = mesh.tets[:, 4:].ravel()
    ends = mesh.tets[:, EDGES].reshape(-1, 2)
    mid, first = np.unique(mid, return_index=True)
    ends = ends[first]
    inner = ~on[mid]
    mid, ends = mid[inner], ends[inner]

    X = mesh.nodes.copy()
    start = X[nodes].copy()
    pos = np.full(mesh.n_nodes, -1)
    pos[nodes] = np.arange(nodes.size)
    halvings = np.zeros(mesh.n_nodes, int)
    moved = on.copy()
    X[nodes] = target
    touched = np.flatnonzero(on[mesh.tets].any(1))
    for _ in range(100):
        X[mid] = 0.5 * (X[ends[:, 0]] + X[ends[:, 1]])
        bad = touched[~_valid(TetMesh(X, mesh.tets), touched)]
        back = np.unique(mesh.tets[bad])
        back = back[moved[back]]
        if back.size == 0:
            break
        halvings[back] += 1
        s = start[pos[back]]
        last = halvings[back] > 5
        X[back] = np.where(last[:, None], s, 0.5 * (X[back] + s))
        moved[back[last]] = False
    return TetMesh(X, mesh.tets)


# -- regions -------------------------------------------------------------------------

class _Regions:
    """Mesh nodes and boundary faces of the study's regions."""

    def __init__(self, mesh: TetMesh, faces: np.ndarray, size: float):
        self.mesh, self.faces, self.size = mesh, faces, size
        self._nodes: dict[int, np.ndarray] = {}

    def nodes(self, region, spread: bool = False) -> np.ndarray:
        """Mesh nodes inside ``region``'s selector.  A region that holds no
        mesh node (a line or a thin slab between them) takes, with
        ``spread`` (a load), the nodes within half an element of it, so the
        load is shared over the section; without (a support), only the
        nearest, so it does not hold a band the voxel model would not."""
        key = (id(region), spread)
        if key not in self._nodes:
            d = region.selector.evaluate(self.mesh.nodes)
            tol = 1e-6 + 0.01 * self.size
            if not np.any(d <= tol):
                if d.min() > 0.5 * self.size:
                    raise ModelError(f"region {region.name!r} selects no mesh nodes; enlarge its "
                                     "selector or use a smaller size")
                tol = 0.5 * self.size if spread else d.min() + 0.1 * self.size
            self._nodes[key] = np.flatnonzero(d <= tol)
        return self._nodes[key]

    def faces_of(self, region) -> np.ndarray:
        """Boundary faces whose three corners are in the region."""
        inside = np.zeros(self.mesh.n_nodes, bool)
        inside[self.nodes(region)] = True
        return self.faces[inside[self.faces[:, :3]].all(1)]

    def spread(self, region) -> np.ndarray | None:
        """Each node's share (N,) of the surface inside ``region``, none
        negative, or None if no face is in it.  Faces that its edge crosses
        count with the part inside, so that the middle of the shares is the
        region's on a coarse mesh too: a bolt's lever arm depends on it."""
        core = self.faces_of(region)
        if not len(core):
            return None
        X = self.mesh.nodes

        def normals(f):
            n = np.cross(X[f[:, 1]] - X[f[:, 0]], X[f[:, 2]] - X[f[:, 0]])
            return n / np.linalg.norm(n, axis=1)[:, None]
        # Faces that lie as those wholly inside do: not a bore's wall, for a seat round it.
        facing = np.abs(normals(self.faces) @ normals(core).T).max(1) > 0.9
        reach = np.linalg.norm(np.ptp(X[self.faces[:, :3]], axis=1), axis=1)
        d = region.selector.evaluate(X[self.faces[:, :3]].reshape(-1, 3)).reshape(-1, 3).min(1)
        f = self.faces[facing & (d <= reach)]
        # Each face is four triangles between its six nodes, and each of those 64 points.
        four = f[:, [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]].reshape(-1, 3)
        k = 8
        L = np.array([(3 * i + s, 3 * j + s) for i in range(k) for j in range(k - i)
                      for s in ((1, 2) if i + j < k - 1 else (1,))]) / (3 * k)
        L = np.column_stack([1 - L.sum(1), L])
        T = X[four]
        area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        x = np.einsum("qa,tai->tqi", L, T)
        inside = region.selector.evaluate(x.reshape(-1, 3)).reshape(x.shape[:2]) <= 1e-6 + 0.01 * self.size
        w = np.zeros(len(X))
        np.add.at(w, four, area[:, None] * (inside @ L))
        return w / w.sum()

    def own_surface(self, domain) -> np.ndarray:
        """Boundary faces that are the part's own surface: their centroids
        are not on the domain's boundary, where the part is cut off (as
        ``surface.SurfaceMeasure`` has it)."""
        c = self.mesh.nodes[self.faces[:, :3]].mean(1)
        return self.faces[np.minimum(np.abs(c - domain.lo), np.abs(c - domain.hi)).min(1) >= 1e-3 * self.size]

    def surface_of(self, region, domain) -> np.ndarray:
        """The faces of ``own_surface`` with their centroids in ``region``."""
        faces = self.own_surface(domain)
        found = faces[region.selector.evaluate(self.mesh.nodes[faces[:, :3]].mean(1)) <= 0]
        if not len(found):
            raise ModelError(f"region {region.name!r} holds no surface of the part")
        return found


def _area_weights(nodes: np.ndarray, faces: np.ndarray, hrz: bool = False) -> np.ndarray:
    """Each node's share (N,) of the faces' area, summing to 1: the integral
    of its shape function (consistent), or with ``hrz`` the HRZ lumping
    (proportional to the integral of its square), which is positive at the
    corners too."""
    N, dN = triangle_functions(TRI_L)
    X = nodes[faces]
    nA = np.cross(np.einsum("qa,fai->fqi", dN[:, :, 0], X), np.einsum("qa,fai->fqi", dN[:, :, 1], X))
    dA = np.linalg.norm(nA, axis=-1) * TRI_W                       # (F, Q)
    if hrz:
        m = np.einsum("qa,fq->fa", N ** 2, dA)
        m *= (dA.sum(1) / m.sum(1))[:, None]
    else:
        m = np.einsum("qa,fq->fa", N, dA)
    w = np.zeros(len(nodes))
    np.add.at(w, faces.ravel(), m.ravel())
    return w / w.sum()


def _remote_traction(nodes, faces, point, force, moment):
    """The traction (callable) over ``faces`` that adds up to ``force`` and,
    about ``point``, to ``moment``: the continuous form of (3.4a)."""
    N, dN = triangle_functions(TRI_L)
    X = nodes[faces]
    x = np.einsum("qa,fai->fqi", N, X).reshape(-1, 3)
    nA = np.cross(np.einsum("qa,fai->fqi", dN[:, :, 0], X), np.einsum("qa,fai->fqi", dN[:, :, 1], X))
    dA = (np.linalg.norm(nA, axis=-1) * TRI_W).ravel()
    A = dA.sum()
    c = dA @ x / A
    r = x - c
    J = (np.einsum("q,qi,qi->", dA, r, r) * np.eye(3) - np.einsum("q,qi,qj->ij", dA, r, r)) / A
    F, M = np.asarray(force, float), np.asarray(moment, float)
    Mc = M + np.cross(np.asarray(point, float) - c, F)
    a = np.linalg.lstsq(J, Mc, rcond=1e-12)[0]
    if np.linalg.norm(J @ a - Mc) > 1e-8 * max(np.linalg.norm(Mc), 1e-300):
        raise ModelError("a remote load's region is a line and cannot carry the moment along it")
    return lambda pts, n: (F + np.cross(a, np.asarray(pts) - c)) / A


# -- physics on the mesh ------------------------------------------------------------------

class MeshModel:
    """The study on its tetrahedral mesh: what a physics' body-fitted solver
    (``Physics.prepare_body_fitted``) and a response's ``check_body_fitted``
    work from.

    ``mesh``; ``regions`` (``nodes(region)``, ``faces_of(region)``); ``cases``;
    ``which`` (E,): 0 for the part's elements, i + 1 for inclusion i's;
    ``part``: the mask of the part's elements; ``solver``: the sparse solver
    to use, or None; ``mates``: the models of the study's other elastic
    bodies, by name; ``states``: the physics'
    states, (C, n), filled as they are solved; ``solvers``: state -> the
    solver that provided it."""

    def __init__(self, study, values: dict, mesh: TetMesh, faces: np.ndarray, size: float,
                 solver: str | None = None, shape=None):
        from .physics.discretize import load_case_names
        self.shape = shape                # what the mesh follows, cut to the domain
        self.study, self.values, self.mesh, self.size, self.solver = study, values, mesh, size, solver
        self.regions = _Regions(mesh, faces, size)
        self.cases = load_case_names(study.loads, study.conditions)
        centroid = mesh.nodes[mesh.tets[:, :4]].mean(1)
        self.which = np.zeros(mesh.n_elements, int)
        for i, inc in enumerate(study.inclusions):
            self.which[inc.shape.evaluate(centroid, values) <= 0] = i + 1
        self.part = self.which == 0
        self.part_mesh = TetMesh(mesh.nodes, mesh.tets[self.part])
        self.in_part = np.zeros(mesh.n_nodes, bool)
        self.in_part[self.part_mesh.tets.ravel()] = True
        self.states: dict[str, np.ndarray] = {}
        self.solvers: dict[str, object] = {}
        self.peaks: dict[str, float] = {}
        self.unaveraged: dict[str, float] = {}
        self.nodal: dict[str, np.ndarray] = {}
        self.cache: dict = {}             # what several physics and responses share
        self.mates: dict[str, MeshModel] = {}

    def per_material(self, values: list) -> np.ndarray:
        """``values[which]``: one entry for the part, then one per inclusion;
        the part's alone when there are no inclusions."""
        return np.stack(values)[self.which] if self.study.inclusions else np.asarray(values[0])

    def case_rows(self, response) -> list[int]:
        return _cases(response, self.cases, one=response.one_case)

    def region_share(self, region, hrz: bool = False) -> np.ndarray:
        """Each node's share (N,) of something spread over ``region``: over its
        boundary faces by area, or where it has none, evenly over its nodes."""
        f = self.regions.faces_of(region)
        if len(f):
            return _area_weights(self.mesh.nodes, f, hrz=hrz)
        w = np.zeros(self.mesh.n_nodes)
        nodes = self.regions.nodes(region, spread=True)
        w[nodes] = 1.0 / nodes.size
        return w


class TetElasticity:
    """``Elasticity`` on the mesh: supports, loads and springs mapped from the
    study, thermal strain from ``temperature`` if it was solved."""

    def __init__(self, physics, mm: MeshModel, alone: bool = True):
        self.physics, self.mm = physics, mm
        study, mesh, regions = mm.study, mm.mesh, mm.regions
        E0, D_hat = study.material.elasticity()
        # Material per element: the part's, or an inclusion's.
        self.mats = [E0 * D_hat] + [inc.modulus() * D_hat for inc in study.inclusions]
        self.D = mm.per_material(self.mats)
        ndof = 3 * mesh.n_nodes
        fixed, springs, self.preload = [np.zeros(0, int)], np.zeros(ndof), np.zeros((len(mm.cases), ndof))
        bc_nodes, self.ties, self.tied = [], [], np.zeros(ndof, bool)
        self.mates = [TetElasticity(physics, m, alone=False) for m in mm.mates.values()]
        for s in study.supports:
            nodes = regions.nodes(s.region)
            bc_nodes.append(nodes)
            if hasattr(s, "stiffness"):
                w = regions.spread(s.region)
                if w is None:
                    w = np.zeros(mesh.n_nodes)
                    w[nodes] = 1.0 / nodes.size
                if s.sleeve is not None:
                    bc_nodes.append(np.flatnonzero(s.sleeve.selector.evaluate(mesh.nodes) <= 0))
                if s.anchor is not None:
                    self._tie(s, w)
                    continue
                springs.reshape(-1, 3)[:] += np.outer(w, s.stiffness)
                for c, case in enumerate(mm.cases):
                    self.preload[c] += np.outer(w, s.preload_in(case)).ravel()
                continue
            for ax in s.dofs:
                fixed.append(3 * nodes + AXES[ax])
        fixed = np.unique(np.concatenate(fixed))
        F = np.zeros((len(mm.cases), ndof))
        for ld in study.loads:
            k = mm.cases.index(ld.case)
            nodes = regions.nodes(ld.region, spread=True)
            bc_nodes.append(nodes)
            f = regions.faces_of(ld.region)
            if hasattr(ld, "total"):
                if len(f):
                    A = face_areas(mesh.nodes, f).sum()
                    t = np.asarray(ld.total) / A
                    F[k] += face_loads(mesh.nodes, f, lambda x, n: np.broadcast_to(t, x.shape))
                else:
                    for i in range(3):
                        F[k, 3 * nodes + i] += ld.total[i] / nodes.size
            else:
                if len(f):
                    F[k] += face_loads(mesh.nodes, f, _remote_traction(mesh.nodes, f, ld.point,
                                                                       ld.force, ld.moment))
                else:
                    from .physics.discretize import remote_nodal_forces
                    fn = remote_nodal_forces(mesh.nodes[nodes], ld.point, ld.force, ld.moment)
                    for i in range(3):
                        F[k, 3 * nodes + i] += fn[:, i]
        self.own = TetField(mesh, self.D)
        self.fixed, self.springs, self.F = fixed, springs, F
        self.bc_nodes = np.unique(np.concatenate(bc_nodes)) if bc_nodes else np.zeros(0, int)
        self.found, self.brace, self.points = [None] * len(mm.cases), [None] * len(mm.cases), None
        if alone:
            self.points = contact_points(study, mm) if study.nonlinear else None
            base = self.points.base() if self.points else np.zeros(ndof)
            for body, b in zip([self, *self.mates], self.parts(base)):
                body.hold(b)

    def _tie(self, s, w: np.ndarray) -> None:
        """A ``Spring`` whose other end is on another body: ``w`` (N,) are the
        nodes' shares of its pull here."""
        names = list(self.mm.mates)
        if s.anchor_on.name not in names:
            raise ModelError(f"spring {s.region.name!r} is anchored on the body {s.anchor_on.name!r}, which no "
                             "contact of the study names; only the part's own springs can be anchored on a body")
        mate = self.mates[names.index(s.anchor_on.name)]
        there = mate.mm.regions.spread(s.anchor)
        if there is None:
            raise ModelError(f"region {s.anchor.name!r} holds no surface of the body {s.anchor_on.name!r}")
        mate.bc_nodes = np.append(mate.bc_nodes, np.flatnonzero(there))
        a, b = np.flatnonzero(w), np.flatnonzero(there)
        for i, k in enumerate(s.stiffness):
            if k:
                self.ties.append((i, k, (a, w[a]), names.index(s.anchor_on.name) + 1, (b, there[b])))
                self.tied[3 * a + i] = mate.tied[3 * b + i] = True
        for c, case in enumerate(self.mm.cases):
            self.preload[c] += np.outer(w, s.preload_in(case)).ravel()
            mate.preload[c] -= np.outer(there, s.preload_in(case)).ravel()

    def parts(self, x: np.ndarray) -> list[np.ndarray]:
        """What is numbered through all bodies (..., ndof), body by body."""
        return np.split(x, np.cumsum([b.own.ndof for b in [self, *self.mates]])[:-1], axis=-1)

    def hold(self, base: np.ndarray) -> None:
        """Check that something holds this body, ``base`` being what the
        contacts could (ndof,), and find what in it is loose."""
        from .physics.discretize import check_held
        mm, study, mesh = self.mm, self.mm.study, self.mm.mesh
        fixed, springs, F, ndof = self.fixed, self.springs, self.F, self.own.ndof
        base = base + self.tied
        self.plane_dofs = _symmetry_holds(study, mesh, mm.size, np.union1d(fixed, np.flatnonzero(springs + base)))
        fixed = np.union1d(fixed, self.plane_dofs)
        check_held(mesh.nodes, np.union1d(fixed, np.flatnonzero(springs + base)), mm.size, study.supports)
        held = np.zeros(ndof, bool)
        held[fixed] = True
        held |= springs + base > 0
        self.held = held.copy()           # what can carry a reaction
        loaded = np.abs(F.reshape(len(F), mesh.n_nodes, 3)).max(axis=(0, 2)) > 0
        loose, self.loose_volume = _loose_pieces(mesh, held.reshape(-1, 3).any(1), loaded)
        self.loose = loose
        if loose.size:
            fixed = np.unique(np.concatenate([fixed, (3 * loose[:, None] + np.arange(3)).ravel()]))
        self.fixed = fixed

    def solve(self, states: dict) -> dict:
        mm, mesh = self.mm, self.mm.mesh
        if "force_input" in states:
            if states["force_input"].reshape(len(self.F), -1, 3)[:, self.loose].any():
                raise LoadPathError("a piece of the part under pressure touches no support: it would be "
                                    "loose, so the body-fitted model cannot hold it")
            self.F = self.F + states["force_input"]
        self.total, self.thermal = self.F, [None] * len(self.F)     # F plus the thermal load
        if "temperature" in states:
            study, T0 = mm.study, self.physics.stress_free_temperature
            D_alpha = mm.per_material([D @ m.thermal_properties()[1] for D, m in zip(
                self.mats, [study.material, *(inc.material for inc in study.inclusions)])])
            D_alpha = np.broadcast_to(D_alpha, (mesh.n_elements, 6))
            if D_alpha.any():
                self.thermal = [(at_gauss(mesh, T) - T0)[..., None] * D_alpha[:, None]
                                for T in states["temperature"]]
                self.total = self.F + np.stack([thermal_load(mesh, s) for s in self.thermal])
        if self.points is None:
            self.model = TetElastic(mesh, self.D, self.fixed, self.springs if self.springs.any() else None,
                                    solver=mm.solver)
            u = self.model.solve(self.total)
        else:
            u = self.touch()
        self.recover(u, states)
        return {"displacement": u}

    def recover(self, u: np.ndarray, states: dict) -> None:
        """The stresses of the displacements ``u`` (C, ndof)."""
        mm = self.mm
        self.gauss = [self.own.gauss_stress(uc, t)[mm.part] for uc, t in zip(u, self.thermal)]
        at_nodes = [nodal_average(mm.part_mesh, g)[0] for g in self.gauss]
        mm.nodal["von_mises"] = np.max([VON_MISES.value(s) for s in at_nodes], 0)
        index = next((r for r in mm.study.responses() if isinstance(r, MaxFailureIndex)), None)
        if index is not None:
            measure = index.measure(mm.study.material)
            mm.nodal["failure_index"] = np.max([measure.value(s) / f for s, f in zip(
                at_nodes, _strength_left(index, mm, states))], 0)

    def touch(self) -> np.ndarray:
        """The displacements of every load case with the contacts and the
        tightened springs (``physics/contact.py``).  All bodies are solved as
        one mesh; the others keep their own share."""
        from .physics.contact import ContactProblem, Ties
        all_ = [self, *self.mates]
        for b in self.mates:
            b.total, b.thermal = b.F, [None] * len(b.F)
        n, e = ([getattr(b.mm.mesh, what) for b in all_] for what in ("n_nodes", "n_elements"))
        mesh = TetMesh(np.vstack([b.mm.mesh.nodes for b in all_]),
                       np.vstack([b.mm.mesh.tets + at for b, at in zip(all_, np.cumsum([0, *n]))]))
        D = self.D if not self.mates else np.concatenate(
            [np.broadcast_to(b.D, (m, 6, 6)) for b, m in zip(all_, e)])
        fixed = np.concatenate([b.fixed + 3 * at for b, at in zip(all_, np.cumsum([0, *n]))])
        springs, total, preload = (np.concatenate([getattr(b, what) for b in all_], -1)
                                   for what in ("springs", "total", "preload"))

        ties, start = None, 3 * np.cumsum([0, *n])
        if self.ties:
            ties = Ties([(k, [(3 * a + i, wa), (start[m] + 3 * b + i, -wb)])
                         for i, k, (a, wa), m, (b, wb) in self.ties], int(start[-1]))

        def factor(k, extra):
            if self.model is None:
                self.model = TetElastic(mesh, D, fixed, k, solver=self.mm.solver, extra=extra,
                                        links=self.points.links)
            else:
                self.model.refactor(k, extra)
            return self.model.solve
        self.model = None
        self.problem = ContactProblem(factor, lambda u: self.model.apply(u), self.points, springs,
                                      mesh.nodes, fixed, bodies=n, ties=ties)
        out = []
        for c, F in enumerate(total):
            path = self.problem.run(F, preload[c])
            self.found[c] = path.found
            # What a small move meets now: a point that slides still resists across its slide.
            self.brace[c] = self.points.symmetric(self.points.law(path.u, path.old)[1])
            out.append(path.u)
        self.together = np.stack(out)
        u, *theirs = self.parts(self.together)
        for b, ub in zip(self.mates, theirs):
            b.mm.states["displacement"], b.mm.solvers["displacement"] = ub, b
            b.recover(ub, {})
        return u

    def buckling(self, u: np.ndarray) -> tuple[dict, dict]:
        """``(factors, unchecked)`` by load case, for the displacements ``u``:
        the factor scales all the stress of the case, thermal stress too.
        With other bodies, it is that of all of them together."""
        from .physics.buckling import critical_factor
        factors, unchecked = {}, {}
        for case, uc, thermal, brace in zip(self.mm.cases, self.together if self.mates else u, self.thermal,
                                            self.brace):
            if brace is not None:           # by what still touches, as it now is
                self.problem.rebase(brace, 0.0)
                if self.ties:               # the bolts brace it too
                    solve, free = self.problem._P, self.model.free

                    def solve_free(r):
                        full = np.zeros(self.model.ndof)
                        full[free] = r
                        return solve(full)[free]
                    self.model.solve_free = solve_free
            try:
                factors[case] = critical_factor(self.model, self.model.gauss_stress(uc, thermal))
            except SolverError as e:
                unchecked[case] = str(e)
        return factors, unchecked

    def symmetry_reaction(self) -> float:
        if not self.plane_dofs.size:
            return 0.0
        u = self.mm.states["displacement"]
        return float(np.abs(np.stack([self.total[c] - self.own.apply(u[c]) for c in range(len(u))])
                            [:, self.plane_dofs]).max())


class TetSurfaceLoads:
    """``SurfaceLoads`` on the mesh: the pressures integrated over the faces
    that are the part's surface.  ``fields``: each ``SurfacePressure`` with
    its ``on_mesh``."""

    def __init__(self, mm: MeshModel, fields: list):
        self.mm, self.fields = mm, fields

    def solve(self, states: dict) -> dict:
        mm = self.mm
        F = np.zeros((len(mm.cases), 3 * mm.mesh.n_nodes))
        for c, field in self.fields:
            f = mm.regions.surface_of(c.region, mm.study.domain)
            case = getattr(c, "case", "")
            rows = [mm.cases.index(case)] if case else slice(None)
            F[rows] += face_loads(mm.mesh.nodes, f, lambda x, n: -field.at(x)[0][:, None] * n)
        return {"force_input": F}

    def warnings(self) -> list[str]:
        return [w for _, field in self.fields for w in field.warnings()]


class TetHeat:
    """``HeatConduction`` on the mesh: sources and films over their regions'
    faces by area, held temperatures at their nodes.  ``films``: each
    ``SurfaceFilm`` on the part's own surface with its ``on_mesh``."""

    def __init__(self, physics, mm: MeshModel, films: list):
        from .physics.heat import MW, FixedTemperature, HeatSource, check_sink, coldest, conditions_of, on_nodes
        self.mm, study, mesh = mm, mm.study, mm.mesh
        check_sink(study)
        k = study.material.thermal_properties()[0]
        # An inclusion's conductivity on the part's anisotropy, as on the grid.
        self.k = mm.per_material([k] + [float(inc.material.thermal_properties()[0].mean()) * k / k.max()
                                        for inc in study.inclusions])
        n = mesh.n_nodes
        self.held = np.full(n, np.nan)
        self.q, self.film, self.surface_films = np.zeros((len(mm.cases), n)), np.zeros(n), []
        source = np.zeros(n, bool)
        for c in conditions_of(study):
            if isinstance(c, FixedTemperature):
                self.held[mm.regions.nodes(c.region)] = c.temperature
            elif isinstance(c, HeatSource):
                w = mm.region_share(c.region)
                rows = [mm.cases.index(c.case)] if c.case else range(len(mm.cases))
                for r in rows:
                    self.q[r] += MW * c.power * w
                source |= w != 0
            elif on_nodes(c):
                w = MW * c.conductance * mm.region_share(c.region, hrz=True)
                self.film += w
                self.q += w * c.ambient
        self.fields = []                  # (field, faces, h dA at their points, faces' shape functions)
        for c, field in films:
            f = mm.regions.surface_of(c.region, study.domain)
            N, x, dA = face_points(mesh.nodes, f)
            h, T = (v.reshape(dA.shape) for v in field.at(x.reshape(-1, 3)))
            self.surface_films.append((f, h))
            self.q += np.bincount(f.ravel(), np.einsum("fq,qa->fa", h * T * dA, N).ravel(), minlength=n)
            self.fields.append((field, f, h * dA, N))
        self.surface_films += self.coupled_films()
        sink = ~np.isnan(self.held) | (self.film > 0)
        for f, _ in self.surface_films:
            sink[f.ravel()] = True
        # A piece no sink touches has no steady temperature: it is left at the
        # coldest imposed one, as a piece no support touches is held still.
        loose, self.loose_volume = _loose_pieces(mesh, sink, source, "a heat source", "heat sink")
        self.held[loose] = coldest(study)

    def coupled_films(self) -> list:
        """Films whose fluid's temperature is unknown too: ``(faces, h)``."""
        return []

    def warnings(self) -> list[str]:
        out, T = [], self.mm.states["temperature"].max(0)
        for field, f, hA, N in self.fields:
            out += field.warnings(float((hA * (T[f] @ N.T)).sum() / hA.sum()))
        return out

    def solve(self, states: dict) -> dict:
        fixed = np.flatnonzero(~np.isnan(self.held))
        self.model = TetConduction(self.mm.mesh, self.k, fixed, self.film if self.film.any() else None,
                                   solver=self.mm.solver, surface_films=self.surface_films)
        q = self.q + states["heat_input"] if "heat_input" in states else self.q
        T = self.model.solve(q, np.nan_to_num(self.held))
        self.mm.nodal["temperature"] = np.where(self.mm.in_part, T.max(0), np.nan)
        return {"temperature": T}


# -- the analysis ------------------------------------------------------------------------

@serial_blas()
def validate(study, values: dict | None = None, size: float = 1.0,
             surface_resolution: float | None = None, solver: str | None = None) -> Validation:
    """Analyse ``study``'s shape at ``values`` on 10-node tetrahedra of target
    edge ``size`` mm (module docstring).  ``surface_resolution``: the
    spacing the surface is contoured at, ``size / 2`` by default.

    A physics without a body-fitted solver, or a response without a
    body-fitted reading, is left out, and ``Validation.not_checked`` says
    why for each response: it is never reported as if it had been checked."""
    from .physics.base import add_states, study_physics
    from .physics.discretize import (check_placed, load_case_names, past_domain, placing_params,
                                     refuse_with_bodies)
    from .physics.sparse import pardiso_start
    t0 = time.perf_counter()
    values = study.initial_values() | dict(values or {})
    check_placed(placing_params(study), values)
    h_m = surface_resolution or 0.5 * size

    def model_of(study):
        t = time.perf_counter()
        shape = cut_to_domain(solid(study), values, study.domain, size)
        verts, tris = surface_mesh(shape, values, study.domain, h_m)
        interfaces = [surface_mesh(inc.shape, values, study.domain, h_m) for inc in study.inclusions]
        surfaced = time.perf_counter()
        mesh = tet_mesh(shape, values, verts, tris, size, 0.25 * h_m, interfaces)
        return MeshModel(study, values, mesh, boundary_faces(mesh)[0], size, solver, shape), surfaced - t
    mm, surfaced = model_of(study)
    mesh, faces, shape = mm.mesh, mm.regions.faces, mm.shape
    refuse_with_bodies(study)
    for b in study.bodies:
        mm.mates[b.name], more = model_of(b.study(study))
        surfaced += more
    mm.cases = load_case_names([*study.loads, *(ld for b in study.bodies for ld in b.loads)], study.conditions)
    for mate in mm.mates.values():
        mate.cases = mm.cases
    t2 = time.perf_counter()
    t1 = t0 + surfaced

    missing: dict[str, str] = {}        # state -> why it was not solved
    solvers = []
    physics = study_physics(study)
    with pardiso_start("single"):
        for p in physics:
            why = next((missing[s] for s in (*p.reads, *p.uses) if s in missing), None)
            model = p.prepare_body_fitted(mm) if why is None else None
            if model is None:
                why = why or f"{p.kind} has no body-fitted model"
                missing.update({s: why for s in p.provides})
                continue
            got = model.solve(mm.states)
            add_states(mm.states, got)
            mm.solvers.update({s: model for s in got})
            solvers.append(model)
    if physics and not solvers:
        raise ModelError("the body-fitted check can solve none of this study's physics "
                         f"({', '.join(p.kind for p in physics)})")
    t3 = time.perf_counter()

    elastic = mm.solvers.get("displacement")
    buckling, unchecked = {}, {}
    if isinstance(elastic, TetElasticity):
        buckling, unchecked = elastic.buckling(mm.states["displacement"])
    elif elastic is not None:
        unchecked = {c: f"{type(elastic).__name__} has no buckling model" for c in mm.cases}
    tb = time.perf_counter()

    responses, not_checked = {}, {}
    for r in study.responses():
        why = next((missing[s] for s in r.reads if s in missing), None)
        how = None if why else _implementation(type(r))
        if how is None:
            not_checked[r.label] = why or f"{r.kind} has no body-fitted reading"
        else:
            responses[r.label] = float(how(r, mm))
    t4 = time.perf_counter()

    surf_err = np.abs(shape.evaluate(mesh.nodes[np.unique(faces)], values))
    main = elastic if isinstance(elastic, TetElasticity) else solvers[0]
    loose = max((getattr(s, "loose_volume", np.zeros(0)) for s in solvers), key=np.sum)
    model = getattr(main, "model", None)
    return Validation(
        values=values, design=[], responses=responses, gradients={}, peaks=mm.peaks,
        fields={}, discretization=None, backend="tet10", wrt="params", states=mm.states,
        warnings=past_domain(study.geometry, values, study.domain, size)
        + [f"body {n!r}: {w}" for n, m in mm.mates.items()
           for w in past_domain(m.study.geometry, values, m.study.domain, size)]
        + [w for s in solvers for w in getattr(s, "warnings", list)()],
        mesh=mesh, unaveraged=mm.unaveraged, nodal=mm.nodal, not_checked=not_checked,
        buckling=buckling, buckling_unchecked=unchecked, min_buckling_factor=study.min_buckling_factor,
        mesh_info={"size": size, "surface_resolution": h_m, "elements": mesh.n_elements,
                   "nodes": mesh.n_nodes,
                   "unknowns": int(model.free.size) if model is not None else 0,
                   "surface_error_max": float(surf_err.max()),
                   "surface_error_mean": float(surf_err.mean()),
                   "symmetry_reaction": elastic.symmetry_reaction()
                   if isinstance(elastic, TetElasticity) else 0.0,
                   # Those that touch a support: more than one is no single part.
                   "pieces": int(np.unique(_piece_of_node(mesh)[mesh.tets[:, 0]]).size - loose.size),
                   "loose_pieces": int(loose.size), "loose_volume": float(loose.sum()),
                   "solver": model.solver if model is not None else ""},
        timings={"surface": t1 - t0, "mesh": t2 - t1, "solve": t3 - t2, "buckling": tb - t3,
                 "responses": t4 - tb})


# -- responses on the mesh ----------------------------------------------------------------

_READINGS: dict[type, object] = {}      # response type -> fn(response, mesh model) -> value


def reads(response_type: type):
    """Register how the body-fitted check computes a response of jig's; your
    own gives it as a method, ``check_body_fitted(self, mesh_model)``."""
    def deco(fn):
        _READINGS[response_type] = fn
        return fn
    return deco


def _implementation(response_type: type):
    """The reading defined nearest in the class's ancestry, or None.  A
    subclass that computes something else on the grid (its own ``evaluate``)
    does not inherit its parent's reading."""
    for c in response_type.__mro__:
        if c in _READINGS:
            return _READINGS[c]
        if "check_body_fitted" in vars(c):
            return c.check_body_fitted
        if "evaluate" in vars(c):
            return None
    return None


@reads(BodyResponse)
def _of_body(r, mm):
    """The response on the mesh of the body it names."""
    if r.body not in mm.mates:
        raise ModelError(f"{r.label}: the study has no body {r.body!r}; it has {list(mm.mates)}")
    mate, how = mm.mates[r.body], _implementation(type(r.response))
    value = how(r.response, mate)
    if r.response.label in mate.peaks:
        mm.peaks[r.label] = mate.peaks[r.response.label]
    if r.response.label in mate.unaveraged:
        mm.unaveraged[r.label] = mate.unaveraged[r.response.label]
    return value


@reads(Mass)
def _mass(r, mm):
    return mm.mesh.volumes()[mm.part].sum() * mm.study.material.density * 1e-9


@reads(Volume)
def _volume(r, mm):
    return mm.mesh.volumes()[mm.part].sum()


@reads(Compliance)
def _compliance(r, mm):
    F, u = mm.solvers["displacement"].F, mm.states["displacement"]
    return sum(F[c] @ u[c] for c in mm.case_rows(r)) + sum(
        m.solvers["displacement"].F[c] @ m.states["displacement"][c] for m in mm.mates.values()
        for c in mm.case_rows(r))


@reads(Displacement)
def _displacement(r, mm):
    mesh, regions = mm.mesh, mm.regions
    c = mm.case_rows(r)[0]
    d = np.asarray(r.direction, float)
    d = d / np.linalg.norm(d)
    if r.point is None:
        w = regions.spread(r.region)       # up to the region's edge, also on a coarse mesh
        l = ((mm.region_share(r.region) if w is None else w)[:, None] * d).ravel()
        return l @ mm.states["displacement"][c]
    f = regions.faces_of(r.region)
    if len(f):
        l = face_loads(mesh.nodes, f, _remote_traction(mesh.nodes, f, r.point, d, (0, 0, 0)))
    else:
        from .physics.discretize import remote_nodal_forces
        nodes = regions.nodes(r.region, spread=True)   # as a RemoteLoad's
        l = np.zeros(3 * mesh.n_nodes)
        l.reshape(-1, 3)[nodes] = remote_nodal_forces(mesh.nodes[nodes], r.point, d, (0, 0, 0))
    return l @ mm.states["displacement"][c]


@reads(ReactionForce)
@reads(ReactionMoment)
def _reaction(r, mm):
    el = mm.solvers["displacement"]
    c = mm.case_rows(r)[0]
    d = np.asarray(r.direction, float)
    d = d / np.linalg.norm(d)
    nodes = mm.regions.nodes(r.region)
    # A spring there also holds the nodes just outside, on the faces its edge crosses.
    pulled = (el.springs > 0) | el.tied
    share = mm.regions.spread(r.region) if pulled.any() else None
    if share is not None:
        nodes = np.union1d(nodes, np.flatnonzero(share * pulled.reshape(-1, 3).any(1)))
    x = mm.mesh.nodes[nodes]
    w = np.zeros((mm.mesh.n_nodes, 3))
    w[nodes] = d if not hasattr(r, "about") else np.cross(d, x - np.asarray(r.about, float))
    held = el.held
    if not held.reshape(-1, 3)[nodes].any():
        raise ModelError(f"region {r.region.name!r} holds no supported nodes, so it carries "
                         "no reaction; give it a support's region")
    residual = el.total[c] - el.own.apply(mm.states["displacement"][c])
    return (w.ravel() * held) @ residual + r.offset


def _strength_left(r, mm, states) -> list:
    """Per load case, the fraction of the strength left at each node, or 1."""
    hot = r.softening(mm.study.material)
    if hot is None or "temperature" not in states:
        return [1.0] * len(mm.cases)
    return [hot.strength_factor(T) for T in states["temperature"]]


@reads(StressResponse)
def _stress(r, mm):
    """The peak averaged nodal value of the response's measure."""
    el, mesh, label = mm.solvers["displacement"], mm.mesh, r.label
    measure = r.measure(mm.study.material)
    keep = mm.in_part.copy()
    if r.ignore_near_bcs > 0 and el.bc_nodes.size:
        from scipy.spatial import cKDTree
        dist, _ = cKDTree(mesh.nodes[el.bc_nodes]).query(mesh.nodes)
        keep &= dist > r.ignore_near_bcs
    if r.within is not None:
        keep &= r.within.evaluate(mesh.nodes) <= 0
    both = [nodal_average(mm.part_mesh, el.gauss[c]) for c in mm.case_rows(r)]
    left = [_strength_left(r, mm, mm.states)[c] for c in mm.case_rows(r)]
    avg = np.max([measure.value(a) / f for (a, _), f in zip(both, left)], 0)
    own = np.max([measure.value(b) / (f if np.ndim(f) == 0 else f[mm.part_mesh.tets])
                  for (_, b), f in zip(both, left)], 0)
    keep_el = keep[mm.part_mesh.tets]                                    # (Ep, 10)
    avg_k = np.where(keep, avg, -np.inf)
    if not np.isfinite(avg_k).any():
        raise ModelError(f"stress response {label!r} keeps no nodes (ignore_near_bcs or within "
                         "leaves none)")
    mm.peaks[label] = float(avg_k.max())
    mm.unaveraged[label] = float(np.where(keep_el, own, -np.inf).max())
    mm.nodal[label] = np.where(keep, avg, np.nan)
    return mm.peaks[label]


@reads(MeanTemperature)
def _mean_temperature(r, mm):
    return mm.region_share(r.region) @ mm.states["temperature"][mm.case_rows(r)[0]]


@reads(MaxTemperature)
def _max_temperature(r, mm):
    keep = mm.in_part.copy()
    if r.within is not None:
        keep &= r.within.evaluate(mm.mesh.nodes) <= 0
    if not keep.any():
        raise ModelError(f"{r.label}: no mesh nodes inside its shape `within`")
    mm.peaks[r.label] = float(mm.states["temperature"][mm.case_rows(r)][:, keep].max())
    return mm.peaks[r.label]


def _piece_of_node(mesh: TetMesh) -> np.ndarray:
    """For each node, the number of the connected piece of the mesh it is in."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    rows = mesh.tets.ravel()                                  # each node to its element's first
    cols = np.repeat(mesh.tets[:, 0], mesh.tets.shape[1])
    n = mesh.n_nodes
    return connected_components(coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n)),
                                directed=False)[1]


class _Skin:
    """The quadrature points on a mesh's surface: positions ``x`` (F, Q, 3),
    outward normals ``out``, areas ``dA`` (F, Q), and how far they lie outside
    the shape the mesh follows, ``off``."""

    def __init__(self, mm: MeshModel):
        from .physics.tet import TRI_L, triangle_functions
        self.mm, mesh, self.faces = mm, mm.mesh, mm.regions.faces
        self.N, self.x, self.dA = face_points(mesh.nodes, self.faces)
        X, dN = mesh.nodes[self.faces], triangle_functions(TRI_L)[1]
        out = np.cross(np.einsum("qa,fai->fqi", dN[:, :, 0], X), np.einsum("qa,fai->fqi", dN[:, :, 1], X))
        centroid = mesh.nodes[mesh.tets[:, :4]].mean(1)                       # which way is out
        every, self.owner = boundary_faces(mesh)
        assert np.array_equal(every, self.faces)
        # Each face's shape functions on its element's ten nodes.
        self.place = (mesh.tets[self.owner][:, None, :] == self.faces[:, :, None]).argmax(2)        # (F, 6)
        side = np.sign(np.einsum("fqi,fqi->fq", out, self.x - centroid[self.owner][:, None]).sum(1))
        self.out = out * (side[:, None] / np.linalg.norm(out, axis=-1))[..., None]
        self.off = np.clip(mm.shape.evaluate(self.x.reshape(-1, 3), mm.values).reshape(self.dA.shape),
                           -0.1 * mm.size, 0.1 * mm.size)

    def at(self, f: np.ndarray, N: np.ndarray):
        """Nodes (P, 6), element (P,) and its shape functions (P, 10) for face
        functions ``N`` (P, 6) on the faces ``f``."""
        local = np.zeros((len(f), 10))
        np.put_along_axis(local, self.place[f], N, 1)
        return self.faces[f], self.owner[f], local

    def nearest(self, x: np.ndarray):
        """The faces nearest to ``x`` (P, 3), and their functions there (P, 6)."""
        from scipy.spatial import cKDTree
        from .physics.tet import triangle_functions
        Q, corners = self.x.shape[1], self.mm.mesh.nodes[self.faces[:, :3]]
        _, near = cKDTree(self.x.reshape(-1, 3)).query(x, k=min(16, self.x.size // 3))
        best, face, area = np.full(len(x), np.inf), np.zeros(len(x), int), np.zeros((len(x), 3))
        for f in (near // Q).T:
            L = _on_triangle(x, corners[f])
            d = np.linalg.norm(np.einsum("pa,pai->pi", L, corners[f]) - x, axis=1)
            closer = d < best
            best[closer], face[closer], area[closer] = d[closer], f[closer], L[closer]
        return face, triangle_functions(area)[0]


def _on_triangle(x: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Area coordinates (P, 3) of the point of each triangle ``T`` (P, 3, 3)
    nearest to ``x`` (P, 3)."""
    a, b, d = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0], x - T[:, 0]
    aa, ab, bb = (a * a).sum(1), (a * b).sum(1), (b * b).sum(1)
    ad, bd = (a * d).sum(1), (b * d).sum(1)
    det = np.maximum(aa * bb - ab * ab, 1e-300)
    s, t = (bb * ad - ab * bd) / det, (aa * bd - ab * ad) / det
    out = np.stack([1 - s - t, s, t], 1)
    outside = np.flatnonzero(out.min(1) < 0)
    if outside.size:                      # then it is on one of the edges
        best = np.full(outside.size, np.inf)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            p, q = T[outside, i], T[outside, j]
            r = np.clip(((x[outside] - p) * (q - p)).sum(1) / np.maximum(((q - p) ** 2).sum(1), 1e-300), 0, 1)
            far = np.linalg.norm(p + r[:, None] * (q - p) - x[outside], axis=1)
            L = np.zeros((outside.size, 3))
            L[:, i], L[:, j] = 1 - r, r
            use = far < best
            best[use] = far[use]
            out[outside[use]] = L[use]
    return out


def contact_points(study, mm: MeshModel):
    """Where one body's surface may touch what it is against: the points of
    its boundary faces' quadrature that lie within reach and face it.  Nodes
    and elements are numbered through all bodies, the part's first."""
    from scipy.sparse import csr_matrix, vstack
    from .physics.contact import PENALTY, Points
    models = {"": mm, **mm.mates}
    start = np.cumsum([0] + [m.mesh.n_nodes for m in models.values()])
    first = np.cumsum([0] + [m.mesh.n_elements for m in models.values()])
    index, skins, rows = {n: i for i, n in enumerate(models)}, {}, []

    def skin(name):
        return skins.setdefault(name, _Skin(models[name])) if name not in skins else skins[name]

    def give(name):
        return models[name].size / (PENALTY * models[name].study.material.elasticity()[0])
    for i, c in enumerate(study.contacts):
        me = c.of.name if c.of is not None else ""
        other = c.against.name if hasattr(c.against, "supports") else None
        s, size = skin(me), models[me].size
        gap, normal = (v.reshape(s.dA.shape + v.shape[1:]) for v in c.gap(s.x.reshape(-1, 3), 1e-4 * size))
        gap = gap + s.off                                                  # of the shape, not of its mesh
        gap[np.abs(gap) < 1e-6 * size] = 0.0
        near = (gap <= (c.reach or size)) & ((s.out * normal).sum(-1) < -0.3)
        if c.within is not None:
            near &= c.within.evaluate(s.x.reshape(-1, 3)).reshape(s.dA.shape) <= 0
        f, q = np.nonzero(near)
        if not f.size:
            raise ModelError(f"contact {c.name!r}: no surface of {me or 'the part'} lies within "
                             f"{c.reach or size:g} mm of the obstacle and faces it; move one of them, or give a "
                             "larger reach")
        soft = give(me) + (give(other) if other else 0.0) + (1.0 / c.stiffness if c.stiffness else 0.0)
        n, (nodes, element, local) = f.size, s.at(f, s.N[q])
        N = csr_matrix((s.N[q].ravel(), (np.repeat(np.arange(n), 6), (start[index[me]] + nodes).ravel())),
                       shape=(n, start[-1]))
        mate, mate_local = np.full(n, -1), np.zeros((n, 10))
        if other:
            o = skin(other)
            face, No = o.nearest(s.x[f, q] - (gap - s.off)[f, q][:, None] * normal[f, q])
            nodes, mate, mate_local = o.at(face, No)
            N = N - csr_matrix((No.ravel(), (np.repeat(np.arange(n), 6), (start[index[other]] + nodes).ravel())),
                               shape=N.shape)
            mate = mate + first[index[other]]
        rows.append((N, s.dA[f, q], normal[f, q], gap[f, q], np.full(n, 1.0 / soft), np.full(n, c.friction),
                     np.full(n, i), element + first[index[me]], local, mate, mate_local))
    if not rows:                          # only tightened springs
        rows = [(csr_matrix((0, start[-1])), np.zeros(0), np.zeros((0, 3)), *[np.zeros(0)] * 4, np.zeros(0, int),
                 np.zeros((0, 10)), np.zeros(0, int), np.zeros((0, 10)))]
    N, *rest = (vstack([r[0] for r in rows]).tocsr(), *(np.concatenate([r[j] for r in rows]) for j in range(1, 11)))
    return Points(N, *rest[:8], size=mm.size, mate=rest[8], mate_local=rest[9])


def _loose_pieces(mesh: TetMesh, held: np.ndarray, loaded: np.ndarray,
                  load: str = "a load", support: str = "support"):
    """Pieces of the mesh that touch no support: a generated shape can hold
    islands of material that the voxel model's void stiffness ties to the
    rest, but that would be loose in the printed part.  Returns their nodes,
    to be held still so the model is not singular (they keep their mass and
    carry no stress), and each piece's volume (mm^3).  A loose piece that
    carries a load cannot be analysed: it is refused.  ``held`` and
    ``loaded`` are node masks; heat asks the same of its sinks and sources."""
    n, label = mesh.n_nodes, _piece_of_node(mesh)
    supported = np.unique(label[held])
    free = ~np.isin(label, supported)
    in_element = np.zeros(n, bool)
    in_element[mesh.tets.ravel()] = True
    loose = np.flatnonzero(free & in_element)
    if not loose.size:
        return loose, np.zeros(0)
    if loaded[loose].any():
        raise LoadPathError(f"a piece of the part that carries {load} touches no {support}: it would be "
                            "loose, so the body-fitted model cannot hold it")
    el_label = label[mesh.tets[:, 0]]
    pieces = np.unique(el_label[free[mesh.tets[:, 0]]])
    vol = mesh.volumes()
    return loose, np.array([vol[el_label == p].sum() for p in pieces])


def _symmetry_holds(study, mesh: TetMesh, size: float, held: np.ndarray) -> np.ndarray:
    """With ``symmetry``, the half model holds the plane's normal
    displacement, which removes the rigid translation along the normal and
    the two rotations about axes in the plane.  The whole part analysed here
    is held against those of the three that its supports (``held``: their
    DOFs) leave free, at up to three spread nodes near the plane.  A pin for
    a motion the supports stop too would brace the part against buckling out
    of the plane.  The loads and supports are symmetric (the voxel model
    checks that), so the pins' reactions are zero up to the mesh's own
    asymmetry (``mesh_info['symmetry_reaction']``)."""
    sym = study.domain.symmetry
    if not sym:
        return np.zeros(0, int)
    a = AXES[sym]
    c = 0.5 * (study.domain.lo[a] + study.domain.hi[a])
    d = np.abs(mesh.nodes[:, a] - c)
    near = np.flatnonzero(d <= d.min() + 0.1 * size)
    if near.size < 3:
        near = np.flatnonzero(d <= d.min() + 0.5 * size)
    x = mesh.nodes[near]
    p1 = np.argmax(np.linalg.norm(x - x.mean(0), axis=1))
    p2 = np.argmax(np.linalg.norm(x - x[p1], axis=1))
    t = (x[p2] - x[p1]) / max(np.linalg.norm(x[p2] - x[p1]), 1e-300)
    off = (x - x[p1]) - np.outer((x - x[p1]) @ t, t)
    p3 = np.argmax(np.linalg.norm(off, axis=1))
    pins = np.zeros(0, int)
    for pin in 3 * near[[p1, p2, p3]] + a:
        if _rigid_rank(mesh.nodes, np.r_[held, pins, pin]) > _rigid_rank(mesh.nodes, np.r_[held, pins]):
            pins = np.r_[pins, pin]
    return pins


def _rigid_rank(nodes: np.ndarray, dofs: np.ndarray) -> int:
    """How many of the six rigid motions holding ``dofs`` (3 node + axis) stops."""
    if not dofs.size:
        return 0
    dofs = np.asarray(dofs, int)
    x = nodes - nodes.mean(0)
    r = x[dofs // 3] / np.abs(x).max()
    e = np.eye(3)[dofs % 3]
    return int(np.linalg.matrix_rank(np.hstack([e, np.cross(r, e)]), tol=1e-6 * np.sqrt(dofs.size)))


def _cases(r, cases: list, one: bool = False) -> list[int]:
    if r.case:
        if r.case not in cases:
            raise ModelError(f"response {r.label!r} asks for load case {r.case!r}; the study's "
                             f"cases are {cases}")
        return [cases.index(r.case)]
    if one and len(cases) > 1:
        raise ModelError(f"response {r.label!r}: the study has load cases {cases}; give case=...")
    return list(range(len(cases)))
