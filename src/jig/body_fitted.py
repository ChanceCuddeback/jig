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

The study describes the whole part even with ``symmetry``; the whole part
is meshed and analysed, held against the rigid modes the symmetry plane
removed (``_symmetry_holds``).
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from .backends.base import Evaluation
from .errors import ModelError
from .physics.fem import VON_MISES
from .physics.tet import (TetElastic, TetMesh, boundary_faces, face_areas, face_loads, nodal_average,
                          tet10_from_tet4, triangle_functions, TRI_L, TRI_W)

AXES = {"x": 0, "y": 1, "z": 2}


@dataclass
class Validation(Evaluation):
    """An ``Evaluation`` of the exported part on 10-node tetrahedra.

    ``responses``/``peaks``: stress responses are the peak averaged nodal
    value; ``unaveraged`` holds the peak of the elements' own nodal values.
    ``mesh``: the analysed mesh; ``nodal``: per-node fields (``von_mises``,
    the largest over the load cases, and each stress response's measure);
    ``mesh_info``: sizes and the surface error; ``timings``: seconds per
    stage."""

    mesh: TetMesh | None = None
    unaveraged: dict = field(default_factory=dict)
    nodal: dict = field(default_factory=dict)
    mesh_info: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)

    def summary(self) -> str:
        lines = [f"  {k:<28s} {v:12.5g}" + (f"   (unaveraged {self.unaveraged[k]:.5g})"
                                             if k in self.unaveraged else "")
                 for k, v in self.responses.items()]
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
        cases; NaN at nodes only inclusions hold)."""
        faces, _ = boundary_faces(self.mesh)
        a, b, c, ab, bc, ca = faces.T
        tris = np.stack([np.stack(t, 1) for t in
                         ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))], 1).reshape(-1, 3)
        used, tris = np.unique(tris, return_inverse=True)
        return self.mesh.nodes[used], tris.reshape(-1, 3), self.nodal["von_mises"][used]

    def to_dict(self) -> dict:
        """The numbers, as plain data: what ``GenerationResult.to_dict`` and
        the ``validation`` event carry."""
        return {"size": self.mesh_info["size"], "responses": dict(self.responses),
                "unaveraged": dict(self.unaveraged), "mesh": dict(self.mesh_info),
                "seconds": float(sum(self.timings.values()))}


# -- geometry -----------------------------------------------------------------------

def solid(study):
    """The shape that is meshed: the part, with its inclusions."""
    from .geometry import union
    if not study.inclusions:
        return study.geometry
    return union(study.geometry, *[inc.shape for inc in study.inclusions])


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
    import pytetwild
    from .backends.contour import project_to_surface
    diag = float(np.linalg.norm(verts.max(0) - verts.min(0)))
    for v, f in interfaces:
        faces = np.concatenate([faces, f + len(verts)]).astype(np.int32)
        verts = np.concatenate([verts, v])
    with _scratch_cwd():     # fTetWild writes __tracked_surface.stl to the working directory
        nodes, tets = pytetwild.tetrahedralize(verts, faces, edge_length_abs=size,
                                               epsilon=envelope / diag, quiet=True,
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


_CWD_LOCK = threading.Lock()


@contextmanager
def _scratch_cwd():
    """Run the block in a temporary working directory (process-wide, so
    one block at a time), for libraries that write files there."""
    with _CWD_LOCK, tempfile.TemporaryDirectory(prefix="jig-") as d:
        old = os.getcwd()
        os.chdir(d)
        try:
            yield
        finally:
            os.chdir(old)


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


# -- the analysis ------------------------------------------------------------------------

def validate(study, values: dict | None = None, size: float = 1.0,
             surface_resolution: float | None = None, solver: str | None = None) -> Validation:
    """Analyse ``study``'s shape at ``values`` on 10-node tetrahedra of target
    edge ``size`` mm (module docstring).  ``surface_resolution``: the
    spacing the surface is contoured at, ``size / 2`` by default."""
    from .physics.discretize import load_case_names
    from .physics.sparse import pardiso_start
    from .responses import (Compliance, Displacement, Mass, ReactionForce, ReactionMoment,
                            StressResponse, Volume)
    t0 = time.perf_counter()
    values = study.initial_values() | dict(values or {})
    h_m = surface_resolution or 0.5 * size
    shape = solid(study)
    verts, tris = surface_mesh(shape, values, study.domain, h_m)
    interfaces = [surface_mesh(inc.shape, values, study.domain, h_m) for inc in study.inclusions]
    t1 = time.perf_counter()
    mesh = tet_mesh(shape, values, verts, tris, size, 0.25 * h_m, interfaces)
    faces, _ = boundary_faces(mesh)
    t2 = time.perf_counter()

    # Material per element: the part's, or an inclusion's.
    E0, D_hat = study.material.elasticity()
    centroid = mesh.nodes[mesh.tets[:, :4]].mean(1)
    which = np.zeros(mesh.n_elements, int)
    mats = [E0 * D_hat]
    for i, inc in enumerate(study.inclusions):
        which[inc.shape.evaluate(centroid, values) <= 0] = i + 1
        mats.append(inc.modulus() * D_hat)
    D = np.stack(mats)[which] if study.inclusions else E0 * D_hat
    part = which == 0

    regions = _Regions(mesh, faces, size)
    ndof = 3 * mesh.n_nodes
    fixed, springs = [np.zeros(0, int)], np.zeros(ndof)
    bc_nodes = []
    for s in study.supports:
        nodes = regions.nodes(s.region)
        bc_nodes.append(nodes)
        if hasattr(s, "stiffness"):
            f = regions.faces_of(s.region)
            if len(f):
                w = _area_weights(mesh.nodes, f, hrz=True)
            else:
                w = np.zeros(mesh.n_nodes)
                w[nodes] = 1.0 / nodes.size
            springs.reshape(-1, 3)[:] += np.outer(w, s.stiffness)
            continue
        for ax in s.dofs:
            fixed.append(3 * nodes + AXES[ax])
    plane_dofs = _symmetry_holds(study, mesh, size)
    fixed = np.unique(np.concatenate(fixed + [plane_dofs]))
    cases = load_case_names(study.loads)
    F = np.zeros((len(cases), ndof))
    for ld in study.loads:
        k = cases.index(ld.case)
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

    from .physics.discretize import check_held
    check_held(mesh.nodes, np.union1d(fixed, np.flatnonzero(springs)), size, study.supports)
    loose, loose_volume = _loose_pieces(mesh, fixed, springs, F)
    if loose.size:
        fixed = np.unique(np.concatenate([fixed, (3 * loose[:, None] + np.arange(3)).ravel()]))

    with pardiso_start("single"):
        model = TetElastic(mesh, D, fixed, springs if springs.any() else None, solver=solver)
        u = model.solve(F)
    t3 = time.perf_counter()

    # Stress: Gauss values per case, averaged at the nodes over the part's elements.
    part_mesh = TetMesh(mesh.nodes, mesh.tets[part])
    gauss = [model.gauss_stress(uc)[part] for uc in u]
    in_part = np.zeros(mesh.n_nodes, bool)
    in_part[part_mesh.tets.ravel()] = True
    bc_all = np.unique(np.concatenate(bc_nodes)) if bc_nodes else np.zeros(0, int)

    vol = mesh.volumes()
    responses, peaks, unaveraged, nodal = {}, {}, {}, {}
    nodal["von_mises"] = np.max([VON_MISES.value(nodal_average(part_mesh, g)[0]) for g in gauss], 0)
    for r in study.responses():
        label = r.label
        if isinstance(r, Mass):
            responses[label] = float(vol[part].sum() * study.material.density * 1e-9)
        elif isinstance(r, Volume):
            responses[label] = float(vol[part].sum())
        elif isinstance(r, Compliance):
            ks = _cases(r, cases)
            responses[label] = float(sum(F[c] @ u[c] for c in ks))
        elif isinstance(r, Displacement):
            c = _cases(r, cases, one=True)[0]
            d = np.asarray(r.direction, float)
            d = d / np.linalg.norm(d)
            f = regions.faces_of(r.region)
            if r.point is not None:
                if len(f):
                    l = face_loads(mesh.nodes, f, _remote_traction(mesh.nodes, f, r.point, d, (0, 0, 0)))
                else:
                    from .physics.discretize import remote_nodal_forces
                    nodes = regions.nodes(r.region, spread=True)   # as a RemoteLoad's
                    l = np.zeros(ndof)
                    l.reshape(-1, 3)[nodes] = remote_nodal_forces(mesh.nodes[nodes], r.point, d, (0, 0, 0))
            else:
                if len(f):
                    w = _area_weights(mesh.nodes, f)
                else:
                    w = np.zeros(mesh.n_nodes)
                    nodes = regions.nodes(r.region, spread=True)
                    w[nodes] = 1.0 / nodes.size
                l = (w[:, None] * d).ravel()
            responses[label] = float(l @ u[c])
        elif isinstance(r, (ReactionForce, ReactionMoment)):
            c = _cases(r, cases, one=True)[0]
            d = np.asarray(r.direction, float)
            d = d / np.linalg.norm(d)
            nodes = regions.nodes(r.region)
            x = mesh.nodes[nodes]
            w = np.zeros((mesh.n_nodes, 3))
            w[nodes] = d if not hasattr(r, "about") else np.cross(d, x - np.asarray(r.about, float))
            held = np.zeros(ndof, bool)
            held[fixed] = True
            held |= springs > 0
            if not held.reshape(-1, 3)[nodes].any():
                raise ModelError(f"region {r.region.name!r} holds no supported nodes, so it carries "
                                 "no reaction; give it a support's region")
            residual = F[c] - model.apply(u[c])
            responses[label] = float((w.ravel() * held) @ residual + r.offset)
        elif isinstance(r, StressResponse):
            measure = r.measure(study.material)
            keep = in_part.copy()
            if r.ignore_near_bcs > 0 and bc_all.size:
                from scipy.spatial import cKDTree
                dist, _ = cKDTree(mesh.nodes[bc_all]).query(mesh.nodes)
                keep &= dist > r.ignore_near_bcs
            if r.within is not None:
                keep &= r.within.evaluate(mesh.nodes) <= 0
            ks = _cases(r, cases)
            avg = np.max([measure.value(nodal_average(part_mesh, gauss[c])[0]) for c in ks], 0)
            own = np.max([measure.value(nodal_average(part_mesh, gauss[c])[1]) for c in ks], 0)
            keep_el = keep[part_mesh.tets]                               # (Ep, 10)
            avg_k = np.where(keep, avg, -np.inf)
            if not np.isfinite(avg_k).any():
                raise ModelError(f"stress response {label!r} keeps no nodes (ignore_near_bcs or within "
                                 "leaves none)")
            responses[label] = peaks[label] = float(avg_k.max())
            unaveraged[label] = float(np.where(keep_el, own, -np.inf).max())
            nodal[label] = np.where(keep, avg, np.nan)
        else:
            raise ModelError(f"validate cannot compute {r.kind} yet")
    t4 = time.perf_counter()

    surf_err = np.abs(shape.evaluate(mesh.nodes[np.unique(faces)], values))
    sym_reaction = 0.0
    if plane_dofs.size:
        sym_reaction = float(np.abs(np.stack([F[c] - model.apply(u[c]) for c in range(len(cases))])
                                    [:, plane_dofs]).max())
    return Validation(
        values=values, design=[], responses=responses, gradients={}, peaks=peaks,
        fields={}, discretization=None, backend="tet10", wrt="params",
        mesh=mesh, unaveraged=unaveraged, nodal=nodal,
        mesh_info={"size": size, "surface_resolution": h_m, "elements": mesh.n_elements,
                   "nodes": mesh.n_nodes, "unknowns": int(model.free.size),
                   "surface_error_max": float(surf_err.max()),
                   "surface_error_mean": float(surf_err.mean()),
                   "symmetry_reaction": sym_reaction,
                   "loose_pieces": int(loose_volume.size), "loose_volume": float(loose_volume.sum()),
                   "solver": model.solver},
        timings={"surface": t1 - t0, "mesh": t2 - t1, "solve": t3 - t2, "responses": t4 - t3})


def _loose_pieces(mesh: TetMesh, fixed: np.ndarray, springs: np.ndarray, F: np.ndarray):
    """Pieces of the mesh that touch no support: a generated shape can hold
    islands of material that the voxel model's void stiffness ties to the
    rest, but that would be loose in the printed part.  Returns their nodes,
    to be held still so the model is not singular (they keep their mass and
    carry no stress), and each piece's volume (mm^3).  A loose piece that
    carries a load cannot be analysed: it is refused."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    rows = mesh.tets.ravel()                                  # each node to its element's first
    cols = np.repeat(mesh.tets[:, 0], mesh.tets.shape[1])
    n = mesh.n_nodes
    _, label = connected_components(coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n, n)),
                                    directed=False)
    held = np.zeros(3 * n, bool)
    held[fixed] = True
    held |= springs > 0
    supported = np.unique(label[held.reshape(-1, 3).any(1)])
    free = ~np.isin(label, supported)
    in_element = np.zeros(n, bool)
    in_element[mesh.tets.ravel()] = True
    loose = np.flatnonzero(free & in_element)
    if not loose.size:
        return loose, np.zeros(0)
    if np.abs(F.reshape(len(F), n, 3)[:, loose]).max() > 0:
        raise ModelError("a piece of the part that carries a load touches no support: it would be "
                         "loose, so the body-fitted model cannot hold it")
    el_label = label[mesh.tets[:, 0]]
    pieces = np.unique(el_label[free[mesh.tets[:, 0]]])
    vol = mesh.volumes()
    return loose, np.array([vol[el_label == p].sum() for p in pieces])


def _symmetry_holds(study, mesh: TetMesh, size: float) -> np.ndarray:
    """With ``symmetry``, the half model holds the plane's normal
    displacement, which removes the rigid translation along the normal and
    the two rotations about axes in the plane.  The whole part analysed here
    is held against those three modes only, at three spread nodes near the
    plane; the loads and supports are symmetric (the voxel model checks
    that), so their reactions are zero up to the mesh's own asymmetry
    (``mesh_info['symmetry_reaction']``)."""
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
    return 3 * near[[p1, p2, p3]] + a


def _cases(r, cases: list, one: bool = False) -> list[int]:
    if r.case:
        if r.case not in cases:
            raise ModelError(f"response {r.label!r} asks for load case {r.case!r}; the study's "
                             f"cases are {cases}")
        return [cases.index(r.case)]
    if one and len(cases) > 1:
        raise ModelError(f"response {r.label!r}: the study has load cases {cases}; give case=...")
    return list(range(len(cases)))
