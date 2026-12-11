"""NAFEMS benchmarks LE1 and LE10 on 10-node tetrahedra (NAFEMS 1990, TNSB Rev. 3).

Both are quarter elliptic rings: inner ellipse 2000 x 1000 mm, outer
3250 x 2750 mm, E = 210 GPa, nu = 0.3.  The meshes are mapped, so the
benchmarks test the element, the consistent face loads and the stress
recovery, not a mesher: hexahedra in (theta, rho, z) split into Kuhn's
tetrahedra, with every node (midside nodes included) mapped onto the ring,
so the curved edges lie on the ellipses.  Lines of constant theta join
the two ellipses straight, as NAFEMS's own mesh lines do.

Measured on 2026-12-10, sigma_yy at D (averaged nodal stress):

    LE1   (target 92.7 MPa):  -24.0%, -11.3%, -4.44%, -2.38%, -1.48%, -0.70%, -0.38%
          at 405, 1377, 5049, 11025, 19305, 42777, 75465 unknowns
    LE10  (target -5.38 MPa): -5.03%, -4.52%, -3.62%, -2.33%, -1.61%
          at 4131, 12675, 28611, 91875, 212355 unknowns
"""

import numpy as np
import pytest

from jig.physics.fem import elasticity_matrix
from jig.physics.tet import TetElastic, TetMesh, boundary_faces, box_tets, face_loads, nodal_average, tet10_from_tet4

D = elasticity_matrix(210_000.0, 0.3)


def ring(n_theta, n_rho, n_z, z0, z1):
    """The quarter ring between the ellipses, mapped from a box of
    parameters; returns the mesh and each node's parameters (theta, rho, z)."""
    p, t = box_tets((0, 0, 0), (1, 1, 1), (n_theta, n_rho, n_z))
    m = tet10_from_tet4(p, t)
    th, rho = m.nodes[:, 0] * np.pi / 2, m.nodes[:, 1]
    inner = np.stack([2000 * np.cos(th), 1000 * np.sin(th)], 1)
    outer = np.stack([3250 * np.cos(th), 2750 * np.sin(th)], 1)
    xy = (1 - rho)[:, None] * inner + rho[:, None] * outer
    z = z0 + m.nodes[:, 2] * (z1 - z0)
    return TetMesh(np.column_stack([xy, z]), m.tets).reoriented(), m.nodes


def near(x, v):
    return np.abs(x - v) < 1e-6


def le1(n):
    """Elliptic membrane, plane stress: 10 MPa outward on the outer edge.
    Modelled as a 100 mm slab held at z = 0, which is plane stress too."""
    mesh, par = ring(4 * n, 2 * n, 1, 0.0, 100.0)
    X = mesh.nodes
    fixed = np.concatenate([3 * np.flatnonzero(near(X[:, 0], 0)), 3 * np.flatnonzero(near(X[:, 1], 0)) + 1,
                            3 * np.flatnonzero(near(X[:, 2], 0)) + 2])
    faces, _ = boundary_faces(mesh)
    outer = faces[np.all(near(par[faces][:, :, 1], 1), axis=1)]
    F = face_loads(X, outer, lambda x, nrm: 10.0 * nrm)
    model = TetElastic(mesh, D, fixed)
    avg, _ = nodal_average(mesh, model.gauss_stress(model.solve(F)))
    return avg[near(X[:, 0], 2000) & near(X[:, 1], 0), 1].mean()


def le10(n):
    """Thick plate, 600 mm: 1 MPa pressure on the top face; the outer
    surface held in x and y, and in z along its mid-plane."""
    mesh, par = ring(4 * n, 2 * n, 2 * n, -300.0, 300.0)
    X, outer = mesh.nodes, near(par[:, 1], 1)
    fixed = np.concatenate([3 * np.flatnonzero(near(X[:, 0], 0)), 3 * np.flatnonzero(near(X[:, 1], 0)) + 1,
                            3 * np.flatnonzero(outer), 3 * np.flatnonzero(outer) + 1,
                            3 * np.flatnonzero(outer & near(X[:, 2], 0)) + 2])
    faces, _ = boundary_faces(mesh)
    top = faces[np.all(near(X[faces][:, :, 2], 300), axis=1)]
    F = face_loads(X, top, lambda x, nrm: -1.0 * nrm)
    model = TetElastic(mesh, D, fixed)
    avg, _ = nodal_average(mesh, model.gauss_stress(model.solve(F)))
    return avg[near(X[:, 0], 2000) & near(X[:, 1], 0) & near(X[:, 2], 300), 1].mean()


def test_nafems_le1_elliptic_membrane():
    coarse, fine = le1(4), le1(8)
    assert fine / 92.7 - 1 == pytest.approx(-0.0148, abs=0.002)        # measured -1.48%
    assert abs(fine / 92.7 - 1) < 0.02
    assert abs(fine - 92.7) < 0.5 * abs(coarse - 92.7)                 # converging


def test_nafems_le10_thick_plate():
    coarse, fine = le10(3), le10(6)
    assert fine / -5.38 - 1 == pytest.approx(-0.0233, abs=0.002)       # measured -2.33%
    assert abs(fine / -5.38 - 1) < 0.03
    assert abs(fine + 5.38) < abs(coarse + 5.38)                        # converging
