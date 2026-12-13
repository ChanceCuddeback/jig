"""The 10-node tetrahedron (physics/tet.py) and its check against CalculiX C3D10.

The CalculiX tests always run: ``jig.calculix`` installs CalculiX from
conda-forge on first use (docs/design/standardize.md §2.5).
"""

import numpy as np
import pytest

from jig import calculix
from jig.physics.fem import elasticity_matrix
from jig.physics.tet import (GAUSS_W, GAUSS_XI, TetConduction, TetElastic, TetMesh, at_gauss, box_tets,
                             element_stiffness, thermal_load,
                             nodal_average, shape_derivatives, shape_functions, tet10_from_tet4)

D_ISO = elasticity_matrix(70_000.0, 0.33)
REF_NODES = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                      [.5, 0, 0], [.5, .5, 0], [0, .5, 0], [0, 0, .5], [.5, 0, .5], [0, .5, .5]], float)


def anisotropic_D():
    D = elasticity_matrix(70_000.0, 0.33)
    D[0, 1] = D[1, 0] = 0.9 * D[0, 1]
    D[3, 3] *= 1.2
    D[0, 5] = D[5, 0] = 3000.0           # couples normal stress and shear
    return D


def bent_mesh(n=(10, 2, 3), size=(40.0, 6.0, 8.0), wobble=0.15, seed=0, interior_only=False):
    """A box of 10-node tetrahedra whose midside nodes are moved at random:
    curved, isoparametric elements.  With ``interior_only`` the midside
    nodes on the box's faces stay on them."""
    nodes, tets = box_tets((0, 0, 0), size, n)
    mesh = tet10_from_tet4(nodes, tets)
    rng = np.random.default_rng(seed)
    move = rng.normal(0, wobble, (len(mesh.nodes) - len(nodes), 3))
    if interior_only:
        mid = mesh.nodes[len(nodes):]
        on_face = np.any((mid < 1e-9) | (mid > np.asarray(size) - 1e-9), axis=1)
        move[on_face] = 0.0
    mesh.nodes[len(nodes):] += move
    return mesh


def cantilever_bcs(mesh, length=40.0):
    X = mesh.nodes
    root = np.flatnonzero(X[:, 0] < 1e-9)
    tip = np.flatnonzero(X[:, 0] > length - 1e-9)
    F = np.zeros((2, 3 * mesh.n_nodes))
    F[0, 3 * tip + 2] = -100.0 / len(tip)
    F[1, 3 * tip + 1] = 50.0 / len(tip)
    F[1, 3 * tip + 0] = 30.0 / len(tip)
    return (3 * root[:, None] + np.arange(3)).ravel(), F


# -- the element ------------------------------------------------------------------

def test_shape_functions_interpolate_the_nodes_and_sum_to_one():
    N = shape_functions(REF_NODES)
    np.testing.assert_allclose(N, np.eye(10), atol=1e-15)
    pts = np.random.default_rng(1).dirichlet(np.ones(4), 50)[:, 1:]
    np.testing.assert_allclose(shape_functions(pts).sum(-1), 1.0, atol=1e-14)
    np.testing.assert_allclose(shape_derivatives(pts).sum(-2), 0.0, atol=1e-13)
    e = 1e-6
    for j in range(3):
        d = np.zeros(3)
        d[j] = e
        fd = (shape_functions(pts + d) - shape_functions(pts - d)) / (2 * e)
        np.testing.assert_allclose(shape_derivatives(pts)[..., j], fd, atol=1e-8)


def test_gauss_rule_integrates_quadratics_exactly():
    """Over the reference tetrahedron: 1 -> 1/6, xi -> 1/24, xi^2 -> 1/60, xi eta -> 1/120."""
    x, y, _ = GAUSS_XI.T
    assert GAUSS_W.sum() == pytest.approx(1 / 6, rel=1e-15)
    assert GAUSS_W @ x == pytest.approx(1 / 24, rel=1e-14)
    assert GAUSS_W @ x ** 2 == pytest.approx(1 / 60, rel=1e-14)
    assert GAUSS_W @ (x * y) == pytest.approx(1 / 120, rel=1e-14)


@pytest.mark.parametrize("wobble", [0.0, 0.08])
def test_element_stiffness_is_symmetric_with_six_rigid_modes(wobble):
    nodes = REF_NODES * 3.0 + np.random.default_rng(2).normal(0, wobble, (10, 3)) * (np.arange(10) >= 4)[:, None]
    K = element_stiffness(TetMesh(nodes, np.arange(10)[None]), D_ISO)[0]
    np.testing.assert_allclose(K, K.T, rtol=1e-12, atol=1e-9)
    w = np.linalg.eigvalsh(K)
    assert np.sum(np.abs(w) < 1e-8 * w.max()) == 6 and w.min() > -1e-8 * w.max()


def test_midside_nodes_are_shared_and_volume_is_exact():
    nodes, tets = box_tets((0, 0, 0), (3.0, 2.0, 1.0), (3, 2, 2))
    mesh = tet10_from_tet4(nodes, tets)
    n_edges = len(mesh.nodes) - len(nodes)
    # Euler for a tetrahedralized ball: V - E + F - T = 1
    faces = {tuple(sorted(f)) for t in tets for f in ((t[0], t[1], t[2]), (t[0], t[1], t[3]),
                                                       (t[0], t[2], t[3]), (t[1], t[2], t[3]))}
    assert len(nodes) - n_edges + len(faces) - len(tets) == 1
    assert np.all(mesh.corner_volumes() > 0)
    assert mesh.volumes().sum() == pytest.approx(6.0, rel=1e-13)


def test_inverted_elements_are_refused():
    nodes = REF_NODES.copy()
    nodes[4] = [2.0, 0.5, 0.5]                  # a midside node far outside its edge
    with pytest.raises(ValueError, match="inverted"):
        element_stiffness(TetMesh(nodes, np.arange(10)[None]), D_ISO)


# -- the patch test (Irons & Razzaque 1972) ---------------------------------------------

@pytest.mark.parametrize("D", [D_ISO, anisotropic_D()], ids=["isotropic", "anisotropic"])
def test_patch_test_reproduces_a_linear_field_exactly(D):
    """Boundary nodes moved by u = A x + c, no load: every node follows the
    field and every Gauss point carries D eps."""
    mesh = bent_mesh(n=(3, 3, 3), size=(3.0, 3.0, 3.0), wobble=0.0)
    patch_test(mesh, D, tol=1e-12)


def test_patch_test_on_curved_elements_is_passed_to_quadrature_error():
    """With curved edges, grad N det J is cubic and the 4-point rule exact
    to degree 2, so the patch test holds only approximately (CalculiX's
    C3D10 integrates the same way).  The error grows as the square of the
    curvature: measured 1.8e-6, 7.1e-6 and 4.4e-5 of the largest
    displacement for interior midside nodes moved by 1.6%, 3.2% and 8.0%
    of a 1 mm edge on average (1.7e-15 on straight elements)."""
    mesh = bent_mesh(n=(3, 3, 3), size=(3.0, 3.0, 3.0), wobble=0.02, interior_only=True)
    patch_test(mesh, D_ISO, tol=1.5e-5 * 0.034, stress_tol=None)


def patch_test(mesh, D, tol, stress_tol=1e-9):
    X = mesh.nodes
    A = np.array([[1e-3, 2e-4, -3e-4], [5e-4, -2e-3, 1e-4], [-1e-4, 3e-4, 1.5e-3]])
    c = np.array([0.01, -0.02, 0.005])
    exact = (X @ A.T + c).ravel()
    edge = np.any((X < 1e-9) | (X > 3.0 - 1e-9), axis=1)
    fixed = (3 * np.flatnonzero(edge)[:, None] + np.arange(3)).ravel()
    model = TetElastic(mesh, D, fixed)
    F = -model_reaction(mesh, D, exact, fixed)
    u = model.solve(F) + np.where(np.isin(np.arange(3 * mesh.n_nodes), fixed), exact, 0.0)
    np.testing.assert_allclose(u, exact, atol=tol)
    if stress_tol is None:
        return
    eps = np.array([A[0, 0], A[1, 1], A[2, 2], A[1, 2] + A[2, 1], A[0, 2] + A[2, 0], A[0, 1] + A[1, 0]])
    np.testing.assert_allclose(model.gauss_stress(u), np.broadcast_to(D @ eps, (mesh.n_elements, 4, 6)),
                               rtol=stress_tol, atol=stress_tol)
    avg, _ = model.nodal_stress(u)
    np.testing.assert_allclose(avg, np.broadcast_to(D @ eps, avg.shape), rtol=stress_tol, atol=stress_tol)


def model_reaction(mesh, D, u_fixed_part, fixed):
    """K_{free, fixed} u_fixed: the load the prescribed displacements put on
    the free DOFs, which the solve must balance."""
    import scipy.sparse as sp
    K_e = element_stiffness(mesh, D)
    edof = mesh.element_dofs()
    ndof = 3 * mesh.n_nodes
    K = sp.csr_matrix((K_e.ravel(), (np.repeat(edof, 30, 1).ravel(), np.tile(edof, (1, 30)).ravel())),
                      shape=(ndof, ndof))
    v = np.zeros(ndof)
    v[fixed] = u_fixed_part[fixed]
    return K @ v


def test_nodal_stress_is_exact_for_a_linear_stress_field():
    """Extrapolation from the Gauss points is exact when stress is linear in
    x on straight elements, and the average of exact values is exact."""
    nodes, tets = box_tets((0, 0, 0), (4.0, 2.0, 3.0), (4, 2, 3))
    mesh = tet10_from_tet4(nodes, tets)
    G = np.array([[1, 2, 3], [0, -1, 2], [4, 0, 1], [1, 1, 1], [-2, 0, 3], [0, 5, -1]], float)
    field = lambda x: x @ G.T + 7.0                          # noqa: E731, stress (.., 6)
    xg = np.einsum("ga,eai->egi", shape_functions(GAUSS_XI), mesh.nodes[mesh.tets])
    avg, per = nodal_average(mesh, field(xg))
    np.testing.assert_allclose(avg, field(mesh.nodes), rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(per, field(mesh.nodes[mesh.tets]), rtol=1e-12, atol=1e-11)


def test_cantilever_converges_to_timoshenko():
    """Tip deflection of a 100 x 10 x 10 mm cantilever, two elements through
    the depth: quadratic tetrahedra are within 2% (body-fitted note §12)."""
    L, b, d, E, P = 100.0, 10.0, 10.0, 70_000.0, 100.0
    nodes, tets = box_tets((0, 0, 0), (L, b, d), (20, 2, 2))
    mesh = tet10_from_tet4(nodes, tets)
    X = mesh.nodes
    root, tip = np.flatnonzero(X[:, 0] < 1e-9), np.flatnonzero(X[:, 0] > L - 1e-9)
    F = np.zeros(3 * mesh.n_nodes)
    F[3 * tip + 2] = -P / len(tip)
    u = TetElastic(mesh, elasticity_matrix(E, 0.3), (3 * root[:, None] + np.arange(3)).ravel()).solve(F)
    I, G = b * d ** 3 / 12, E / 2.6
    ref = P * L ** 3 / (3 * E * I) + P * L / (5 / 6 * b * d * G)
    assert -u[3 * tip + 2].mean() / ref - 1 == pytest.approx(0.0, abs=0.02)


# -- against CalculiX C3D10 -----------------------------------------------------------

def test_calculix_is_installed_or_installs():
    ccx = calculix.ensure_ccx()
    assert ccx.is_file()


@pytest.mark.parametrize("D", [D_ISO, anisotropic_D()], ids=["isotropic", "anisotropic"])
def test_tetrahedra_match_calculix_c3d10(D, tmp_path):
    """Curved elements, two load cases: displacements and Gauss-point stress
    agree to CalculiX's printed precision (7 significant digits)."""
    mesh = bent_mesh()
    fixed, F = cantilever_bcs(mesh)
    model = TetElastic(mesh, D, fixed)
    u = model.solve(F)
    s = np.stack([model.gauss_stress(uc) for uc in u])
    uc, sc = calculix.solve(mesh.nodes, mesh.tets, D, fixed, F, workdir=tmp_path)
    np.testing.assert_allclose(u, uc, atol=2e-6 * np.abs(uc).max())
    np.testing.assert_allclose(s, sc, atol=2e-6 * np.abs(sc).max())


def test_springs_and_two_materials_match_calculix(tmp_path):
    """Springs to the ground on the tip, and a stiffer insert in the middle."""
    mesh = bent_mesh(seed=3)
    X = mesh.nodes
    root, tip = np.flatnonzero(X[:, 0] < 1e-9), np.flatnonzero(X[:, 0] > 40 - 1e-9)
    springs = np.zeros(3 * mesh.n_nodes)
    springs[3 * tip + 2] = 500.0 / len(tip)
    F = np.zeros(3 * mesh.n_nodes)
    F[3 * tip + 2] = -100.0 / len(tip)
    centroid = X[mesh.tets[:, :4]].mean(1)
    which = (np.abs(centroid[:, 0] - 20) < 6).astype(int)
    mats = np.stack([D_ISO, 3.0 * D_ISO])
    model = TetElastic(mesh, mats[which], (3 * root[:, None] + np.arange(3)).ravel(), springs=springs)
    u = model.solve(F)
    uc, sc = calculix.solve(X, mesh.tets, mats, (3 * root[:, None] + np.arange(3)).ravel(), F,
                            springs=springs, element_D=which, workdir=tmp_path)
    np.testing.assert_allclose(u, uc[0], atol=2e-6 * np.abs(uc).max())
    np.testing.assert_allclose(model.gauss_stress(u), sc[0], atol=2e-6 * np.abs(sc).max())


# -- finding and installing CalculiX ------------------------------------------------------

def heated(mesh):
    """Conductivity (3,), held nodes and their temperatures, nodal heat (mW)."""
    X = mesh.nodes
    root, tip = np.flatnonzero(X[:, 0] < 1e-9), np.flatnonzero(X[:, 0] > X[:, 0].max() - 1e-9)
    held, q = np.zeros(len(X)), np.zeros(len(X))
    held[root], q[tip] = 20.0 + X[root, 1], 2000.0 / len(tip)
    return np.array([167.0, 90.0, 30.0]), root, held, q


def test_conduction_matches_calculix_dc3d10(tmp_path):
    """Orthotropic conduction on distorted elements, an uneven held face and
    a heated one: to the digits CalculiX prints (7)."""
    mesh = bent_mesh()
    k, root, held, q = heated(mesh)
    T = TetConduction(mesh, k, root).solve(q[None], held)[0]
    Tc = calculix.solve_heat(mesh.nodes, mesh.tets, k, root, held, q, tmp_path)
    assert np.ptp(T) > 20.0
    np.testing.assert_allclose(T, Tc, atol=2e-5)


@pytest.mark.parametrize("D", [D_ISO, anisotropic_D()], ids=["isotropic", "anisotropic"])
def test_thermal_strain_matches_calculix(D, tmp_path):
    """Displacement and Gauss stress of a loaded, unevenly heated cantilever
    with a different expansion along each axis."""
    mesh = bent_mesh()
    k, root, held, q = heated(mesh)
    T = TetConduction(mesh, k, root).solve(q[None], held)[0]
    alpha = np.array([2e-5, 1e-5, 3e-5])
    fixed, F = cantilever_bcs(mesh)
    thermal = (at_gauss(mesh, T) - 20.0)[..., None] * (D @ np.r_[alpha, 0, 0, 0])
    model = TetElastic(mesh, D, fixed)
    u = model.solve(F[:1] + thermal_load(mesh, thermal))[0]
    s = model.gauss_stress(u, thermal)
    uc, sc = calculix.solve(mesh.nodes, mesh.tets, D, fixed, F[:1], workdir=tmp_path,
                            expansion=alpha, temperature=T, stress_free=20.0)
    np.testing.assert_allclose(u, uc[0], atol=2e-6 * np.abs(uc).max())
    np.testing.assert_allclose(s, sc[0], atol=2e-6 * np.abs(sc).max())


def test_jig_ccx_is_used_first_and_must_exist(monkeypatch, tmp_path):
    fake = tmp_path / "ccx.exe"
    fake.write_text("")
    monkeypatch.setenv("JIG_CCX", str(fake))
    assert calculix.find_ccx() == fake
    monkeypatch.setenv("JIG_CCX", str(tmp_path / "missing"))
    with pytest.raises(calculix.CalculixError, match="not a file"):
        calculix.find_ccx()


def test_data_home_follows_jig_home(monkeypatch, tmp_path):
    monkeypatch.setenv("JIG_HOME", str(tmp_path))
    assert calculix.data_home() == tmp_path
    assert calculix.env_prefix().is_relative_to(tmp_path)


def test_a_download_with_the_wrong_checksum_is_refused(monkeypatch, tmp_path):
    import io
    monkeypatch.setattr(calculix.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"not it"))
    with pytest.raises(calculix.CalculixError, match="SHA-256"):
        calculix._download("https://example.invalid/x", tmp_path / "x", "0" * 64)
    assert not (tmp_path / "x").exists() and not (tmp_path / "x.part").exists()
