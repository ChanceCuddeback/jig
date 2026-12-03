import numpy as np

from formwork.physics.fem import LinearElastic, VoxelGrid, hex8_stiffness


def _cantilever(h, L=100.0, b=10.0, d=10.0, E=70_000.0, P=100.0):
    g = VoxelGrid.covering((0, 0, 0), (L, b, d), h)
    m = LinearElastic(g, E, 0.3)
    X = g.node_coords()
    root = np.flatnonzero(X[:, 0] < 1e-9)
    tip = np.flatnonzero(X[:, 0] > L - 1e-9)
    F = np.zeros(m.ndof)
    F[3 * tip + 2] = -P / len(tip)
    m.set_bcs((3 * root[:, None] + np.arange(3)).ravel(), F)
    u = m.solve(np.ones(g.n_elements))
    I = b * d ** 3 / 12
    G = E / (2 * 1.3)
    ref = P * L ** 3 / (3 * E * I) + P * L / (5 / 6 * b * d * G)  # Timoshenko
    return -u[3 * tip + 2].mean(), ref


def test_element_stiffness_is_symmetric_with_six_rigid_modes():
    K, _, _ = hex8_stiffness(1.0, 0.3)
    np.testing.assert_allclose(K, K.T, atol=1e-12)
    w = np.linalg.eigvalsh(K)
    assert np.sum(np.abs(w) < 1e-10) == 6


def test_cantilever_matches_beam_theory():
    coarse, ref = _cantilever(2.5)
    fine, _ = _cantilever(1.25)
    assert abs(coarse / ref - 1) < 0.06
    assert abs(fine / ref - 1) < 0.03
    assert abs(fine - ref) < abs(coarse - ref)  # converges with refinement


def test_adjoint_matches_finite_difference_on_density():
    g = VoxelGrid.covering((0, 0, 0), (20, 4, 4), 2.0)
    m = LinearElastic(g, 1000.0, 0.3)
    X = g.node_coords()
    root = np.flatnonzero(X[:, 0] < 1e-9)
    F = np.zeros(m.ndof)
    F[3 * np.flatnonzero(X[:, 0] > 20 - 1e-9) + 2] = -1.0
    m.set_bcs((3 * root[:, None] + np.arange(3)).ravel(), F)
    rho = np.random.default_rng(0).uniform(0.3, 1.0, g.n_elements)
    u = m.solve(rho)
    dc = -m.dK_contract(u, u)
    e, h = 7, 1e-6
    rp, rm = rho.copy(), rho.copy()
    rp[e] += h
    rm[e] -= h
    fd = (F @ m.solve(rp) - F @ m.solve(rm)) / (2 * h)
    np.testing.assert_allclose(dc[e], fd, rtol=1e-4)  # FD truncation ~1e-5
