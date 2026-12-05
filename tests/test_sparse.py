"""Sparse solvers for K u = f: orderings, pattern assembly, PARDISO and SuperLU agree."""

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from jig.physics import sparse
from jig.physics.fem import LinearElastic, VoxelGrid

SOLVERS = [pytest.param("pardiso", marks=pytest.mark.skipif(
               not sparse.pardiso_available(), reason="pypardiso / MKL not installed")),
           "superlu"]


@pytest.mark.parametrize("nodes", [(2, 2, 2), (13, 5, 9), (31, 3, 4), (1, 1, 7)])
def test_nested_dissection_is_a_permutation(nodes):
    order = sparse.nested_dissection(nodes)
    np.testing.assert_array_equal(np.sort(order), np.arange(np.prod(nodes)))


def _beam(h=2.0, L=24.0, solver=None):
    """A cantilever with a random density field and a void stretch (emin only)."""
    g = VoxelGrid.covering((0, 0, 0), (L, 6, 4), h)
    m = LinearElastic(g, 1000.0, 0.3, solver=solver)
    X = g.node_coords()
    root = np.flatnonzero(X[:, 0] < 1e-9)
    F = np.zeros(m.ndof)
    F[3 * np.flatnonzero(X[:, 0] > L - 1e-9) + 2] = -1.0
    m.set_bcs((3 * root[:, None] + np.arange(3)).ravel(), F)
    rho = np.random.default_rng(1).uniform(0.2, 1.0, g.n_elements)
    rho[g.element_centers()[:, 1] > 4.5] = 0.0   # a void strip: emin stiffness only
    return m, rho


def _reference(m: LinearElastic, scale, rhs):
    """The pre-sparse.py path: COO assembly, free-block slice, SciPy spsolve."""
    s, _ = m.stiffness_scale(scale)
    sK = (m.E * (s.reshape(-1, 1) @ m.basis.reshape(1, -1))).ravel()
    iK = np.repeat(m.edof, 24, axis=1).ravel()
    jK = np.tile(m.edof, (1, 24)).ravel()
    K = sp.coo_matrix((sK, (iK, jK)), shape=(m.ndof, m.ndof)).tocsc()
    x = np.zeros(m.ndof)
    x[m.free] = spla.spsolve(K[m.free][:, m.free].tocsc(), rhs[m.free])
    return x


@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("ordered", [False, True])
def test_pattern_assembles_the_free_block(upper, ordered):
    m, rho = _beam()
    s, _ = m.stiffness_scale(rho)
    sK = (m.E * (s.reshape(-1, 1) @ m.basis.reshape(1, -1))).ravel()
    iK, jK = np.repeat(m.edof, 24, axis=1).ravel(), np.tile(m.edof, (1, 24)).ravel()
    ref = sp.coo_matrix((sK, (iK, jK)), shape=(m.ndof, m.ndof)).tocsr()[m.free][:, m.free]
    order = sparse.nested_dissection_dofs(tuple(n + 1 for n in m.grid.shape), m.free) if ordered else None
    if ordered:
        ref = ref[order][:, order]
    if upper:
        ref = sp.triu(ref)
    p = sparse.FreeBlockPattern(m.edof, m.free, m.ndof, order=order, upper=upper)
    got = p.csr(sK)
    assert got.has_sorted_indices and got.nnz == p.nnz
    assert abs(got - ref).max() <= 1e-12 * abs(ref).max()
    # Every structural entry is there, even where the values cancel.
    assert p.nnz >= sp.csr_matrix(ref).nnz


@pytest.mark.parametrize("solver", SOLVERS)
def test_solver_matches_reference_and_refactors(solver):
    m, rho = _beam(solver=solver)
    assert m.solver == solver
    np.testing.assert_allclose(m.solve(rho), _reference(m, rho, m.F), rtol=1e-8, atol=1e-12)
    # Same pattern, new values: only the numeric factorization is redone.
    factor = m._factor
    rho2 = np.clip(rho * 1.3, 0.0, 1.0)
    np.testing.assert_allclose(m.solve(rho2), _reference(m, rho2, m.F), rtol=1e-8, atol=1e-12)
    assert m._factor is factor
    # Adjoint-style solve with another right-hand side reuses the factors.
    rhs = np.random.default_rng(2).normal(size=m.ndof)
    np.testing.assert_allclose(m.adjoint(rhs), _reference(m, rho2, rhs), rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
def test_new_supports_rebuild_the_pattern(solver):
    m, rho = _beam(solver=solver)
    m.solve(rho)
    X = m.grid.node_coords()
    both_ends = np.flatnonzero((X[:, 0] < 1e-9) | (X[:, 0] > 24 - 1e-9))
    F = np.zeros(m.ndof)
    F[3 * np.flatnonzero(np.abs(X[:, 0] - 12) < 1e-9) + 2] = -1.0
    m.set_bcs((3 * both_ends[:, None] + np.arange(3)).ravel(), F)
    np.testing.assert_allclose(m.solve(rho), _reference(m, rho, F), rtol=1e-8, atol=1e-12)


@pytest.mark.skipif(not sparse.pardiso_available(), reason="pypardiso / MKL not installed")
def test_pardiso_and_superlu_agree():
    a, rho = _beam(solver="pardiso")
    b, _ = _beam(solver="superlu")
    np.testing.assert_allclose(a.solve(rho), b.solve(rho), rtol=1e-8, atol=1e-12)


def test_solver_choice(monkeypatch):
    monkeypatch.setenv("JIG_SPARSE_SOLVER", "superlu")
    assert sparse.default_sparse_solver() == "superlu"
    assert LinearElastic(VoxelGrid.covering((0, 0, 0), (4, 4, 4), 2.0), 1.0, 0.3).solver == "superlu"
    with pytest.raises(ValueError, match="unknown sparse solver"):
        sparse.resolve_solver("cholmod")
    # Without MKL, asking for PARDISO explains what to install; "auto" falls back.
    monkeypatch.delenv("JIG_SPARSE_SOLVER")
    monkeypatch.setattr(sparse, "pardiso_available", lambda: False)
    with pytest.raises(ImportError, match="--extra pardiso"):
        sparse.resolve_solver("pardiso")
    assert sparse.resolve_solver("auto") == "superlu"
