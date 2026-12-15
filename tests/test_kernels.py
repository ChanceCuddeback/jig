"""The compiled inner loops and the shortcuts round them, each against the
plain NumPy or SciPy expression it stands for."""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import minimize

import jig
from jig import geometry as G
from jig import kernels, mma, topology
from jig.materials import ALSI10MG_AM
from jig.physics import sparse
from jig.physics.fem import VoxelGrid, subcell_stiffness

RNG = np.random.default_rng(3)


@pytest.mark.parametrize("upper", [False, True])
def test_pattern_on_an_unstructured_mesh(upper):
    """Elements that share nodes at random, as a tetrahedral mesh's may, with
    held unknowns and some that no element has."""
    edof = np.array([RNG.choice(60, 10, replace=False) for _ in range(40)])
    free = np.setdiff1d(np.arange(65), [3, 17, 40])          # 60 to 64 belong to no element
    ke = RNG.standard_normal((40, 10, 10))
    i, j = np.repeat(edof, 10, axis=1).ravel(), np.tile(edof, (1, 10)).ravel()
    ref = sp.coo_matrix((ke.ravel(), (i, j)), shape=(65, 65)).toarray()
    springs = np.where(np.arange(65) < 60, 2.0, 0.0)
    ref = (ref + np.diag(springs))[np.ix_(free, free)]
    got = sparse.FreeBlockPattern(edof, free, 65, upper=upper).csr(ke.ravel(), springs)
    assert got.has_sorted_indices and got.has_canonical_format
    np.testing.assert_allclose(got.toarray(), np.triu(ref) if upper else ref, atol=1e-13)


@pytest.mark.parametrize("cells", [1, 3])
def test_weighted_assembly_and_contraction(cells):
    grid = VoxelGrid.covering((0, 0, 0), (6, 4, 5), 1.0)
    basis, edof = subcell_stiffness(1.0, 0.3, cells)[0], grid.element_dofs()
    ndof, w = 3 * grid.n_nodes, RNG.random((grid.n_elements, len(basis)))
    p = sparse.FreeBlockPattern(edof, np.arange(12, ndof), ndof, upper=True)
    ke = np.einsum("eq,qij->eij", w, basis)
    np.testing.assert_allclose(p.values(basis, weights=w), p.values(ke.ravel()), atol=1e-12 * np.abs(ke).max())
    a, b = RNG.standard_normal((2, 3, ndof))
    want = np.einsum("cei,qij,cej->eq", a[:, edof], basis, b[:, edof], optimize=True)
    np.testing.assert_allclose(kernels.contract(a, b, edof, basis), want, atol=1e-12 * np.abs(want).max())


def test_stress_partials_to_the_nodes():
    edof = VoxelGrid.covering((0, 0, 0), (4, 3, 2), 1.0).element_dofs()
    coef, dvm, DB = RNG.random((24, 8)), RNG.standard_normal((24, 8, 6)), RNG.standard_normal((8, 6, 24))
    coef[5:15] = 0.0
    want = np.bincount(edof.ravel(), np.einsum("es,esa,sai->ei", coef, dvm, DB).ravel(), minlength=200)
    np.testing.assert_allclose(kernels.stress_to_nodes(coef, dvm, DB, edof, 200), want, atol=1e-12)


def test_mma_subproblem_with_several_constraints():
    """Against its dual (Svanberg 1987), a concave maximization over the
    multipliers that SciPy solves."""
    n, m = 400, 5
    x = RNG.uniform(0.2, 0.8, n)
    low, upp, alfa, beta = x - 0.5, x + 0.5, np.maximum(x - 0.1, 0), np.minimum(x + 0.1, 1)
    p0, q0 = RNG.random((2, n))
    P, Q = RNG.random((2, m, n))
    inside = RNG.uniform(alfa, beta)                         # feasible by construction
    b = P @ (1 / (upp - inside)) + Q @ (1 / (inside - low)) + np.array([0.0, 0.0, 200.0, 0.0, 200.0])

    def design(lam):
        p, q = np.sqrt(p0 + lam @ P), np.sqrt(q0 + lam @ Q)
        return np.clip((p * low + q * upp) / (p + q), alfa, beta)

    def dual(lam):
        y = design(lam)
        g = P @ (1 / (upp - y)) + Q @ (1 / (y - low)) - b
        return -(p0 @ (1 / (upp - y)) + q0 @ (1 / (y - low)) + lam @ g), -g
    res = minimize(dual, np.ones(m), jac=True, bounds=[(0, 1000)] * m, method="L-BFGS-B",
                   options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-10})
    got = mma._subsolve(low, upp, alfa, beta, p0, q0, P, Q, b, 1000.0, 1.0)
    assert res.x.max() < 900 and (res.x > 1e-3).any()        # something binds, within c
    np.testing.assert_allclose(got, design(res.x), atol=1e-5)
    assert np.all(P @ (1 / (upp - got)) + Q @ (1 / (got - low)) - b < 1e-6)


def test_mma_without_constraints():
    opt = mma.MMA(6, 0, 0.0, 1.0, move=0.1)
    x = opt.step(np.full(6, 0.5), 0.0, np.array([1, -1, 1, -1, 1, -1.0]), np.zeros(0), np.zeros((0, 6)))
    np.testing.assert_allclose(x, 0.5 - 0.1 * np.array([1, -1, 1, -1, 1, -1]), atol=1e-3)


def test_shapes_evaluate_the_same_in_any_layout():
    """Points are taken block by block: more than one block, any array shape."""
    shape = G.Union([G.Sphere((0, 0, 0), 3.0), G.Box((4, 0, 0), (4, 4, 4))], blend=1.0)
    pts = RNG.uniform(-6, 8, (3, 5000, 3))
    got = shape.evaluate(pts)
    assert got.shape == (3, 5000)
    np.testing.assert_array_equal(got.ravel()[::97], [shape.evaluate(p) for p in pts.reshape(-1, 3)[::97]])
    assert shape.evaluate(np.zeros((0, 3))).shape == (0,)


@pytest.mark.parametrize("envelope", [False, True])
def test_the_level_search_counts_what_the_composed_shape_holds(envelope):
    pad = jig.LoadPad("pad", at=(30, 8, 12), normal="+z", size=(8, 8), force=(0, 0, -100.0), thickness=3.0)
    part = jig.Part(
        name="count", material=ALSI10MG_AM,
        domain=jig.Domain((0, 0, 0), (40, 16, 12), 2.0),
        interfaces=[pad, jig.KeepOut("hole", G.Cylinder((15, 8, 6), 3.0, 40.0, "y"))],
        objective=jig.Minimize(jig.Volume()), constraints=[],
        envelope=G.Sphere((20, 8, 6), 19.0) if envelope else None)
    field = G.SampledField((-1.0, -1.0, -1.0), 2.0, RNG.uniform(-2, 2, (22, 10, 8)))
    pts = RNG.uniform((0, 0, 0), (40, 16, 12), (40_000, 3))
    for k in (0.0, 1.0, 4.0):
        want = np.count_nonzero(topology.compose(part, field, k).evaluate(pts) <= 0)
        assert 0 < want < len(pts)
        assert topology._material_counter(part, pts, k)(field) == want
