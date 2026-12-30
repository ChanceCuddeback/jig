"""Sparse solvers for K u = f: orderings, pattern assembly, PARDISO and SuperLU agree."""

import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from jig.physics import sparse
from jig.physics.fem import LinearElastic, VoxelGrid
from jig.threads import serial_blas

needs_pardiso = pytest.mark.skipif(not sparse.pardiso_available(), reason="pypardiso / MKL not installed")
# "pardiso:<mode>" runs PARDISO in that mode (JIG_PARDISO_MODE); see the
# ``solver`` fixture.
SOLVERS = [pytest.param(f"pardiso:{mode}", marks=needs_pardiso) for mode in sparse.PARDISO_MODES] + ["superlu"]


@pytest.fixture
def solver(request, monkeypatch):
    """The solver name, with JIG_PARDISO_MODE set for "pardiso:<mode>"."""
    name, _, mode = request.param.partition(":")
    monkeypatch.setenv("JIG_PARDISO_MODE", mode or "auto")
    return name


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


@pytest.mark.parametrize("solver", SOLVERS, indirect=True)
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


@pytest.mark.parametrize("solver", SOLVERS, indirect=True)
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


_SOLVE_IN_A_FRESH_PROCESS = """
import hashlib, sys
import numpy as np
from jig.physics import sparse
d = np.load(sys.argv[1])
f = sparse.make_factor(sys.argv[2], d["edof"], d["free"], int(d["ndof"]), tuple(d["nodes"]))
for _ in range(2):      # as an optimizer does: factor, solve, factor again
    f.factor(d["sK"])
    x = f.solve(d["b"])
print(hashlib.sha256(x.tobytes()).hexdigest())
"""


@pytest.mark.parametrize("solver", [s for s in SOLVERS if "ooc" not in str(s)], indirect=True)
@pytest.mark.parametrize("columns", [1, 6, 40])
def test_solution_is_bitwise_independent_of_thread_count(solver, columns, tmp_path):
    """Optimization amplifies last-bit differences into different designs, so
    a run must not depend on how many threads the solver got, for one
    right-hand side or a batch (the adjoints).  (PARDISO's defaults fail
    this: 1 and 8 threads differ in the last bits.  So does its reproducible
    mode for a batch, in ways that can take more than 4 threads to show:
    hence 16, on however many cores.  Solving a batch on one thread breaks
    the next factorization on several: hence two, on a grid large enough to
    be factored in parallel.  So does its out-of-core mode, whatever
    the settings: excluded, and documented in sparse.py.)"""
    m, rho = _beam(h=1.0, L=60.0)
    s, _ = m.stiffness_scale(rho)
    b = m.F[m.free]
    if columns > 1:
        b = np.random.default_rng(5).standard_normal((len(b), columns))
    np.savez(tmp_path / "K.npz", edof=m.edof, free=m.free, ndof=m.ndof,
             nodes=[n + 1 for n in m.grid.shape], b=b,
             sK=(m.E * (s.reshape(-1, 1) @ m.basis.reshape(1, -1))).ravel())

    # Here on the default thread count (all cores), there on 1 and on 16.
    # OpenBLAS, which SuperLU calls, is on one thread, as in jig's drivers.
    f = sparse.make_factor(solver, m.edof, m.free, m.ndof, tuple(n + 1 for n in m.grid.shape))
    with serial_blas():
        f.factor(np.load(tmp_path / "K.npz")["sK"])
        here = hashlib.sha256(f.solve(b).tobytes()).hexdigest()
    for threads in ("1", "16"):
        env = {**os.environ, "MKL_DYNAMIC": "FALSE", "MKL_NUM_THREADS": threads,
               "OMP_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": "1"}
        there = subprocess.run([sys.executable, "-c", _SOLVE_IN_A_FRESH_PROCESS,
                                str(tmp_path / "K.npz"), solver],
                               env=env, capture_output=True, text=True, check=True).stdout.strip()
        assert here == there, f"{threads} threads"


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


@pytest.mark.skipif(not sparse.pardiso_available(), reason="pypardiso / MKL not installed")
@pytest.mark.parametrize("code, cause", [(-2, "not enough memory"), (-4, "not positive definite"),
                                         (-9, "raise JIG_PARDISO_MEMORY")])
def test_pardiso_errors_name_their_cause(code, cause, monkeypatch):
    """Running out of memory is not reported as a singular matrix."""
    import jig
    m, rho = _beam(solver="pardiso")
    m.solve(rho)
    f = m._factor

    def fail(A, b):
        raise f._error(code)
    monkeypatch.setattr(f._s, "_call_pardiso", fail)
    with pytest.raises(jig.SolverError, match=cause):
        f._call(22, np.zeros(f.pattern.n))


def _solve_one(m, row):
    x = np.zeros(m.ndof)
    x[m.free] = m._factor.solve(row[m.free])
    return x


@pytest.mark.parametrize("solver", SOLVERS, indirect=True)
def test_batched_right_hand_sides_match_one_at_a_time(solver, monkeypatch):
    """Several right-hand sides in batches (two per solver call here), rows
    of zeros skipped: the same as solving each alone."""
    from jig.physics import fem as fem_module
    m, rho = _beam(solver=solver)
    m.solve(rho)
    rhs = np.random.default_rng(4).standard_normal((7, m.ndof))
    rhs[3] = 0.0
    monkeypatch.setattr(fem_module, "SOLVE_BATCH_BYTES", 2 * 8 * m.ndof)
    calls = []
    solve = m._factor.solve
    monkeypatch.setattr(m._factor, "solve", lambda b: calls.append(b.shape) or solve(b))
    x = m.solve_rhs(rhs)
    assert len(calls) == 3, calls   # six non-zero rows, two per call
    for row, xr in zip(rhs, x):
        np.testing.assert_allclose(xr, _solve_one(m, row), rtol=1e-9, atol=1e-12 * np.abs(x).max())
    assert not x[3].any()


def _pardiso_beam(monkeypatch, mode, budget_gb=None):
    monkeypatch.setenv("JIG_PARDISO_MODE", mode)
    if budget_gb is None:
        monkeypatch.delenv("JIG_PARDISO_MEMORY", raising=False)
    else:
        monkeypatch.setenv("JIG_PARDISO_MEMORY", str(budget_gb))
    m, rho = _beam(solver="pardiso")
    return m, m.solve(rho)


@needs_pardiso
def test_pardiso_steps_down_to_the_first_mode_that_fits(monkeypatch):
    """``auto`` factors in double precision when PARDISO's estimate fits the
    budget, in single precision when only that fits, and out of core
    otherwise; every mode gives the same solution to solver tolerance."""
    peak, u = {}, {}
    for mode in sparse.PARDISO_MODES:
        m, u[mode] = _pardiso_beam(monkeypatch, mode)
        assert m._factor.mode == mode
        peak[mode] = m._factor.peak_bytes
    assert peak["single"] < peak["double"]     # a fixed overhead dominates on a model this small
    for mode in ("single", "ooc"):
        np.testing.assert_allclose(u[mode], u["double"], rtol=1e-9, atol=1e-12 * np.abs(u["double"]).max())

    m, _ = _pardiso_beam(monkeypatch, "auto")
    assert m._factor.mode == "double"          # the default budget: plenty for this beam
    m, _ = _pardiso_beam(monkeypatch, "auto", (peak["single"] + peak["double"]) / 2e9)
    assert m._factor.mode == "single"
    with pytest.raises(ValueError, match="unknown JIG_PARDISO_MODE"):
        _pardiso_beam(monkeypatch, "quad")


@needs_pardiso
def test_single_precision_reaches_double_accuracy(monkeypatch):
    """The single-precision factor alone is ~1e-3 off; conjugate gradients
    on the double-precision K bring the residual down to the double
    factor's.  Both stop at the round-off floor of f - K u (~1e-11 on this
    beam), which moves with the MKL build, so the bound is relative to the
    double factor's own residual, not a fixed number."""
    m, u = _pardiso_beam(monkeypatch, "single")
    _, u_double = _pardiso_beam(monkeypatch, "double")
    f = m._factor
    b = m.F[m.free]
    rough = f._precondition(b[:, None])[:, 0]
    residual = lambda x: np.linalg.norm(f._matvec(x) - b) / np.linalg.norm(b)
    assert residual(rough) > 1e-6
    floor = residual(u_double[m.free])
    assert floor < 1e-10
    assert residual(u[m.free]) < 3 * floor


@needs_pardiso
def test_out_of_core_files_go_with_the_factor(monkeypatch, tmp_path):
    import gc
    monkeypatch.setenv("JIG_PARDISO_OOC_DIR", str(tmp_path))
    m, _ = _pardiso_beam(monkeypatch, "ooc")
    (d,) = tmp_path.iterdir()
    assert d.name.startswith("jig-pardiso-")
    del m
    gc.collect()
    assert not any(tmp_path.iterdir())


def test_physical_memory_is_read():
    assert sparse.physical_memory() > 2**30


@needs_pardiso
def test_pardiso_start_puts_checks_on_single_precision(monkeypatch):
    """Models built inside ``pardiso_start("single")`` (every ``verify``)
    start the ladder at single precision; others at double; a forced mode
    wins over both.  Small models stay at double (SINGLE_MIN_UNKNOWNS)."""
    monkeypatch.setenv("JIG_PARDISO_MODE", "auto")
    with sparse.pardiso_start("single"):
        m, rho = _beam(solver="pardiso")
    m.solve(rho)
    assert m._factor.mode == "double"          # 432 unknowns
    monkeypatch.setattr(sparse, "SINGLE_MIN_UNKNOWNS", 0)
    with sparse.pardiso_start("single"):
        m, rho = _beam(solver="pardiso")
    m.solve(rho)
    assert m._factor.mode == "single"
    m, _ = _pardiso_beam(monkeypatch, "auto")
    assert m._factor.mode == "double"
    monkeypatch.setenv("JIG_PARDISO_MODE", "double")
    with sparse.pardiso_start("single"):
        m, rho = _beam(solver="pardiso")
    m.solve(rho)
    assert m._factor.mode == "double"


@needs_pardiso
def test_verify_checks_in_single_precision(monkeypatch):
    """``verify`` builds its models under ``pardiso_start("single")``; an
    analysis built outside it starts at double."""
    import jig
    from jig.physics import fem as fem_module
    from bracket import build_study
    monkeypatch.setenv("JIG_PARDISO_MODE", "auto")
    starts = []
    init = fem_module.LinearElastic.__init__

    def record(self, *a, **k):
        init(self, *a, **k)
        starts.append(self.pardiso_start)
    monkeypatch.setattr(fem_module.LinearElastic, "__init__", record)
    study = build_study(voxel=8.0)
    jig.verify(study, study.initial_values(), 8.0, backend="numpy")
    assert starts and set(starts) == {"single"}
    study.analysis("numpy")
    assert starts[-1] == "double"


@needs_pardiso
@pytest.mark.parametrize("failure", ["solve", "factor"])
def test_single_precision_falls_back_to_double(failure, monkeypatch):
    """Under ``auto`` a single-precision factor that fails (CG does not
    converge, or a zero pivot) is replaced by a double one, and the answer
    is the double factor's.  Forced by name, it raises instead."""
    import jig
    _, u_double = _pardiso_beam(monkeypatch, "double")
    monkeypatch.setenv("JIG_PARDISO_MODE", "auto")
    monkeypatch.setattr(sparse, "SINGLE_MIN_UNKNOWNS", 0)
    with sparse.pardiso_start("single"):
        m, rho = _beam(solver="pardiso")
    if failure == "solve":
        monkeypatch.setattr(sparse, "REFINE_MAXITER", 0)
    else:
        numeric = sparse.PardisoFactor._factor_numeric

        def zero_pivot(self):
            if self.single:
                raise jig.SolverError("zero pivot") from self._error(-4)
            numeric(self)
        monkeypatch.setattr(sparse.PardisoFactor, "_factor_numeric", zero_pivot)
    u = m.solve(rho)
    assert m._factor.fell_back and m._factor.mode == "double"
    np.testing.assert_allclose(u, u_double, rtol=1e-12, atol=1e-14 * np.abs(u_double).max())

    if failure == "solve":
        monkeypatch.setenv("JIG_PARDISO_MODE", "single")
        m, rho = _beam(solver="pardiso")
        with pytest.raises(jig.SolverError, match="did not converge"):
            m.solve(rho)
