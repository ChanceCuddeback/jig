"""Sparse direct solvers for the stiffness system K u = f on a voxel grid.

K is symmetric positive definite (void elements keep ``emin`` stiffness) and
its sparsity pattern is fixed by the grid and the supports, so everything
that depends only on the pattern is done once:

* **Assembly.**  :class:`FreeBlockPattern` maps every element-matrix entry
  to its slot in the CSR arrays of the free block, so assembling K for new
  element weights is one ``np.bincount``, with no COO conversion or slicing.
* **PARDISO** (``pypardiso``, the ``pardiso`` extra; Intel MKL, x86-64
  only): a multithreaded supernodal Cholesky.  Its analysis phase (METIS
  ordering and symbolic factorization) runs once per pattern; each new K
  is a numeric factorization only.
* **SuperLU** (SciPy, always available): an LU without pivoting, on the
  free block reordered by geometric nested dissection of the grid.  That
  ordering leaves 26-39% less fill than SuperLU's own minimum degree on
  3D grids and factors about 3x faster.

``default_sparse_solver()`` picks PARDISO when it is installed, otherwise
SuperLU; ``JIG_SPARSE_SOLVER=pardiso|superlu`` overrides the choice.  Both
solve to round-off (relative residual ~1e-12); they differ only in speed.
Both are deterministic: the same matrix gives bitwise the same solution on
every run, however many threads MKL uses.  Optimization amplifies last-bit
differences into different designs, so this is what makes a run repeatable.
"""

from __future__ import annotations

import functools
import os
import weakref

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SOLVERS = ("pardiso", "superlu")
# PARDISO's results are bitwise independent of the thread count up to this.
PARDISO_CNR_THREADS = 32


@functools.cache
def pardiso_available() -> bool:
    """pypardiso is installed and finds MKL's runtime library."""
    try:
        import pypardiso
        pypardiso.PyPardisoSolver()
    except (ImportError, OSError):
        return False
    return True


def available_sparse_solvers() -> dict[str, bool]:
    return {"pardiso": pardiso_available(), "superlu": True}


def default_sparse_solver() -> str:
    """``$JIG_SPARSE_SOLVER`` if set, otherwise ``"pardiso"`` when available
    and ``"superlu"`` when not."""
    env = os.environ.get("JIG_SPARSE_SOLVER")
    if env:
        return resolve_solver(env)
    return "pardiso" if pardiso_available() else "superlu"


def resolve_solver(name: str | None) -> str:
    if name is None or name == "auto":
        return default_sparse_solver()
    if name not in SOLVERS:
        from ..errors import ModelError   # here, so this module also loads on its own
        raise ModelError(f"unknown sparse solver {name!r}; known: {', '.join(SOLVERS)}, auto")
    if name == "pardiso" and not pardiso_available():
        raise ImportError("sparse solver 'pardiso' needs pypardiso and MKL: "
                          "uv sync --extra pardiso (x86-64 only)")
    return name


# -- orderings -----------------------------------------------------------------

def nested_dissection(nodes: tuple[int, int, int], leaf: int = 8) -> np.ndarray:
    """Node ids of a structured ``NX x NY x NZ`` node grid (id = i + NX*(j + NY*k))
    in geometric nested-dissection order.

    The box is split across its longest axis by a one-node-thick plane; both
    halves are ordered recursively, then the plane.  Boxes of at most
    ``leaf`` nodes keep their natural order."""
    NX, NY, NZ = nodes
    parts: list[np.ndarray] = []

    def box(lo, hi):
        i, j, k = np.meshgrid(*(np.arange(lo[d], hi[d]) for d in range(3)), indexing="ij")
        return (i + NX * (j + NY * k)).ravel()

    def rec(lo, hi):
        n = [hi[d] - lo[d] for d in range(3)]
        if n[0] * n[1] * n[2] <= leaf or max(n) < 3:
            parts.append(box(lo, hi))
            return
        d = int(np.argmax(n))
        mid = lo[d] + n[d] // 2
        left_hi, right_lo, sep_lo, sep_hi = list(hi), list(lo), list(lo), list(hi)
        left_hi[d], right_lo[d], sep_lo[d], sep_hi[d] = mid, mid + 1, mid, mid + 1
        rec(lo, left_hi)
        rec(right_lo, hi)
        parts.append(box(sep_lo, sep_hi))

    rec((0, 0, 0), (NX, NY, NZ))
    return np.concatenate(parts)


def nested_dissection_dofs(nodes: tuple[int, int, int], free: np.ndarray) -> np.ndarray:
    """``order[k]`` = free-local index of the k-th unknown in nested-dissection
    order (three DOFs per node, kept together)."""
    dofs = (3 * nested_dissection(nodes)[:, None] + np.arange(3)).ravel()
    local = np.full(3 * int(np.prod(nodes)), -1)
    local[free] = np.arange(free.size)
    order = local[dofs]
    return order[order >= 0]


# -- assembly ------------------------------------------------------------------

class FreeBlockPattern:
    """CSR pattern of the free-DOF block of K, and where each element entry goes.

    ``edof`` (Ne, 24) holds each element's DOFs, three per node
    (``3 * node + axis``), and the stacked element matrices are flattened
    as (element, row, column), as ``LinearElastic`` assembles them.  With
    ``order`` the free unknowns are renumbered (``order[k]`` is the
    free-local index placed at position k); with ``upper`` only the upper
    triangle is kept, as symmetric solvers expect."""

    def __init__(self, edof: np.ndarray, free: np.ndarray, ndof: int,
                 order: np.ndarray | None = None, upper: bool = False):
        n = free.size
        new = np.full(ndof, -1, np.int64)
        new[free if order is None else free[order]] = np.arange(n)
        ed = new[edof]                                   # (Ne, 24) in the solver's numbering
        r = np.repeat(ed, 24, axis=1).ravel()            # entry (e, I, J): row ed[e, I]
        c = np.tile(ed, (1, 24)).ravel()                 #                  column ed[e, J]
        keep = (r >= 0) & (c >= 0)
        if upper:
            keep &= r <= c
        key = r[keep] * n + c[keep]
        del r, c
        uniq, slot = np.unique(key, return_inverse=True)
        self.n, self.nnz = n, uniq.size
        self.indices = (uniq % n).astype(np.int32)
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(uniq // n, minlength=n))]).astype(np.int32)
        # Entries that are dropped (fixed DOFs, lower triangle) land in a spare
        # slot past the end, so assembly is one bincount over all entries.
        itype = np.int32 if self.nnz < 2**31 - 1 else np.int64
        self.dest = np.full(keep.size, self.nnz, itype)
        self.dest[keep] = slot

    def values(self, entries: np.ndarray) -> np.ndarray:
        """CSR data for element-matrix entries ``entries`` (same order as iK)."""
        return np.bincount(self.dest, weights=entries, minlength=self.nnz + 1)[:self.nnz]

    def csr(self, entries: np.ndarray) -> sp.csr_matrix:
        return sp.csr_matrix((self.values(entries), self.indices, self.indptr), shape=(self.n, self.n))


# -- factorizations -------------------------------------------------------------

class SuperLUFactor:
    """SuperLU without pivoting on the nested-dissection-ordered free block."""

    name = "superlu"

    def __init__(self, edof, free, ndof, nodes):
        self.order = nested_dissection_dofs(nodes, free)
        self.pattern = FreeBlockPattern(edof, free, ndof, order=self.order)
        self._lu = None

    def factor(self, entries: np.ndarray) -> None:
        p = self.pattern
        # The permuted K is symmetric, so its CSR arrays are also its CSC arrays.
        K = sp.csc_matrix((p.values(entries), p.indices, p.indptr), shape=(p.n, p.n))
        # K is symmetric positive definite, so no pivoting is needed.  Partial
        # pivoting reacts to the tiny diagonals of void regions (emin) and can
        # blow up fill-in.  NATURAL keeps the nested-dissection order.
        self._lu = spla.splu(K, permc_spec="NATURAL", diag_pivot_thresh=0.0,
                             options={"SymmetricMode": True})

    def solve(self, b: np.ndarray) -> np.ndarray:
        x = np.empty_like(b, dtype=float)
        x[self.order] = self._lu.solve(np.ascontiguousarray(b[self.order], dtype=float))
        return x


# What a PARDISO error code means for a jig model (MKL's codes).
_PARDISO_NO_MEMORY = ("not enough memory for the factorization: use a coarser grid, close "
                      "other programs, or run one analysis at a time")
_PARDISO_SINGULAR = "the stiffness matrix is not positive definite; check supports and emin"
_PARDISO_CAUSES = {-2: _PARDISO_NO_MEMORY, -9: _PARDISO_NO_MEMORY,
                   -4: _PARDISO_SINGULAR, -7: _PARDISO_SINGULAR}
_PARDISO_OTHER = "an internal solver error; try JIG_SPARSE_SOLVER=superlu to compare"


class PardisoFactor:
    """MKL PARDISO, real symmetric positive definite (mtype 2), upper triangle."""

    name = "pardiso"

    def __init__(self, edof, free, ndof, nodes=None):
        import pypardiso

        self.pattern = FreeBlockPattern(edof, free, ndof, upper=True)
        s = pypardiso.PyPardisoSolver(mtype=2)
        # Reproducible: by default the result's last bits depend on how many
        # threads MKL uses, which drops when the machine is busy, and over
        # hundreds of optimizer iterations those bits grow into a different
        # design.  Serial METIS plus a fixed iparm(34) (conditional numerical
        # reproducibility) make the solution bitwise the same on any number
        # of threads, for about the same factor time and up to twice the
        # (small) solve time.
        for i, v in {1: 1,     # use the values below, defaults elsewhere
                     2: 2,     # METIS nested-dissection ordering, serial (deterministic)
                     10: 8,    # pivot perturbation 1e-8 (default for SPD)
                     11: 0,    # no scaling (symmetric matrix)
                     12: 0,    # CSR, not transposed
                     13: 0,    # no weighted matching (symmetric matrix)
                     18: -1,   # report nonzeros in the factor
                     34: PARDISO_CNR_THREADS,  # reproducible on 1 to this many threads
                     }.items():
            s.set_iparm(i, v)
        self._s = s
        self._A = None
        self._analysed = False
        self._error = pypardiso.pardiso_wrapper.PyPardisoError
        # Release MKL's memory for this handle when the factor is collected.
        weakref.finalize(self, _pardiso_release, s)

    def _call(self, phase: int, b: np.ndarray) -> np.ndarray:
        # pypardiso's public solve() re-checks and re-hashes A on every call and
        # always repeats the analysis; jig's pattern is fixed, so call phases.
        self._s.set_phase(phase)
        try:
            return self._s._call_pardiso(self._A, b)
        except self._error as e:
            from ..errors import SolverError
            raise SolverError(f"PARDISO failed in phase {phase} ({e}): "
                              f"{_PARDISO_CAUSES.get(getattr(e, 'value', None), _PARDISO_OTHER)}") from e

    def factor(self, entries: np.ndarray) -> None:
        self._A = self.pattern.csr(entries)
        b = np.zeros(self.pattern.n)
        if not self._analysed:
            self._call(11, b)   # ordering + symbolic factorization, once per pattern
            self._analysed = True
        self._call(22, b)       # numeric factorization

    def solve(self, b: np.ndarray) -> np.ndarray:
        """``b`` (n,) or (n, k): PARDISO reads several right-hand sides
        column by column, so a 2-D ``b`` goes in Fortran order."""
        b = np.asarray(b, dtype=float)
        return self._call(33, np.ascontiguousarray(b) if b.ndim == 1 else np.asfortranarray(b))

    @property
    def factor_nnz(self) -> int:
        return int(self._s.get_iparm(18))


def _pardiso_release(s) -> None:
    try:
        s.free_memory(everything=True)
    except Exception:  # interpreter shutdown, MKL already unloaded
        pass


def make_factor(solver: str, edof, free, ndof, nodes):
    cls = {"pardiso": PardisoFactor, "superlu": SuperLUFactor}[resolve_solver(solver)]
    return cls(edof, free, ndof, nodes)
