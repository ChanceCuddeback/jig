"""Sparse direct solvers for the stiffness system K u = f on a voxel grid.

K is symmetric positive definite (void elements keep ``emin`` stiffness) and
its sparsity pattern is fixed by the grid and the supports, so everything
that depends only on the pattern is done once:

* **Assembly.**  :class:`FreeBlockPattern` maps every element-matrix entry
  to its slot in the CSR arrays of the free block, so assembling K for new
  element weights is one compiled pass (``kernels.py``), with no COO
  conversion or slicing.
* **PARDISO** (``pypardiso``, the ``pardiso`` extra; Intel MKL, x86-64
  only): a multithreaded supernodal Cholesky.  Its analysis phase (METIS
  ordering and symbolic factorization) runs once per pattern; each new K
  is a numeric factorization only.  The factor's fill grows faster than
  the grid (about N^(4/3) on a 3D grid), so on fine grids it, not K, is
  what runs out of memory.  PARDISO therefore climbs a ladder of modes,
  taking the first whose estimated peak (from the analysis phase) fits
  the memory budget:

  1. ``double``: the factor in double precision.
  2. ``single``: the factor in single precision, half the memory; the
     solution is brought back to double accuracy by conjugate gradients
     on the double-precision K, preconditioned by that factor (2-4
     iterations, each one SpMV and one triangular solve).
  3. ``ooc``: single precision, with the factor held on disk (MKL's
     out-of-core mode), in a fresh directory removed with the factor.
     Disk-bound, so several times slower, but limited by disk space only.

  Optimization analyses start the ladder at ``double``; shape checks
  (``verify``, through ``pardiso_start("single")``) start at ``single``,
  which factors faster, on models of SINGLE_MIN_UNKNOWNS or more.  The
  difference is the right-hand sides: tens of adjoints per solve, which
  cost ``double`` one solve each and ``single`` 2-4, against one per load
  case for a check.  Under ``auto`` a
  single-precision factor that fails falls back to ``double``.

  ``JIG_PARDISO_MODE=auto|double|single|ooc`` forces a mode (default
  ``auto``); ``JIG_PARDISO_MEMORY`` is the budget in GB (default 60% of
  physical memory, leaving room for jig's own arrays); and
  ``JIG_PARDISO_OOC_DIR`` is where out-of-core files go (default: the
  system temporary directory).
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
The one exception is PARDISO's ``ooc`` mode: MKL's out-of-core
factorization does not honour its reproducibility setting, so its
solutions agree across thread counts to ~1e-12, not bitwise.  It is the
last resort, for checks too large for memory, not for long optimizations.
"""

from __future__ import annotations

import contextlib
import contextvars
import ctypes
import functools
import os
import shutil
import sys
import tempfile
import weakref

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .. import kernels

SOLVERS = ("pardiso", "superlu")
# PARDISO's results are bitwise independent of the thread count up to this.
PARDISO_CNR_THREADS = 32
PARDISO_MODES = ("double", "single", "ooc")
# Default PARDISO memory budget, as a fraction of physical memory.  The rest
# is for what PARDISO's estimate does not count: K's CSR arrays, the element
# matrices and their assembly map, the fields and the right-hand sides.
PARDISO_MEMORY_FRACTION = 0.6
# Mixed-precision solves: conjugate-gradient stopping tolerance (relative
# residual) and iteration cap.  Reached in 2-4 iterations in practice.
REFINE_TOL = 1e-12
REFINE_MAXITER = 50
# Below this many unknowns a check starts at double after all: the factor
# is cheap, and solving each load case's column on its own (for
# reproducibility) costs more than the single-precision factor saves.
# Measured on shape checks: 23k unknowns (motor mount, 5 mm, 4 cases)
# 3.3 s double, 4.9 s single; 334k (same, 2 mm) 79 s and 67 s; 607k
# (bracket, 1 mm) 85 s and 55 s.
SINGLE_MIN_UNKNOWNS = 100_000


@functools.cache
def physical_memory() -> int:
    """Installed memory in bytes (0 if it cannot be read)."""
    try:
        if sys.platform == "win32":
            class _Status(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = _Status()
            st.dwLength = ctypes.sizeof(_Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return int(st.ullTotalPhys)
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return 0


def pardiso_memory_budget() -> float:
    """Bytes PARDISO may use before stepping down the mode ladder:
    ``$JIG_PARDISO_MEMORY`` GB if set, else a fraction of physical memory
    (unlimited if that cannot be read)."""
    env = os.environ.get("JIG_PARDISO_MEMORY")
    if env:
        return float(env) * 1e9
    return PARDISO_MEMORY_FRACTION * physical_memory() or float("inf")


def pardiso_mode() -> str:
    """``$JIG_PARDISO_MODE``: ``auto`` (default) or one of PARDISO_MODES."""
    mode = os.environ.get("JIG_PARDISO_MODE", "auto") or "auto"
    if mode != "auto" and mode not in PARDISO_MODES:
        from ..errors import ModelError
        raise ModelError(f"unknown JIG_PARDISO_MODE {mode!r}; known: auto, {', '.join(PARDISO_MODES)}")
    return mode


# Where ``auto`` starts on the ladder for factors made in this context:
# "double" (optimization: tens of adjoint right-hand sides per solve, each
# one solve in double precision and 2-4 in single) or "single" (checks: one right-hand side per load case,
# where the single-precision factor's speed wins).  See ``pardiso_start``.
_START = contextvars.ContextVar("jig_pardiso_start", default="double")


@contextlib.contextmanager
def pardiso_start(mode: str):
    """Start ``auto``'s ladder at ``mode`` ("double" or "single") for the
    PARDISO factors of every ``LinearElastic`` built inside the block.
    ``verify`` (every shape check) uses "single"."""
    if mode not in PARDISO_MODES[:2]:
        raise ValueError(f"pardiso_start: 'double' or 'single', not {mode!r}")
    token = _START.set(mode)
    try:
        yield
    finally:
        _START.reset(token)


def pardiso_start_mode() -> str:
    return _START.get()


class _NotConverged(Exception):
    pass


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


def nested_dissection_dofs(nodes: tuple[int, int, int], free: np.ndarray,
                           per_node: int = 3) -> np.ndarray:
    """``order[k]`` = free-local index of the k-th unknown in nested-dissection
    order (``per_node`` unknowns per node, kept together)."""
    dofs = (per_node * nested_dissection(nodes)[:, None] + np.arange(per_node)).ravel()
    local = np.full(per_node * int(np.prod(nodes)), -1)
    local[free] = np.arange(free.size)
    order = local[dofs]
    return order[order >= 0]


# -- assembly ------------------------------------------------------------------

class FreeBlockPattern:
    """CSR pattern of the free-DOF block of K, and where each element entry goes.

    ``edof`` (Ne, k) holds each element's k unknowns (displacements:
    ``3 * node + axis``, k = 24 for the voxel hexahedron and 30 for the
    10-node tetrahedron; temperatures: one per node), and the stacked element matrices are flattened
    as (element, row, column), as ``LinearElastic`` assembles them.  With
    ``order`` the free unknowns are renumbered (``order[k]`` is the
    free-local index placed at position k); with ``upper`` only the upper
    triangle is kept, as symmetric solvers expect.  ``links`` (M, 2): pairs
    of elements whose unknowns are tied to each other too, where one body
    touches another (``extra``)."""

    def __init__(self, edof: np.ndarray, free: np.ndarray, ndof: int,
                 order: np.ndarray | None = None, upper: bool = False, links: np.ndarray | None = None):
        n = free.size
        new = np.full(ndof, -1, np.int64)
        new[free if order is None else free[order]] = np.arange(n)
        # ``dest``: each element entry's slot, (Ne, k, k).  Entries that are
        # dropped (fixed DOFs, lower triangle) have a spare slot past the end,
        # and so have the diagonal entries of fixed DOFs.
        indptr, self.indices, self.dest, diag = kernels.csr_pattern(new[edof], n, upper)
        self.links = None
        if links is not None and len(links):
            indptr, diag = self._link(new[edof[links]], indptr, diag, n, upper)
        self.n, self.nnz = n, int(indptr[-1])
        if self.nnz >= 2**31 - 1:
            raise MemoryError(f"the stiffness matrix has {self.nnz:.3g} entries, past 32-bit indices")
        self.indptr = indptr.astype(np.int32)
        self.diag_dest = np.full(ndof, self.nnz, np.int32)
        self.diag_dest[new >= 0] = diag[new[new >= 0]]
        #: Element matrices added to those of ``values``: (elements, (n, k, k)),
        #: or None.  What a contact stiffens (``physics/contact.py``).  With
        #: ``links``, a third entry (M, 2 k, 2 k) on the unknowns of each pair.
        self.extra: tuple | None = None
        #: Entries that never change, (nnz + 1,), of the elements past those
        #: that ``weights`` is given for (``physics/joined.py``); or None.
        self.constant: np.ndarray | None = None

    def _link(self, ed, indptr, diag, n, upper):
        """Widen the pattern by the pairs' own, ``ed`` (M, 2, k)."""
        ed = ed.reshape(len(ed), -1).astype(np.int64)
        rows, cols = (np.broadcast_to(a, (len(ed),) + (ed.shape[1],) * 2).ravel()
                      for a in (ed[:, :, None], ed[:, None, :]))
        kept = (rows >= 0) & (cols >= (rows if upper else 0))
        old = np.repeat(np.arange(n), np.diff(indptr)) * n + self.indices
        key = np.union1d(old, rows[kept] * n + cols[kept])
        moved = np.append(np.searchsorted(key, old), len(key)).astype(np.int32)
        self.links = np.full(rows.size, len(key), np.int32)
        self.links[kept] = np.searchsorted(key, rows[kept] * n + cols[kept])
        self.dest, self.indices = moved[self.dest], (key % n).astype(np.int32)
        return np.searchsorted(key, np.arange(n + 1) * n), moved[diag]

    def values(self, entries: np.ndarray, diag: np.ndarray | None = None,
               weights: np.ndarray | None = None) -> np.ndarray:
        """CSR data for element-matrix entries ``entries``, flattened as
        (element, row, column), plus ``diag`` (ndof,) on the diagonal if
        given.  With ``weights`` (Ne, Q), ``entries`` is instead a basis
        (Q, k, k) of element matrices, summed with them."""
        if weights is None:
            data = kernels.assemble(self.dest, np.ascontiguousarray(entries, dtype=float).ravel(), self.nnz)
        else:
            data = kernels.assemble_weighted(self.dest[:len(weights)], np.ascontiguousarray(weights, dtype=float),
                                             np.ascontiguousarray(entries, dtype=float), self.nnz)
        if self.constant is not None:
            data = data + self.constant
        if diag is not None:
            data += np.bincount(self.diag_dest, weights=diag, minlength=self.nnz + 1)
        if self.extra is not None:
            els, ke = self.extra[:2]
            data += np.bincount(self.dest.reshape(len(self.dest), -1)[els].ravel(), weights=ke.ravel(),
                                minlength=self.nnz + 1)
            if self.links is not None:
                data += np.bincount(self.links, weights=self.extra[2].ravel(), minlength=self.nnz + 1)
        return data[:self.nnz]

    def csr(self, entries: np.ndarray, diag: np.ndarray | None = None,
            weights: np.ndarray | None = None) -> sp.csr_matrix:
        return sp.csr_matrix((self.values(entries, diag, weights), self.indices, self.indptr),
                             shape=(self.n, self.n))


# -- factorizations -------------------------------------------------------------

class SuperLUFactor:
    """SuperLU without pivoting on the free block, in nested-dissection
    order on a voxel grid (``nodes``), else SuperLU's minimum-degree order."""

    name = "superlu"

    def __init__(self, edof, free, ndof, nodes, links=None, order=None):
        self.order = order if nodes is None else nested_dissection_dofs(
            nodes, free, ndof // int(np.prod(nodes)))
        self.pattern = FreeBlockPattern(edof, free, ndof, order=self.order, links=links)
        self._lu = None

    def factor(self, entries: np.ndarray, diag: np.ndarray | None = None,
               weights: np.ndarray | None = None) -> None:
        p = self.pattern
        # The permuted K is symmetric, so its CSR arrays are also its CSC arrays.
        K = sp.csc_matrix((p.values(entries, diag, weights), p.indices, p.indptr), shape=(p.n, p.n))
        # K is symmetric positive definite, so no pivoting is needed.  Partial
        # pivoting reacts to the tiny diagonals of void regions (emin) and can
        # blow up fill-in.  NATURAL keeps the nested-dissection order.
        self._lu = None                 # let the last one go before there are two
        self._lu = spla.splu(K, permc_spec="NATURAL" if self.order is not None else "MMD_AT_PLUS_A",
                             diag_pivot_thresh=0.0, options={"SymmetricMode": True})

    def solve(self, b: np.ndarray) -> np.ndarray:
        if self.order is None:
            return self._lu.solve(np.ascontiguousarray(b, dtype=float))
        x = np.empty_like(b, dtype=float)
        x[self.order] = self._lu.solve(np.ascontiguousarray(b[self.order], dtype=float))
        return x


# What a PARDISO error code means for a jig model (MKL's codes).
_PARDISO_NO_MEMORY = ("not enough memory for the factorization: lower JIG_PARDISO_MEMORY "
                      "(GB) so PARDISO switches to single precision or out-of-core sooner, "
                      "set JIG_PARDISO_MODE=ooc, use a coarser grid, or close other programs")
_PARDISO_SINGULAR = "the stiffness matrix is not positive definite; check supports and emin"
_PARDISO_OOC_MEMORY = ("not enough memory for the out-of-core factorization's in-memory part: "
                       "raise JIG_PARDISO_MEMORY (GB), which sets its size")
_PARDISO_CAUSES = {-2: _PARDISO_NO_MEMORY, -9: _PARDISO_OOC_MEMORY,
                   -4: _PARDISO_SINGULAR, -7: _PARDISO_SINGULAR}
_PARDISO_OTHER = "an internal solver error; try JIG_SPARSE_SOLVER=superlu to compare"


class PardisoFactor:
    """MKL PARDISO, real symmetric positive definite (mtype 2), upper triangle.

    ``mode`` is one of PARDISO_MODES, or ``None`` for ``$JIG_PARDISO_MODE``
    (``auto``: the first mode from ``start`` down whose estimated peak
    memory fits the budget; see the module docstring).  After the first
    ``factor`` call, ``self.mode`` is the mode in use and
    ``self.peak_bytes`` PARDISO's estimate of its peak memory in that mode.

    Under ``auto``, a single-precision factor that fails (a zero pivot, or
    conjugate gradients that do not converge) is replaced by a double one
    and the failed step repeated: ``self.fell_back`` is then True.  A mode
    forced by name raises instead."""

    name = "pardiso"

    def __init__(self, edof, free, ndof, nodes=None, mode: str | None = None,
                 start: str = "double", links=None):
        import pypardiso

        self.pattern = FreeBlockPattern(edof, free, ndof, upper=True, links=links)
        s = pypardiso.PyPardisoSolver(mtype=2)
        # Reproducible: by default the result's last bits depend on how many
        # threads MKL uses, which drops when the machine is busy, and over
        # hundreds of optimizer iterations those bits grow into a different
        # design.  Serial METIS plus a fixed iparm(34) (conditional numerical
        # reproducibility) make the factor, and the solution for one
        # right-hand side, bitwise the same on any number of threads, for
        # about the same factor time and up to twice the (small) solve time.
        # Several right-hand sides need more: see _solve_factor.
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
        self._A = None        # K's upper triangle, double precision
        self._A32 = None      # the same in single precision (single and ooc modes)
        self._diag = None
        self.mode = None      # set by the analysis, on the first factor()
        self.peak_bytes = None
        self._mode_request = mode
        self._start = start
        self._auto = False      # the mode came from the ladder (may fall back)
        self.fell_back = False
        self._ooc_dir = None
        self._error = pypardiso.pardiso_wrapper.PyPardisoError
        # Release MKL's memory (and any out-of-core files) when the factor
        # is collected.
        self._paths: list[str] = []
        weakref.finalize(self, _pardiso_release, s, self._paths)

    @property
    def single(self) -> bool:
        return self.mode in ("single", "ooc")

    def _call(self, phase: int, b: np.ndarray) -> np.ndarray:
        # pypardiso's public solve() re-checks and re-hashes A on every call,
        # always repeats the analysis and accepts only float64; jig's pattern
        # is fixed, so call phases.  The arrays go to MKL as raw pointers:
        # with iparm(28) = 1 (single precision) A, b and x must be float32.
        if self._ooc_dir:
            # MKL reads where to put the factor from the environment, when it
            # analyses; per factor, so two out-of-core factors never share files.
            os.environ["MKL_PARDISO_OOC_PATH"] = os.path.join(self._ooc_dir, "")
            os.environ["MKL_PARDISO_OOC_MAX_CORE_SIZE"] = str(max(1, int(pardiso_memory_budget() / 2**20)))
            os.environ["MKL_PARDISO_OOC_KEEP_FILE"] = "0"
        self._s.set_phase(phase)
        try:
            return self._s._call_pardiso(self._A32 if self.single else self._A, b)
        except self._error as e:
            from ..errors import SolverError
            raise SolverError(f"PARDISO failed in phase {phase} ({e}): "
                              f"{_PARDISO_CAUSES.get(getattr(e, 'value', None), _PARDISO_OTHER)}") from e

    def _peak(self) -> int:
        """PARDISO's estimate of its peak memory (bytes), after the analysis:
        max(symbolic peak, permanent + numerical factorization), MKL's iparm
        15-17 in KiB."""
        ip = lambda i: int(self._s.get_iparm(i))
        return 1024 * max(ip(15), ip(16) + ip(17))

    def _set_mode(self, mode: str) -> None:
        self.mode = mode
        self._s.set_iparm(28, 1 if self.single else 0)     # precision of the factor
        self._s.set_iparm(60, 2 if mode == "ooc" else 0)   # factor on disk
        if mode == "ooc" and not self._ooc_dir:
            self._ooc_dir = tempfile.mkdtemp(prefix="jig-pardiso-", dir=os.environ.get("JIG_PARDISO_OOC_DIR"))
            self._paths.append(self._ooc_dir)
        if self.single and self._A32 is None:
            self._A32 = self._as_single(self._A)

    def _as_single(self, A) -> sp.csr_matrix:
        return sp.csr_matrix((A.data.astype(np.float32), A.indices, A.indptr), shape=A.shape)

    def _analyse(self) -> None:
        """Ordering and symbolic factorization, once per pattern, in the first
        mode on the ladder whose estimated peak fits the budget."""
        request = self._mode_request or pardiso_mode()
        self._auto = request == "auto"
        start = "double" if self.pattern.n < SINGLE_MIN_UNKNOWNS else self._start
        ladder = PARDISO_MODES[PARDISO_MODES.index(start):] if self._auto else (request,)
        budget = pardiso_memory_budget()
        for mode in ladder:
            self._set_mode(mode)
            self._call(11, np.zeros(self.pattern.n, np.float32 if self.single else float))
            self.peak_bytes = self._peak()
            if self.peak_bytes <= budget or mode == ladder[-1]:
                break
            self._s.free_memory(everything=True)

    def factor(self, entries: np.ndarray, diag: np.ndarray | None = None,
               weights: np.ndarray | None = None) -> None:
        """Numeric factorization of the free block of K, element entries
        ``entries`` plus ``diag`` (ndof,) on the diagonal (springs);
        ``weights`` as in ``FreeBlockPattern.values``."""
        self._A = self.pattern.csr(entries, diag, weights)
        self._A32 = self._as_single(self._A) if self.single else None
        if self.mode is None:
            self._analyse()
        self._diag = self._A.diagonal() if self.single else None   # for K x in (3.6a)
        try:
            self._factor_numeric()
        except Exception as e:
            code = getattr(e.__cause__, "value", None)
            if not (self.single and self._auto and code in (-4, -7)):
                raise
            self._fall_back()

    def _factor_numeric(self) -> None:
        z = np.zeros(self.pattern.n, np.float32 if self.single else float)
        self._call(22, z)       # numeric factorization

    def _fall_back(self) -> None:
        """Replace the single-precision factor by a double one (same K)."""
        self._s.free_memory(everything=True)
        self._A32 = self._diag = None
        self._set_mode("double")
        self._call(11, np.zeros(self.pattern.n))
        self.peak_bytes = self._peak()
        self.fell_back = True
        self._factor_numeric()

    def _solve_factor(self, b: np.ndarray) -> np.ndarray:
        """Solve with the factor alone, in its own precision, one right-hand
        side per call.

        How MKL splits a batch depends on how many threads it has, and so do
        the last bits, whatever ``iparm(34)`` and ``MKL_CBWR`` say (MKL
        2026.2, Intel and AMD).  A batch takes a fourth to a tenth of the
        time for 64 columns, but none of the ways tried makes it
        reproducible: ``iparm(25)`` (a sequential solve) is ignored with
        ``iparm(34)``; multiples of 16 columns agree on 1 to 4 threads, not
        on 7 or more; and one MKL thread for the solve only breaks the next
        numeric factorization, which must have the analysis's threads.

        Out of core, every call reads the factor from disk, so the columns
        go together; that mode is not reproducible anyway."""
        dtype = np.float32 if self.single else float
        b = np.asarray(b, dtype=dtype)
        if b.ndim == 1:
            return self._call(33, np.ascontiguousarray(b))
        if self.mode == "ooc":
            return self._call(33, np.asfortranarray(b))
        x = np.empty(b.shape, dtype, order="F")
        for j in range(b.shape[1]):
            x[:, j] = self._call(33, np.ascontiguousarray(b[:, j]))
        return x

    def _matvec(self, x: np.ndarray) -> np.ndarray:
        """K x from the stored upper triangle, in double precision."""
        A, d = self._A, self._diag
        return A @ x + A.T @ x - (d[:, None] * x if x.ndim == 2 else d * x)

    def solve(self, b: np.ndarray) -> np.ndarray:
        """``b`` (n,) or (n, k), several right-hand sides."""
        if self.single:
            try:
                return self._solve_refined(np.asarray(b, dtype=float))
            except _NotConverged as e:
                if not self._auto:
                    from ..errors import SolverError
                    raise SolverError(f"{e}; set JIG_PARDISO_MODE=double (needs about twice "
                                      "the memory)") from None
                self._fall_back()
        return self._solve_factor(b)

    def _solve_refined(self, b: np.ndarray) -> np.ndarray:
        """Mixed precision: conjugate gradients on K in double precision,
        preconditioned by the single-precision factor, each column of ``b``
        to a relative residual of REFINE_TOL.  The factor's error (~1e-3
        relative) is far below 1, so CG converges in a few iterations.  Every
        reduction is NumPy's (not BLAS's) and the in-core preconditioner
        solves one column at a time, so the result is the same on any number
        of threads (out of core: see the module docstring)."""
        B = b[:, None] if b.ndim == 1 else b
        x = np.zeros_like(B)
        nb = np.sqrt((B * B).sum(axis=0))
        act = np.flatnonzero(nb > 0)
        if not act.size:            # every column zero (PARDISO rejects nrhs = 0)
            return x[:, 0] if b.ndim == 1 else x
        r = B[:, act].copy()
        z = self._precondition(r)
        p = z.copy()
        rz = (r * z).sum(axis=0)
        for _ in range(REFINE_MAXITER):
            q = self._matvec(p)
            alpha = rz / (p * q).sum(axis=0)
            x[:, act] += alpha * p
            r -= alpha * q
            done = np.sqrt((r * r).sum(axis=0)) <= REFINE_TOL * nb[act]
            if done.all():
                break
            if done.any():
                keep = ~done
                act, r, p, rz = act[keep], r[:, keep], p[:, keep], rz[keep]
            z = self._precondition(r)
            rz_new = (r * z).sum(axis=0)
            p = z + (rz_new / rz) * p
            rz = rz_new
        else:
            raise _NotConverged(f"PARDISO's single-precision factor did not converge to a relative "
                                f"residual of {REFINE_TOL:g} in {REFINE_MAXITER} iterations")
        return x[:, 0] if b.ndim == 1 else x

    def _precondition(self, r: np.ndarray) -> np.ndarray:
        """The factor's solve of each column of ``r`` (n, k), in double.  (In
        C order: the rounding of NumPy's sums depends on the layout.)"""
        return np.asarray(self._solve_factor(r), dtype=float, order="C")

    @property
    def factor_nnz(self) -> int:
        # MKL reports it in a 32-bit integer: modulo 2**32 past 4.3e9 entries.
        return int(self._s.get_iparm(18)) % 2**32


def _pardiso_release(s, paths) -> None:
    try:
        s.free_memory(everything=True)
    except Exception:  # interpreter shutdown, MKL already unloaded
        pass
    for p in paths:
        shutil.rmtree(p, ignore_errors=True)


def make_factor(solver: str, edof, free, ndof, nodes, pardiso_start: str = "double", links=None, order=None):
    """A factorization for ``solver``; ``pardiso_start`` is where PARDISO's
    ``auto`` ladder starts (see ``pardiso_start``).  ``links``: see
    ``FreeBlockPattern``.  ``order``: SuperLU's, where ``nodes`` is None."""
    if resolve_solver(solver) == "pardiso":
        return PardisoFactor(edof, free, ndof, nodes, start=pardiso_start, links=links)
    return SuperLUFactor(edof, free, ndof, nodes, links, order)
