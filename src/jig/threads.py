"""Thread pools jig pins so that its results do not depend on the machine.

NumPy and SciPy ship OpenBLAS, which by default starts one thread per core
and splits long reductions (dot products, matrix products) across them.
The rounding of a split sum depends on the number of pieces, so the same
analysis gives different last bits on 2 threads and on 16: the 2.5 mm and
1.5 mm brackets' shape analyses did, and an optimizer turns such
differences into a different design over a few hundred iterations (a
5 mm generative run drifted from iteration 267 on).  On one thread
OpenBLAS sums in a fixed order.  jig's analyses are not BLAS-bound, so one
thread cost no measurable time on the bracket at 2.5 and 1.5 mm.

MKL, which runs PARDISO, is left alone: PARDISO runs in its reproducible
mode (``physics/sparse.py``), whose results do not depend on its thread
count, and it is where the threads pay.
"""

from __future__ import annotations

from contextlib import contextmanager

from threadpoolctl import ThreadpoolController

#: Thread pools pinned to one thread while jig computes (threadpoolctl's
#: ``internal_api`` names).
PINNED = ("openblas",)


@contextmanager
def serial_blas():
    """Run the block (or, as ``@serial_blas()``, the function) with OpenBLAS
    on one thread, and restore the previous limits after.  Nests freely.
    Other libraries' thread pools, MKL's included, are not touched."""
    pools = ThreadpoolController().select(internal_api=list(PINNED))
    if not pools.lib_controllers:
        yield
        return
    with pools.limit(limits=1):
        yield
