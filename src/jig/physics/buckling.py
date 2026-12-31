"""Linear (eigenvalue) buckling on 10-node tetrahedra (theory manual §11.4).

``critical_factor(model, stress)``: the least positive ``lambda`` with
``(K + lambda K_g) v = 0``, where ``K_g`` is the geometric stiffness of the
solved case's ``stress``: the factor on that whole stress state at which
the part can leave it sideways.

It is found as the largest ``mu = 1 / lambda`` of ``-K_g v = mu K v``.  ``K``
is positive definite, so every ``mu`` is real; modes of the reversed load
are negative, at the other end of the spectrum, and cannot be mistaken for
the answer.  Lanczos's method in the inner product of ``K`` finds that end
in 10 to 30 steps of one solve each, with the factor of ``K`` the static
solution was made with: nothing is factored again, and no shift has to be
guessed.  (SciPy's ``eigsh`` in the same mode takes three times the solves,
needs ``K`` itself beside its factor, and does not converge for a part in
tension, whose spectrum piles up at zero: its tolerance is relative to an
eigenvalue that is nothing.)
"""

from __future__ import annotations

import numpy as np

from ..errors import SolverError
from .tet import GAUSS_W, TetElastic, TetMesh

#: No mode is looked for past this factor: it is reported as infinite.
FACTOR_MAX = 1000.0
#: Relative residual at which the factor is taken; its error is of second order.
TOL = 1e-5
#: Lanczos steps: at least this many before "no mode" is believed, at most ...
MIN_STEPS = 30
MAX_STEPS = 150

# Voigt [xx, yy, zz, yz, xz, xy] as a symmetric tensor.
_TENSOR = np.array([[0, 5, 4], [5, 1, 3], [4, 3, 2]])


def geometric_stiffness(mesh: TetMesh, stress: np.ndarray, chunk: int = 20_000) -> np.ndarray:
    """``int grad N_a . sigma . grad N_b dV`` (E, 10, 10), N/mm, for Gauss-point
    stress (E, 4, 6).  It comes from the whole quadratic part of Green's
    strain, ``grad u' grad u / 2``, so it is the same for each displacement
    component and does not couple them: ``K_g`` is this times I_3."""
    out = np.empty((mesh.n_elements, 10, 10))
    for i in range(0, mesh.n_elements, chunk):
        s = slice(i, i + chunk)
        det, dNdx = TetMesh(mesh.nodes, mesh.tets[s]).jacobians()
        w = (det * GAUSS_W)[..., None, None]
        out[s] = (dNdx @ (w * stress[s][..., _TENSOR]) @ dNdx.transpose(0, 1, 3, 2)).sum(1)
    return out


def critical_factor(model: TetElastic, stress: np.ndarray) -> float:
    """The buckling factor of ``model`` under the Gauss-point ``stress``
    (E, 4, 6) of all its elements; ``inf`` if there is no mode below
    ``FACTOR_MAX``.  Raises ``SolverError`` if the iteration does not settle
    either way."""
    from .sparse import FreeBlockPattern
    n, free = model.mesh.n_nodes, model.free
    if not free.size or not stress.any():
        return np.inf
    G = FreeBlockPattern(model.mesh.tets, np.arange(n), n).csr(-geometric_stiffness(model.mesh, stress).ravel())
    full = np.zeros(model.ndof)

    def apply(v):
        full[free] = v
        return (G @ full.reshape(-1, 3)).ravel()[free]

    mu = _largest(apply, model.solve_free, free.size, 1.0 / FACTOR_MAX)
    return 1.0 / mu if mu > 0 else np.inf


def _largest(apply, solve, n: int, floor: float, vector: bool = False):
    """The largest eigenvalue ``mu`` of ``G v = mu K v`` (``apply``: G v,
    ``solve``: K^-1 r), or 0 if none exceeds ``floor``.  ``vector``: ``(mu, v)``
    with ``v K v = 1``, or ``(0, None)``.

    Lanczos with full reorthogonalization, in K's inner product: beside each
    basis vector ``v_j`` its ``z_j = K v_j`` is kept, so K is never applied.
    The top Ritz value ``theta`` has an eigenvalue within its residual ``r``.
    The start is random, so that it has a part of every mode, symmetric or
    not, and seeded, so that a run repeats."""
    steps = min(MAX_STEPS, n)
    V, Z = np.empty((steps, n)), np.empty((steps, n))       # pages are taken as rows are filled
    T = np.zeros((steps + 1, steps + 1))
    z = np.random.default_rng(0).standard_normal(n)
    v = solve(z)
    if not v @ z > 0:
        raise SolverError("the stiffness is not positive: something in the model is loose")
    beta = np.sqrt(v @ z)
    for j in range(steps):
        V[j], Z[j] = v / beta, z / beta
        z = apply(V[j])
        T[j, j] = V[j] @ z
        for _ in range(2):
            z -= (V[:j + 1] @ z) @ Z[:j + 1]
        v = solve(z)
        beta = np.sqrt(max(v @ z, 0.0))
        T[j, j + 1] = T[j + 1, j] = beta
        w, S = np.linalg.eigh(T[:j + 1, :j + 1])
        theta, r = w[-1], beta * abs(S[-1, -1])
        if not np.isfinite(theta + r):
            break
        done = beta <= 1e-13 * np.abs(w).max() or j + 1 == n     # the basis holds every mode there is
        if theta > floor and (r <= TOL * theta or done):
            return (float(theta), S[:, -1] @ V[:j + 1]) if vector else float(theta)
        if done or (theta + r <= floor and j + 1 >= MIN_STEPS):
            return (0.0, None) if vector else 0.0
    raise SolverError(f"the buckling eigenvalue did not converge in {steps} steps")
