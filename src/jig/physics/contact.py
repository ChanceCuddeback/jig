"""Contact and preload on a linear elastic model (theory manual §3.10).

The model is linear but for what happens at the contact points, so its
stiffness is factored once, with springs ``base`` standing in for the
contacts, and everything nonlinear is solved on the few unknowns that touch
something.

``Points`` holds the points where a surface may touch an obstacle and the law
there: a stiff penalty ``p = kn max(-g, 0)`` for the gap ``g``, and Coulomb
friction as an elastic stick up to ``mu p``.  Nothing in it knows the mesh or
the obstacle, only each point's interpolation from the nodes, its area,
normal and gap, so the voxel and the tetrahedral models share it.

``solve`` finds the equilibrium by Newton's method.  With ``P = K + base``
factored, one step solves ``(P + E) u = b``, where ``E`` (the contacts'
stiffness less ``base``) lives on the touching unknowns ``S`` alone:

    x + (P^-1 E x)_S = (P^-1 b)_S,    u = P^-1 (b - E x),

by GMRES on ``x = u_S``, one solve with the factor per iteration.  Where most
of the points have let go, ``base`` is far off and that takes hundreds of
them, so ``P`` is factored again with what holds now (``REFACTOR``)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ..errors import ModelError, SolverError

#: Penalty stiffness over E / h: a layer of a tenth of an element's
#: thickness, as soft as the part, between it and the obstacle.
PENALTY = 10.0
#: Tangential stiffness of a point that sticks, over the normal one: about
#: a solid's shear over its Young's modulus.
STICK = 0.4
MAX_NEWTON = 60
#: GMRES goes on until the residual is this small, over the load's or, sooner,
#: over the last step's.
TOL, STEP_TOL = 1e-10, 1e-3
#: Iterations of GMRES past which a new factor is cheaper, and the share of
#: ``base`` that points which let go keep in it, so that it stays regular.
REFACTOR, FLOOR = 40, 1e-4


@dataclass
class State:
    """What friction remembers: each point's tangential traction (P, 3), MPa,
    and its displacement when that was reached."""
    traction: np.ndarray
    at: np.ndarray


@dataclass
class Found:
    """The contacts in one load case, per point: ``pressure`` MPa, tangential
    ``shear`` (P, 3) on the part, MPa, the ``gap`` left, mm, and whether it
    ``slips``."""
    pressure: np.ndarray
    shear: np.ndarray
    gap: np.ndarray
    slips: np.ndarray
    iterations: int = 0


@dataclass
class Points:
    """``N`` (P, n): each point's displacement from the nodes'; ``area`` mm^2;
    ``normal`` (P, 3) out of the obstacle; ``gap`` mm; ``kn`` MPa/mm; ``mu``."""
    N: sp.csr_matrix
    area: np.ndarray
    normal: np.ndarray
    gap: np.ndarray
    kn: np.ndarray
    mu: np.ndarray
    which: np.ndarray                   # the contact each belongs to
    size: float = 1.0                   # of the elements, mm

    def __post_init__(self):
        self.B = sp.kron(self.N, sp.identity(3), format="csr")
        self.BT = self.B.T.tocsr()
        self.kt = np.where(self.mu > 0, STICK * self.kn, 0.0)

    def fresh(self) -> State:
        return State(np.zeros_like(self.normal), np.zeros_like(self.normal))

    def base(self, found: Found | None = None) -> np.ndarray:
        """Springs (3 n,) that stand in for all the points, closed and
        sticking, lumped at the nodes; or for those that touch and stick in
        ``found``."""
        kn, kt = (self.kn, self.kt) if found is None else (
            self.kn * (found.pressure > 0), self.kt * ((found.pressure > 0) & ~found.slips))
        k = self.normal ** 2 * kn[:, None] + (1 - self.normal ** 2) * kt[:, None]
        return np.abs(self.BT) @ (self.area[:, None] * k).ravel()

    def law(self, u: np.ndarray, old: State, glued=False):
        """Tractions on the part (P, 3) for displacements ``u`` (3 n,), minus
        their derivative by each point's displacement (P, 3, 3), and a
        ``Found``.  ``glued`` (P,): points that touch and stick whatever their gap."""
        at, n = (self.B @ u).reshape(-1, 3), self.normal
        g = self.gap + (n * at).sum(1)
        closed = (g <= 0) | glued
        p = np.where(closed, -self.kn * g, 0.0)
        nn = n[:, :, None] * n[:, None, :]
        tangent = np.eye(3) - nn
        move = at - old.at
        trial = old.traction - self.kt[:, None] * (move - n * (n * move).sum(1, keepdims=True))
        size, most = np.linalg.norm(trial, axis=1), self.mu * p
        slips = closed & (size > most) & ~np.asarray(glued)
        m = trial / np.maximum(size, 1e-300)[:, None]
        shear = np.where(slips[:, None], most[:, None] * m, trial) * closed[:, None]
        ratio = np.where(slips, most / np.maximum(size, 1e-300), 1.0)
        D = (self.kn * closed)[:, None, None] * nn
        D += (self.kt * ratio * closed)[:, None, None] * tangent
        mm, mn = m[:, :, None] * m[:, None, :], m[:, :, None] * n[:, None, :]
        D -= (self.kt * ratio * slips)[:, None, None] * mm
        D += (self.mu * self.kn * slips)[:, None, None] * mn
        return p[:, None] * n + shear, D, Found(p, shear, g, slips)

    def nearest(self, u: np.ndarray):
        """Where nothing touches at ``u``: the points about to, to begin from."""
        g = self.gap + (self.normal * (self.B @ u).reshape(-1, 3)).sum(1)
        if not g.size or g.min() <= 0:
            return False
        return g <= g.min() + 0.1 * self.size

    def force(self, traction: np.ndarray) -> np.ndarray:
        """Nodal forces (3 n,) of tractions (P, 3)."""
        return self.BT @ (self.area[:, None] * traction).ravel()

    def stiffness(self, D: np.ndarray) -> sp.csr_matrix:
        P = len(D)
        block = sp.bsr_matrix((self.area[:, None, None] * D, np.arange(P), np.arange(P + 1)), shape=(3 * P, 3 * P))
        return (self.BT @ block @ self.B).tocsr()

    def state(self, u: np.ndarray, found: Found) -> State:
        return State(found.shear.copy(), (self.B @ u).reshape(-1, 3))


class ContactProblem:
    """``factor(k)`` factors ``P = K + diag(k)`` and returns ``r -> P^-1 r`` on
    all unknowns, 0 at held ones; ``springs`` (ndof,) the real ones;
    ``nodes`` (n, 3) and the ``fixed`` DOFs, to tell when nothing holds the part."""

    def __init__(self, factor, points: Points, springs: np.ndarray, nodes: np.ndarray, fixed: np.ndarray):
        self.factor, self.points, self.springs = factor, points, springs
        self.slow = False
        self.nodes, self.fixed, self.size = nodes, fixed, float(np.ptp(nodes, axis=0).max())
        self.all = points.base()
        self.rebase(self.all)

    def rebase(self, base: np.ndarray, floor: float = FLOOR) -> None:
        """Factor again with ``base`` in place of the contacts, and ``floor``
        of the full one where they let go."""
        self.base = np.maximum(base, floor * self.all)
        self._P = None                       # let the old factor go first
        self._P = self.factor(self.base + self.springs)

    def run(self, F: np.ndarray, preload: np.ndarray | None = None) -> tuple[np.ndarray, Found, np.ndarray]:
        """The displacements, contacts and spring forces (on the part, (ndof,))
        under the loads ``F``.  With ``preload`` (ndof,), the force that the
        springs are tightened to first, with nothing else on the part."""
        old, u, held = self.points.fresh(), np.zeros(F.size), np.zeros(F.size)
        if preload is not None and preload.any():
            u, found = self.newton(preload, np.zeros(F.size), old, u)
            old, held = self.points.state(u, found), preload + self.springs * u
        u, found = self.newton(F + held, self.springs, old, u)
        return u, found, held - self.springs * u

    def newton(self, F, springs, old: State, u):
        """Equilibrium of K u + springs u = F + contacts, from ``u``."""
        pts, before = self.points, None
        for it in range(1, MAX_NEWTON + 1):
            glued = pts.nearest(u) if it == 1 else False
            t, D, found = pts.law(u, old, glued)
            closed = np.stack([found.gap <= 0, found.slips])
            C = pts.stiffness(D)
            b = F + pts.force(t) + C @ u
            if self.slow:
                self.rebase(C.diagonal())
            try:
                new = self.step(C + sp.diags(springs - self.springs - self.base, format="csr"), b, u)
            except SolverError:
                self.refuse_loose(C, springs)
                raise
            size = np.abs(new).max()
            if not size < self.size:
                self.refuse_loose(C, springs)
            change = np.abs(new - u).max()
            if before is not None and it > 12 and (it % 3 == 0):
                new = 0.5 * (new + u)              # points that swap state for ever
            u, last, before = new, before, closed
            if last is not None and np.array_equal(last, closed) and change <= 1e-7 * size:
                found.iterations = it
                return u, pts.law(u, old)[2]
        if change <= 1e-4 * size:
            found.iterations = it
            return u, pts.law(u, old)[2]
        raise SolverError(f"the contacts did not settle in {MAX_NEWTON} steps (last change "
                          f"{change / size:.1%} of the displacement)")

    def refuse_loose(self, C, springs) -> None:
        """Raise ``ModelError`` if some rigid motion meets no resistance from
        what holds the part now: contacts ``C``, ``springs``, fixed DOFs."""
        x = (self.nodes - self.nodes.mean(0)) / self.size
        R = np.zeros((x.size, 6))
        for i in range(3):
            R[i::3, i] = 1.0
            R[:, 3 + i] = np.cross(np.eye(3)[i], x).ravel()
        k = C.diagonal() + springs
        k[self.fixed] = max(k.max(), 1.0)
        S = C - sp.diags(C.diagonal()) + sp.diags(k)
        w = np.linalg.eigvalsh(R.T @ (0.5 * (S + S.T) @ R))
        if w[0] <= 1e-9 * w[-1]:
            raise ModelError("nothing holds the part: its contacts let go or slide under the load, and no support "
                             "stops it.  Contacts only push, and friction holds only what is pressed")

    def step(self, E, b, guess, transpose: bool = False):
        """(P + E)^-1 b, or with ``transpose`` (P + E^T)^-1 b."""
        self.slow = False
        E = (E.T if transpose else E).tocsr()
        S = np.flatnonzero(np.diff(E.indptr) + np.bincount(E.indices, minlength=E.shape[0]))
        y = self._P(b)
        if not S.size:
            return y
        Es = E[S][:, S]
        full = np.zeros(b.size)

        def put(x):
            full[S] = Es @ x
            return full
        x, its = gmres(lambda v: v + self._P(put(v))[S], y[S], guess[S])
        self.slow = its > REFACTOR
        return y - self._P(put(x))


def gmres(A, b, x0, most: int = 400) -> tuple[np.ndarray, int]:
    """GMRES (Saad & Schultz 1986) without restarts, since the vectors are
    short: the solution and the iterations it took."""
    r = b - A(x0)
    beta = np.linalg.norm(r)
    goal = max(TOL * np.linalg.norm(b), STEP_TOL * beta)
    if beta <= TOL * max(np.linalg.norm(b), 1e-300):
        return x0, 0
    V, H = [r / beta], np.zeros((most + 1, most))
    for j in range(most):
        w = A(V[j])
        for _ in range(2):
            Q = np.array(V)
            h = Q @ w
            w = w - h @ Q
            H[:j + 1, j] += h
        H[j + 1, j] = np.linalg.norm(w)
        e = np.zeros(j + 2)
        e[0] = beta
        y, *_ = np.linalg.lstsq(H[:j + 2, :j + 1], e, rcond=None)
        if np.linalg.norm(H[:j + 2, :j + 1] @ y - e) <= goal or H[j + 1, j] <= 1e-14 * beta:
            return x0 + y @ np.array(V[:j + 1]), j + 1
        V.append(w / H[j + 1, j])
    raise SolverError(f"the contact equations did not converge in {most} iterations")
