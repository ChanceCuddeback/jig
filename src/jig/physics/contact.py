"""Contact and preload on a linear elastic model (theory manual §3.10).

The model is linear but for what happens at the contact points, so its
stiffness is factored once, with a stiffness ``base`` standing in for
the contacts, and everything nonlinear is solved on the few unknowns that touch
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
ADJOINT_TOL = 1e-8
#: The last change of the displacements, over the displacements.
SETTLED = 1e-9
#: Iterations of GMRES past which a new factor is cheaper, and the share of
#: ``base`` that points which let go keep in it, so that it stays regular.
REFACTOR, FLOOR = 40, 1e-4
#: The share of ``base`` that holds a loose part near where it is for a step.
HOLD = 1e-2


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
    element: np.ndarray                 # the element each is on (P,), and
    local: np.ndarray                   # that element's shape functions there (P, k)
    size: float = 1.0                   # of the elements, mm

    def __post_init__(self):
        self.B = sp.kron(self.N, sp.identity(3), format="csr")
        self.BT = self.B.T.tocsr()
        self.kt = np.where(self.mu > 0, STICK * self.kn, 0.0)

    def fresh(self) -> State:
        return State(np.zeros_like(self.normal), np.zeros_like(self.normal))

    def base(self) -> np.ndarray:
        """Springs (3 n,) that stand in for all the points, closed and
        sticking, lumped at the nodes."""
        k = self.normal ** 2 * self.kn[:, None] + (1 - self.normal ** 2) * self.kt[:, None]
        return np.abs(self.BT) @ (self.area[:, None] * k).ravel()

    def stuck(self, found: Found | None = None) -> np.ndarray:
        """The stiffness (P, 3, 3) of the points if all touch and stick, or of
        those that do in ``found``."""
        kn, kt = (self.kn, self.kt) if found is None else (
            self.kn * (found.gap <= 0), self.kt * ((found.gap <= 0) & ~found.slips))
        nn = self.normal[:, :, None] * self.normal[:, None, :]
        return kn[:, None, None] * nn + kt[:, None, None] * (np.eye(3) - nn)

    def symmetric(self, D: np.ndarray) -> np.ndarray:
        """``D`` without the friction that grows with the pressure, which has
        no potential: symmetric, and never negative."""
        n = self.normal
        nn = n[:, :, None] * n[:, None, :]
        return D - (np.eye(3) - nn) @ D @ nn

    def blocks(self, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``stiffness(D)`` as matrices (m, 3 k, 3 k) of the elements the points are on."""
        els, at = np.unique(self.element, return_inverse=True)
        k = self.local.shape[1]
        ke = np.zeros((len(els), k, 3, k, 3))
        use = np.flatnonzero(self.area * np.abs(D).max((1, 2)))
        for i in range(0, len(use), 20_000):
            u = use[i:i + 20_000]
            np.add.at(ke, at[u], np.einsum("pa,pb,pij,p->paibj", self.local[u], self.local[u], D[u], self.area[u],
                                           optimize=True))
        return els, ke.reshape(len(els), 3 * k, 3 * k)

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
        trial = self._trial(u, old)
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

    def slope_by_trial(self, u, old: State) -> np.ndarray:
        """The traction's derivative by what friction remembers, that is by
        its trial value ``old.traction + kt old.at`` along the surface, (P, 3, 3)."""
        _, _, found = self.law(u, old)
        trial = self._trial(u, old)
        size = np.maximum(np.linalg.norm(trial, axis=1), 1e-300)
        m = trial / size[:, None]
        ratio = np.where(found.slips, self.mu * found.pressure / size, 1.0) * (found.gap <= 0)
        n = self.normal
        J = np.eye(3) - n[:, :, None] * n[:, None, :] - found.slips[:, None, None] * m[:, :, None] * m[:, None, :]
        return ratio[:, None, None] * J

    def _trial(self, u, old: State):
        move = (self.B @ u).reshape(-1, 3) - old.at
        return old.traction - self.kt[:, None] * (move - self.normal * (self.normal * move).sum(1, keepdims=True))

    def state(self, u: np.ndarray, found: Found) -> State:
        return State(found.shear.copy(), (self.B @ u).reshape(-1, 3))


@dataclass
class Path:
    """One load case, from tightening to the load: all ``adjoint`` needs."""
    u: np.ndarray                       # under the load
    tight: np.ndarray | None            # tightened, before it; None without a preload
    old: State                          # what friction remembered at the load
    found: Found
    springs: np.ndarray                 # the springs' force on the part, (ndof,)


class ContactProblem:
    """``factor(k, extra)`` factors ``P = K + diag(k) + `` the element matrices
    ``extra`` and returns ``r -> P^-1 r`` on all unknowns, 0 at held ones; ``springs`` (ndof,) the real ones;
    ``nodes`` (n, 3) and the ``fixed`` DOFs, to tell when nothing holds the part."""

    def __init__(self, factor, points: Points, springs: np.ndarray, nodes: np.ndarray, fixed: np.ndarray,
                 base: np.ndarray | None = None):
        self.factor, self.points, self.springs = factor, points, springs
        self.slow = False
        x = (nodes - nodes.mean(0)) / np.ptp(nodes, axis=0).max()
        self.rigid = np.zeros((x.size, 6))                          # three slides and three turns
        for i in range(3):
            self.rigid[i::3, i] = 1.0
            self.rigid[:, 3 + i] = np.cross(np.eye(3)[i], x).ravel()
        self.fixed, self.size = fixed, float(np.ptp(nodes, axis=0).max())
        self.all = points.base()
        self.rebase(points.stuck() if base is None else base)

    def rebase(self, D: np.ndarray, floor: float = FLOOR) -> None:
        """Factor again with the points' stiffness ``D`` (P, 3, 3), and
        ``floor`` of what they have when all touch, so that it is regular."""
        self.base = (self.points.stiffness(D) + sp.diags(floor * self.all, format="csr")).tocsr()
        self._P = None                       # let the old factor go first
        self._P = self.factor(self.springs + floor * self.all, self.points.blocks(D))

    def run(self, F: np.ndarray, preload: np.ndarray | None = None, start: Path | None = None) -> Path:
        """The part under the loads ``F``.  With ``preload`` (ndof,), the
        force that the springs are tightened to first, with nothing else on
        the part.  ``start``: a solution close to this one, to begin from."""
        zero, tight = np.zeros(F.size), None
        old, u, held = self.points.fresh(), zero, zero
        if preload is not None and preload.any():
            u, found = self.newton(preload, zero, old, u if start is None else start.tight)
            old, held, tight = self.points.state(u, found), preload + self.springs * u, u
        u, found = self.newton(F + held, self.springs, old, u if start is None else start.u)
        return Path(u, tight, old, found, held - self.springs * u)

    def adjoint(self, path: Path, G: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """The adjoints (R, ndof) of the partials ``G`` (R, ndof) of R
        responses by the displacements under the load: of the loaded state,
        and of the tightened one, or None if there is none."""
        pts, n = self.points, self.points.normal
        lam = self._adjoints(pts.law(path.u, path.old)[1], self.springs, G)
        if path.tight is None:
            return lam, None
        # The tightened state enters by the springs' set and by friction's memory:
        # trial = shear(u0) + kt B u0 along the surface, where d shear = - (D0 - kn n n) B du0.
        _, D0, found = pts.law(path.tight, pts.fresh())
        nn = n[:, :, None] * n[:, None, :]
        T = -(D0 - (pts.kn * (found.gap <= 0))[:, None, None] * nn) + pts.kt[:, None, None] * (np.eye(3) - nn)
        J = pts.slope_by_trial(path.u, path.old) @ T
        G0 = np.stack([self.springs * l + pts.force(np.einsum("pji,pj->pi", J, (pts.B @ l).reshape(-1, 3)))
                       for l in lam])
        return lam, self._adjoints(D0, np.zeros(G.shape[1]), G0)

    def _adjoints(self, D, springs, G):
        if len(G) > 1:                       # a factor of its own pays
            self.rebase(self.points.symmetric(D))
        E = self.points.stiffness(D) + sp.diags(springs - self.springs, format="csr") - self.base
        return np.stack([self.step(E, g, np.zeros(g.size), transpose=True, tol=ADJOINT_TOL) for g in G])

    def by_area(self, path: Path, lam: np.ndarray, lam0: np.ndarray | None) -> np.ndarray:
        """dR/d(area) of each point, over the point's area as it is."""
        pts = self.points
        t = pts.law(path.u, path.old)[0]
        out = (t * (pts.B @ lam).reshape(-1, 3)).sum(1)
        if lam0 is not None:
            out += (pts.law(path.tight, pts.fresh())[0] * (pts.B @ lam0).reshape(-1, 3)).sum(1)
        return out

    def newton(self, F, springs, old: State, u):
        """Equilibrium of K u + springs u = F + contacts, from ``u``."""
        pts, before, idle, K_u = self.points, None, 0, None
        for it in range(1, MAX_NEWTON + 1):
            glued = pts.nearest(u) if it == 1 else False
            t, D, found = pts.law(u, old, glued)
            closed = np.stack([found.gap <= 0, found.slips])
            C = pts.stiffness(D)
            b = F + pts.force(t) + C @ u
            if self.slow:
                self.rebase(pts.symmetric(D))
            # On the way there every point may slide or let go at once.  A part
            # that nothing holds for a moment is held near where it is.
            hold = HOLD * self.all if self.loose(D, springs) else 0.0 * self.all
            idle += hold.any()
            if idle > 12:
                raise ModelError("nothing holds the part: its contacts let go or slide under the load, and no "
                                 "support stops it.  Contacts only push, and friction holds only what is pressed")
            new = self.step(C + sp.diags(springs + hold - self.springs, format="csr") - self.base, b + hold * u, u)
            K_new = b + hold * (u - new) - C @ new - springs * new        # K new, from the equation it solves
            if K_u is not None:
                new, K_new = self.shorten(u, K_u, new, K_new, F, springs, old)
            K_u = K_new
            size = np.abs(new).max()
            change = np.abs(new - u).max()
            u, last, before = new, before, closed
            if last is not None and np.array_equal(last, closed) and change <= SETTLED * size:
                found.iterations = it
                return u, pts.law(u, old)[2]
        if change <= 1e-4 * size:
            found.iterations = it
            return u, pts.law(u, old)[2]
        raise SolverError(f"the contacts did not settle in {MAX_NEWTON} steps (last change "
                          f"{change / size:.1%} of the displacement)")

    def shorten(self, u, K_u, new, K_new, F, springs, old):
        """The step from ``u`` to ``new``, or if that leaves far more out of
        balance than there was, as much of it as leaves the least.  When all
        points slide, a step can overshoot by the size of the part.  ``K_u``, ``K_new``: the part's forces at both."""
        weight = 1.0 / np.maximum(self.all, 1e-300) * (self.all > 0)

        def left(a):
            v = u + a * (new - u)
            r = K_u + a * (K_new - K_u) + springs * v - F - self.points.force(self.points.law(v, old)[0])
            return r @ (weight * r)
        now, best = left(0.0), (left(1.0), 1.0)
        a = 0.5
        while best[0] > 10.0 * now and a > 1e-3:
            best, a = min(best, (left(a), a)), 0.5 * a
        a = best[1]
        return u + a * (new - u), K_u + a * (K_new - K_u)

    def loose(self, D, springs) -> bool:
        """Whether some rigid motion meets no resistance from what holds the
        part now: the points' stiffness ``D``, ``springs``, fixed DOFs."""
        R = self.rigid
        D = self.points.symmetric(D)         # friction that grows with the pressure resists no motion of its own
        k = springs.copy()
        k[self.fixed] = max(k.max(), self.points.kn.max(initial=0.0), 1.0)
        at = (self.points.B @ R).reshape(-1, 3, 6)
        w = np.linalg.eigvalsh(np.einsum("pia,pij,pjb,p->ab", at, D, at, self.points.area, optimize=True)
                               + R.T @ (k[:, None] * R))
        return bool(w[0] <= 1e-9 * w[-1])

    def step(self, E, b, guess, transpose: bool = False, tol: float = STEP_TOL):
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
        x, its = gmres(lambda v: v + self._P(put(v))[S], y[S], guess[S], tol)
        self.slow = its > REFACTOR
        return y - self._P(put(x))


def gmres(A, b, x0, step_tol: float = STEP_TOL, most: int = 400) -> tuple[np.ndarray, int]:
    """GMRES (Saad & Schultz 1986) without restarts, since the vectors are
    short: the solution and the iterations it took."""
    r = b - A(x0)
    beta = np.linalg.norm(r)
    goal = max(TOL * np.linalg.norm(b), step_tol * beta)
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
