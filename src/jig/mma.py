"""Method of Moving Asymptotes (Svanberg, 1987; 2007 notes), for problems

    minimize    f0(x)
    subject to  fi(x) <= 0,      i = 1..m
                xmin <= x <= xmax

with many variables (n ~ 1e3-1e7) and few constraints (m ~ 1-10): the shape
of topology optimization.  Each outer iteration builds a separable convex
approximation from f and its gradient and solves it exactly with a
primal-dual interior-point method, so only one analysis is needed per step.

This is the standard formulation with the artificial variables
``a0 = 1, a = 0, c = 1000, d = 1``: with feasible problems y -> 0 and it
reduces to the original problem.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MMA:
    n: int
    m: int
    xmin: np.ndarray
    xmax: np.ndarray
    move: float = 0.2          # max change per step, as a fraction of xmax - xmin
    asyinit: float = 0.5
    asyincr: float = 1.2
    asydecr: float = 0.7
    albefa: float = 0.1
    raa0: float = 1e-5
    c: float = 1000.0
    d: float = 1.0
    _hist: list = field(default_factory=list, repr=False)
    low: np.ndarray | None = field(default=None, repr=False)
    upp: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        self.xmin = np.broadcast_to(np.asarray(self.xmin, float), (self.n,)).copy()
        self.xmax = np.broadcast_to(np.asarray(self.xmax, float), (self.n,)).copy()

    def reset(self):
        """Forget asymptote history (call after the problem changes, e.g. a
        projection-sharpness step)."""
        self._hist.clear()

    def step(self, x, f0, df0, f, df) -> np.ndarray:
        """One MMA update.  ``f`` (m,) constraint values, ``df`` (m, n)."""
        x = np.asarray(x, float)
        df0 = np.asarray(df0, float)
        f = np.atleast_1d(np.asarray(f, float))
        df = np.atleast_2d(np.asarray(df, float))
        span = self.xmax - self.xmin

        # Asymptotes: widen while the iterates move steadily, tighten when they oscillate.
        if len(self._hist) < 2:
            self.low = x - self.asyinit * span
            self.upp = x + self.asyinit * span
        else:
            x1, x2 = self._hist[-1], self._hist[-2]
            sgn = (x - x1) * (x1 - x2)
            fac = np.ones(self.n)
            fac[sgn > 0] = self.asyincr
            fac[sgn < 0] = self.asydecr
            self.low = np.clip(x - fac * (x1 - self.low), x - 10 * span, x - 0.01 * span)
            self.upp = np.clip(x + fac * (self.upp - x1), x + 0.01 * span, x + 10 * span)
        self._hist.append(x.copy())
        if len(self._hist) > 2:
            self._hist.pop(0)
        low, upp = self.low, self.upp

        alfa = np.maximum.reduce([low + self.albefa * (x - low), x - self.move * span, self.xmin])
        beta = np.minimum.reduce([upp - self.albefa * (upp - x), x + self.move * span, self.xmax])

        # Convex separable approximation coefficients.
        ux1, xl1 = upp - x, x - low
        ux2, xl2 = ux1 * ux1, xl1 * xl1
        reg = self.raa0 / np.maximum(span, 1e-5)
        p0, q0 = np.maximum(df0, 0), np.maximum(-df0, 0)
        pq0 = 0.001 * (p0 + q0) + reg
        p0, q0 = (p0 + pq0) * ux2, (q0 + pq0) * xl2
        P, Q = np.maximum(df, 0), np.maximum(-df, 0)
        PQ = 0.001 * (P + Q) + reg
        P, Q = (P + PQ) * ux2, (Q + PQ) * xl2
        b = P @ (1 / ux1) + Q @ (1 / xl1) - f

        return _subsolve(self.m, self.n, low, upp, alfa, beta, p0, q0, P, Q,
                         1.0, np.zeros(self.m), b, np.full(self.m, self.c), np.full(self.m, self.d))


def _subsolve(m, n, low, upp, alfa, beta, p0, q0, P, Q, a0, a, b, c, d, epsimin=1e-9):
    """Primal-dual Newton solve of the MMA subproblem; returns x."""
    een, eem = np.ones(n), np.ones(m)
    x = 0.5 * (alfa + beta)
    y, z, lam = eem.copy(), 1.0, eem.copy()
    xsi = np.maximum(1 / (x - alfa), een)
    eta = np.maximum(1 / (beta - x), een)
    mu = np.maximum(eem, 0.5 * c)
    zet, s = 1.0, eem.copy()

    def residual(x, y, z, lam, xsi, eta, mu, zet, s, epsi):
        ux1, xl1 = upp - x, x - low
        plam, qlam = p0 + P.T @ lam, q0 + Q.T @ lam
        gvec = P @ (1 / ux1) + Q @ (1 / xl1)
        dpsidx = plam / ux1 ** 2 - qlam / xl1 ** 2
        return np.concatenate([
            dpsidx - xsi + eta, c + d * y - mu - lam, [a0 - zet - a @ lam],
            gvec - a * z - y + s - b, xsi * (x - alfa) - epsi, eta * (beta - x) - epsi,
            mu * y - epsi, [zet * z - epsi], lam * s - epsi])

    epsi = 1.0
    while epsi > epsimin:
        r = residual(x, y, z, lam, xsi, eta, mu, zet, s, epsi)
        rnorm, rmax = np.linalg.norm(r), np.abs(r).max()
        it = 0
        while rmax > 0.9 * epsi and it < 200:
            it += 1
            ux1, xl1 = upp - x, x - low
            ux2, xl2 = ux1 * ux1, xl1 * xl1
            plam, qlam = p0 + P.T @ lam, q0 + Q.T @ lam
            gvec = P @ (1 / ux1) + Q @ (1 / xl1)
            GG = P / ux2[None, :] - Q / xl2[None, :]
            dpsidx = plam / ux2 - qlam / xl2
            delx = dpsidx - epsi / (x - alfa) + epsi / (beta - x)
            dely = c + d * y - lam - epsi / y
            delz = a0 - a @ lam - epsi / z
            dellam = gvec - a * z - y - b + epsi / lam
            diagx = 2 * (plam / (ux2 * ux1) + qlam / (xl2 * xl1)) + xsi / (x - alfa) + eta / (beta - x)
            diagy = d + mu / y
            diaglamyi = s / lam + 1 / diagy
            # m < n: eliminate x, solve the (m+1) system in (lam, z).
            blam = dellam + dely / diagy - GG @ (delx / diagx)
            Alam = np.diag(diaglamyi) + (GG / diagx[None, :]) @ GG.T
            AA = np.block([[Alam, a[:, None]], [a[None, :], np.array([[-zet / z]])]])
            sol = np.linalg.solve(AA, np.concatenate([blam, [delz]]))
            dlam, dz = sol[:m], sol[m]
            dx = -delx / diagx - (GG.T @ dlam) / diagx
            dy = -dely / diagy + dlam / diagy
            dxsi = -xsi + epsi / (x - alfa) - xsi * dx / (x - alfa)
            deta = -eta + epsi / (beta - x) + eta * dx / (beta - x)
            dmu = -mu + epsi / y - mu * dy / y
            dzet = -zet + epsi / z - zet * dz / z
            ds = -s + epsi / lam - s * dlam / lam

            # Largest step that keeps everything strictly feasible.
            xx = np.concatenate([y, [z], lam, xsi, eta, mu, [zet], s])
            dxx = np.concatenate([dy, [dz], dlam, dxsi, deta, dmu, [dzet], ds])
            stm = max(np.max(-1.01 * dxx / xx), np.max(-1.01 * dx / (x - alfa)),
                      np.max(1.01 * dx / (beta - x)), 1.0)
            steg = 1.0 / stm
            old = (x, y, z, lam, xsi, eta, mu, zet, s)
            for _ in range(50):  # backtrack until the residual decreases
                x, y, z, lam, xsi, eta, mu, zet, s = (
                    o + steg * dv for o, dv in zip(old, (dx, dy, dz, dlam, dxsi, deta, dmu, dzet, ds)))
                r = residual(x, y, z, lam, xsi, eta, mu, zet, s, epsi)
                if np.linalg.norm(r) <= rnorm:
                    break
                steg /= 2
            rnorm, rmax = np.linalg.norm(r), np.abs(r).max()
        epsi *= 0.1
    return x
