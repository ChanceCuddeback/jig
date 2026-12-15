"""Compiled inner loops (Numba), for what NumPy does in many passes over
memory or with large temporaries.

Each function is plain numerics on arrays; the modules that call them hold
the physics and the theory references.  They run on one thread, so their
results do not depend on the machine's load, and floating-point sums may be
reordered only by the compiler (``_FAST``): the same on every run of one
machine, as with a BLAS.  Numba compiles a function the first time it is
called (some seconds in all) and keeps it on disk for later processes.
"""

from __future__ import annotations

import numpy as np
from numba import njit

# Let sums be vectorized; infinities and NaNs keep their meaning.
_FAST = {"reassoc", "contract", "nsz"}


# -- stiffness matrices ----------------------------------------------------------

@njit(cache=True, nogil=True)
def csr_pattern(ed, n, upper):
    """The sparsity pattern of element matrices on ``ed`` (Ne, k), each
    element's unknowns in the solver's numbering (-1: not solved for).

    Returns ``(indptr, indices, dest, diag)``: the CSR pattern of the n x n
    matrix with sorted columns (its upper triangle with ``upper``); the slot
    of each element entry (Ne, k, k), and of each unknown's diagonal entry
    (n,).  An entry that is not stored gets the slot past the last one."""
    Ne, k = ed.shape
    # Each unknown's elements: entry e * k + I of ed.
    start = np.zeros(n + 1, np.int64)
    for e in range(Ne):
        for I in range(k):
            if ed[e, I] >= 0:
                start[ed[e, I] + 1] += 1
    for r in range(n):
        start[r + 1] += start[r]
    at, fill = np.empty(start[n], np.int64), start[:-1].copy()
    for e in range(Ne):
        for I in range(k):
            r = ed[e, I]
            if r >= 0:
                at[fill[r]] = e * k + I
                fill[r] += 1

    seen = np.full(n, -1, np.int64)             # the last row that had this column
    indptr = np.zeros(n + 1, np.int64)
    for r in range(n):
        found = 0
        for t in range(start[r], start[r + 1]):
            e = at[t] // k
            for J in range(k):
                c = ed[e, J]
                if c >= (r if upper else 0) and seen[c] != r:
                    seen[c] = r
                    found += 1
        indptr[r + 1] = indptr[r] + found
    nnz = indptr[n]

    indices = np.empty(nnz, np.int32)
    dest = np.full((Ne, k, k), nnz, np.int32)
    diag = np.full(n, nnz, np.int32)
    slot = np.empty(n, np.int64)
    seen[:] = -1
    for r in range(n):
        lo = end = indptr[r]
        for t in range(start[r], start[r + 1]):
            e = at[t] // k
            for J in range(k):
                c = ed[e, J]
                if c >= (r if upper else 0) and seen[c] != r:
                    seen[c] = r
                    indices[end] = c
                    end += 1
        indices[lo:end].sort()
        for s in range(lo, end):
            slot[indices[s]] = s
            if indices[s] == r:
                diag[r] = s
        for t in range(start[r], start[r + 1]):
            e, I = at[t] // k, at[t] % k
            for J in range(k):
                c = ed[e, J]
                if c >= (r if upper else 0):
                    dest[e, I, J] = slot[c]
    return indptr, indices, dest, diag


@njit(cache=True, nogil=True)
def assemble(dest, entries, nnz):
    """The matrix's values from the element matrices' ``entries``, flattened."""
    data, d = np.zeros(nnz + 1), dest.reshape(-1)
    for i in range(d.size):
        data[d[i]] += entries[i]
    return data


@njit(cache=True, nogil=True, fastmath=_FAST)
def assemble_weighted(dest, weights, basis, nnz):
    """The same for element matrices ``sum_q weights[e, q] basis[q]``,
    (Ne, Q) and (Q, k, k), without forming them all."""
    Ne, Q = weights.shape
    data = np.zeros(nnz + 1)
    flat, ke = basis.reshape(Q, -1), np.empty(basis[0].size)
    for e in range(Ne):
        ke[:] = 0.0
        for q in range(Q):
            w = weights[e, q]
            for i in range(ke.size):
                ke[i] += w * flat[q, i]
        d = dest[e].reshape(-1)
        for i in range(ke.size):
            data[d[i]] += ke[i]
    return data


@njit(cache=True, nogil=True, fastmath=_FAST)
def contract(a, b, edof, basis):
    """``sum_c a_c[edof]^T basis[q] b_c[edof]`` per element and basis matrix,
    (Ne, Q), for ``a`` and ``b`` (C, ndof)."""
    Ne, k = edof.shape
    Q = basis.shape[0]
    out = np.zeros((Ne, Q))
    ae, be = np.empty(k), np.empty(k)
    for c in range(a.shape[0]):
        for e in range(Ne):
            for i in range(k):
                ae[i], be[i] = a[c, edof[e, i]], b[c, edof[e, i]]
            for q in range(Q):
                total = 0.0
                for i in range(k):
                    row = 0.0
                    for j in range(k):
                        row += basis[q, i, j] * be[j]
                    total += ae[i] * row
                out[e, q] += total
    return out


@njit(cache=True, nogil=True, fastmath=_FAST)
def stress_to_nodes(coef, dvm, DB, edof, ndof):
    """``sum_s coef[e, s] dvm[e, s] . DB[s]`` gathered over the elements,
    (ndof,): ``coef`` (Ne, S), ``dvm`` (Ne, S, 6), ``DB`` (S, 6, k).  Samples
    with no weight, such as those outside a response's region, cost nothing."""
    Ne, S = coef.shape
    out, fe = np.zeros(ndof), np.empty(edof.shape[1])
    for e in range(Ne):
        fe[:] = 0.0
        hit = False
        for s in range(S):
            if coef[e, s] == 0.0:
                continue
            hit = True
            for a in range(6):
                w = coef[e, s] * dvm[e, s, a]
                for i in range(fe.size):
                    fe[i] += w * DB[s, a, i]
        if hit:
            for i in range(fe.size):
                out[edof[e, i]] += fe[i]
    return out


# -- the MMA subproblem --------------------------------------------------------------

@njit(cache=True, nogil=True, fastmath=_FAST)
def _mma_residual(low, upp, alfa, beta, p0, q0, P, Q, b, c, d, x, y, z, lam, xsi, eta, mu, zet, s, epsi):
    """Sum of squares and largest entry of the optimality conditions' residual."""
    n, m = P.shape
    total, worst = 0.0, 0.0
    gvec = np.zeros(m)
    for j in range(n):
        u, l = 1.0 / (upp[j] - x[j]), 1.0 / (x[j] - low[j])
        plam, qlam = p0[j], q0[j]
        for i in range(m):
            plam += P[j, i] * lam[i]
            qlam += Q[j, i] * lam[i]
            gvec[i] += P[j, i] * u + Q[j, i] * l
        r1 = plam * u * u - qlam * l * l - xsi[j] + eta[j]
        r2 = xsi[j] * (x[j] - alfa[j]) - epsi
        r3 = eta[j] * (beta[j] - x[j]) - epsi
        total += r1 * r1 + r2 * r2 + r3 * r3
        worst = max(worst, abs(r1), abs(r2), abs(r3))
    for r in (1.0 - zet, zet * z - epsi):
        total += r * r
        worst = max(worst, abs(r))
    for i in range(m):
        for r in (c[i] + d[i] * y[i] - mu[i] - lam[i], gvec[i] - y[i] + s[i] - b[i],
                  mu[i] * y[i] - epsi, lam[i] * s[i] - epsi):
            total += r * r
            worst = max(worst, abs(r))
    return total, worst


@njit(cache=True, nogil=True, fastmath=_FAST)
def mma_subsolve(low, upp, alfa, beta, p0, q0, P, Q, b, c, d, epsimin):
    """Primal-dual Newton solve of MMA's subproblem (``mma.py``) with
    Svanberg's a0 = 1 and a = 0; returns x.  ``P`` and ``Q`` are (n, m): one
    variable's coefficients lie together, and each pass over the variables
    does all that the step needs of them."""
    n, m = P.shape
    x = 0.5 * (alfa + beta)
    y, z, lam = np.ones(m), 1.0, np.ones(m)
    xsi = np.maximum(1.0 / (x - alfa), 1.0)
    eta = np.maximum(1.0 / (beta - x), 1.0)
    mu, zet, s = np.maximum(1.0, 0.5 * c), 1.0, np.ones(m)
    GG, delx, diagx = np.empty((n, m)), np.empty(n), np.empty(n)
    dx, dxsi, deta = np.empty(n), np.empty(n), np.empty(n)
    x1, xsi1, eta1 = np.empty(n), np.empty(n), np.empty(n)

    epsi = 1.0
    while epsi > epsimin:
        norm2, worst = _mma_residual(low, upp, alfa, beta, p0, q0, P, Q, b, c, d,
                                     x, y, z, lam, xsi, eta, mu, zet, s, epsi)
        it = 0
        while worst > 0.9 * epsi and it < 200:
            it += 1
            # Eliminate x: what is left is m x m, in lam.
            gvec, rhs, A = np.zeros(m), np.zeros(m), np.zeros((m, m))
            for j in range(n):
                u, l = 1.0 / (upp[j] - x[j]), 1.0 / (x[j] - low[j])
                u2, l2 = u * u, l * l
                plam, qlam = p0[j], q0[j]
                for i in range(m):
                    plam += P[j, i] * lam[i]
                    qlam += Q[j, i] * lam[i]
                    gvec[i] += P[j, i] * u + Q[j, i] * l
                    GG[j, i] = P[j, i] * u2 - Q[j, i] * l2
                xa, bx = x[j] - alfa[j], beta[j] - x[j]
                delx[j] = plam * u2 - qlam * l2 - epsi / xa + epsi / bx
                diagx[j] = 2.0 * (plam * u2 * u + qlam * l2 * l) + xsi[j] / xa + eta[j] / bx
                v = 1.0 / diagx[j]
                for i in range(m):
                    g = GG[j, i] * v
                    rhs[i] -= g * delx[j]
                    for k in range(i + 1):
                        A[i, k] += g * GG[j, k]
            for i in range(m):
                for k in range(i):
                    A[k, i] = A[i, k]
            diagy = d + mu / y
            dely = c + d * y - lam - epsi / y
            for i in range(m):
                A[i, i] += s[i] / lam[i] + 1.0 / diagy[i]
                rhs[i] += gvec[i] - y[i] - b[i] + epsi / lam[i] + dely[i] / diagy[i]
            dlam = np.linalg.solve(A, rhs)
            dz = -(1.0 - epsi / z) * z / zet
            dy = (dlam - dely) / diagy
            dmu = -mu + epsi / y - mu * dy / y
            dzet = -zet + epsi / z - zet * dz / z
            ds = -s + epsi / lam - s * dlam / lam

            # Largest step that keeps everything strictly feasible.
            most = max(1.0, -1.01 * dz / z, -1.01 * dzet / zet)
            for i in range(m):
                most = max(most, -1.01 * dy[i] / y[i], -1.01 * dlam[i] / lam[i],
                           -1.01 * dmu[i] / mu[i], -1.01 * ds[i] / s[i])
            for j in range(n):
                t = delx[j]
                for i in range(m):
                    t += GG[j, i] * dlam[i]
                dx[j] = -t / diagx[j]
                xa, bx = x[j] - alfa[j], beta[j] - x[j]
                dxsi[j] = -xsi[j] + (epsi - xsi[j] * dx[j]) / xa
                deta[j] = -eta[j] + (epsi + eta[j] * dx[j]) / bx
                most = max(most, -1.01 * dxsi[j] / xsi[j], -1.01 * deta[j] / eta[j],
                           -1.01 * dx[j] / xa, 1.01 * dx[j] / bx)

            step, before = 1.0 / most, norm2
            for _ in range(50):                     # backtrack until the residual decreases
                for j in range(n):
                    x1[j] = x[j] + step * dx[j]
                    xsi1[j] = xsi[j] + step * dxsi[j]
                    eta1[j] = eta[j] + step * deta[j]
                y1, z1, lam1 = y + step * dy, z + step * dz, lam + step * dlam
                mu1, zet1, s1 = mu + step * dmu, zet + step * dzet, s + step * ds
                norm2, worst = _mma_residual(low, upp, alfa, beta, p0, q0, P, Q, b, c, d,
                                             x1, y1, z1, lam1, xsi1, eta1, mu1, zet1, s1, epsi)
                if norm2 <= before:
                    break
                step /= 2
            x, x1 = x1, x
            xsi, xsi1 = xsi1, xsi
            eta, eta1 = eta1, eta
            y, z, lam, mu, zet, s = y1, z1, lam1, mu1, zet1, s1
        epsi *= 0.1
    return x
