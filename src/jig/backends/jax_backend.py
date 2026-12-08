"""JAX analysis backend: the whole chain is one differentiable JAX function.

    params -> SDF at sub-cell points (same geometry graph, via JaxOps)
           -> finite-cell stiffness -> FEM -> responses

``jax.jacrev`` differentiates it end to end, so a new response or geometry
node needs only a forward implementation: no hand-written adjoints.

The linear solve is the one piece JAX cannot differentiate efficiently on its
own.  It is wrapped in ``jax.custom_vjp`` using the self-adjoint rule
``d(u)/d(s_e) = -K^-1 (dK/ds_e) u``, and two solvers are offered:

``solver="direct"`` (default)
    SciPy SuperLU on the host through ``jax.pure_callback``.  Exact, the same
    numbers as the numpy backend, CPU only.  The LU factors are cached so the
    adjoint solves reuse the forward factorization, and ``jacrev``'s adjoints
    of every response reach the host in one batched call.
``solver="cg"``
    Matrix-free Jacobi-preconditioned conjugate gradients written in JAX.  No
    host round trip, so it can run on GPU, but it is iterative: check
    ``tol`` against the direct solver for your problem.

The backend enables 64-bit floats in JAX (``jax_enable_x64``): the void
stiffness ratio of 1e-6 makes float32 solves unreliable.
"""

from __future__ import annotations

import functools
import hashlib
import threading
from typing import Callable

import numpy as np

from ..errors import ModelError
from ..expr import EvalContext
from ..ops import Ops
from ..physics.discretize import Discretization
from ..physics.fem import VON_MISES, LinearElastic
from ..responses import (Compliance, Displacement, Mass, MaxFailureIndex, MaxVonMises, Reaction,
                         ReactionForce, ReactionMoment, Volume)
from .base import Analysis, AnalysisBackend, Evaluation, register_analysis

try:  # optional dependency
    import jax
    import jax.numpy as jnp
    import jax.scipy.ndimage  # noqa: F401
    from jax.scipy.sparse.linalg import cg as _jax_cg
except ImportError:  # pragma: no cover - depends on environment
    jax = jnp = None


class JaxOps(Ops):
    """Geometry operations on JAX arrays.  Gradients come from tracing."""

    name = "jax"

    def const(self, x):
        return jnp.asarray(x, dtype=jnp.float64)

    def param(self, value, slot, n_slots):
        return jnp.asarray(value, dtype=jnp.float64)

    def sqrt(self, x): return jnp.sqrt(jnp.maximum(x, 0.0))
    # x * sign(x) rather than jnp.abs: JAX differentiates abs to 1 at x == 0,
    # the numpy backend (and a central difference) to 0.  Element centres
    # often sit exactly on a symmetry plane of a primitive, so this matters.
    def abs_(self, x): return x * jnp.sign(x)
    def tanh(self, x): return jnp.tanh(x)
    # where() rather than jnp.maximum: matches the numpy backend's
    # subgradient choice at ties (gradient goes to the first argument).
    def maximum(self, a, b): return jnp.where(a >= b, a, b)
    def minimum(self, a, b): return jnp.where(a <= b, a, b)
    def clip(self, x, lo, hi):
        # Zero gradient on the bounds themselves, as in ad.clip (jnp.clip
        # splits it at ties).
        inside = (x > lo) & (x < hi)
        return jnp.where(inside, x, jax.lax.stop_gradient(jnp.clip(x, lo, hi)))

    def interp_grid(self, values, origin, h, p):
        coords = [(p[i] - origin[i]) / h for i in range(3)]
        return jax.scipy.ndimage.map_coordinates(jnp.asarray(values), coords, order=1, mode="nearest")

    def interp_bspline(self, coefficients, origin, h, p):
        # jax.scipy's map_coordinates stops at order 1: the shared gather.
        from ..spline import evaluate
        return evaluate(jnp.asarray(coefficients), origin, h, p, xp=jnp)

    def smin(self, a, b, k):
        k = jnp.asarray(k)
        ks = jnp.where(k > 0, k, 1.0)  # safe denominator for the sharp branch
        h = jnp.clip(0.5 + 0.5 * (b - a) / ks, 0.0, 1.0)
        smooth = b * (1.0 - h) + a * h - ks * h * (1.0 - h)
        return jnp.where(k > 0, smooth, self.minimum(a, b))


# fn(state, response, scale) -> (value, peak or None); state is a dict of JAX
# arrays: vol (Ne,) volume fraction (also as "rho"), u (C, ndof) one row per
# load case, ws (Ne, S) inside-ness of each stress sample point, vm (C, Ne, S)
# von Mises stress and, under "measures", each stress response's measure
# (C, Ne, S) keyed by its label.
ResponseImpl = Callable[[dict, object, object], tuple]


@register_analysis
class JaxBackend(AnalysisBackend):
    """End-to-end JAX differentiation with a custom-VJP linear solve."""

    name = "jax"
    _impls: dict[type, ResponseImpl] = {}

    def __init__(self, solver: str = "direct", tol: float = 1e-10, maxiter: int = 20_000,
                 jit: bool = True):
        if solver not in ("direct", "cg"):
            raise ModelError("solver must be 'direct' or 'cg'")
        self.solver, self.tol, self.maxiter, self.jit = solver, tol, maxiter, jit

    @classmethod
    def is_available(cls):
        return jax is not None

    @classmethod
    def implements(cls, response_type: type):
        def deco(fn):
            cls._impls[response_type] = fn
            return fn
        return deco

    def supports(self, response_type):
        return response_type in self._impls

    def prepare(self, study):
        if jax is None:
            raise ImportError("the jax backend needs JAX: uv sync --extra jax")
        jax.config.update("jax_enable_x64", True)
        return JaxAnalysis(self, study)

    def __repr__(self):
        return f"JaxBackend(solver={self.solver!r})"


class JaxAnalysis(Analysis):
    def __init__(self, backend: JaxBackend, study, discretization: Discretization | None = None):
        self.backend, self.study = backend, study
        self.discretization = d = discretization or Discretization(study)
        self.responses = study.responses()
        for r in self.responses:
            if not backend.supports(type(r)):
                raise NotImplementedError(f"jax backend has no implementation of {r.kind}")
        self._init_stress_scales()
        self.param_names = [p.name for p in study.geometry.params()]
        self.ops = JaxOps()

        # Constant arrays, transferred once.
        self.sub_points = jnp.asarray(d.sub_points)
        self.edof = jnp.asarray(d.edof)
        self.F = jnp.asarray(d.F)
        free = np.zeros(d.ndof)
        free[d.free] = 1.0
        self.free_mask = jnp.asarray(free)
        self.disp_vectors = {r.label: jnp.asarray(d.mean_displacement_vector(r.region, r.direction, r.point))
                             for r in self.responses if isinstance(r, Displacement)}
        self.reaction_vectors = {r.label: jnp.asarray(d.reaction_vector(r.region, r.direction,
                                                                        getattr(r, "about", None)))
                                 for r in self.responses if isinstance(r, Reaction)}
        # Load cases each response reads (indices into the rows of F and u).
        self.case_idx = {r.label: d.response_cases(r) for r in self.responses if hasattr(r, "case")}
        # The two material models: stiffness basis and stress sample matrices.
        self.models = {"shape": (d.K_sub, jnp.asarray(d.DB_sub)),
                       "density": (d.K_el, jnp.asarray(d.DB_el))}
        self._solves = {k: self._make_solve(basis) for k, (basis, _) in self.models.items()}
        self.bases = {k: jnp.asarray(basis) for k, (basis, _) in self.models.items()}

        wrap = jax.jit if backend.jit else (lambda f: f)
        self._fwd = wrap(self._forward)
        self._jac = wrap(jax.jacrev(self._forward, has_aux=True))
        self._phys = wrap(self._physics)
        self._phys_jac = wrap(jax.jacrev(self._physics, has_aux=True))
        self._sdf = wrap(self._from_sdf)
        self._sdf_jac = {hold: wrap(jax.jacrev(functools.partial(self._from_sdf, hold_weights=hold),
                                               has_aux=True)) for hold in (False, True)}

    # -- linear solve with a custom VJP ------------------------------------------
    def _make_solve(self, basis_np: np.ndarray) -> Callable:
        """``solve(scale)`` for weights (Ne, Q) on the unit-modulus stiffness
        basis (Q, 24, 24): K_e = E * sum_q scale[e, q] * basis[q].  Returns
        one displacement per load case, (C, ndof)."""
        d, be = self.discretization, self.backend
        E = d.E0
        basis = jnp.asarray(basis_np)
        Q = basis_np.shape[0]
        edof, F, mask = self.edof, self.F, self.free_mask
        ndof = d.ndof
        springs = jnp.zeros(ndof) if d.springs is None else jnp.asarray(d.springs)

        if be.solver == "direct":
            fem = LinearElastic(d.grid, E, d.D_hat, d.penal, d.emin, basis=basis_np)
            fem.set_bcs(d.fixed, d.F, d.springs)
            cache = {"key": None}
            # XLA may run the forward and the adjoint callbacks at once when
            # the adjoint's right-hand side does not wait on u (a reaction's,
            # -K l, does not).  They share one factorization, and PARDISO
            # corrupts memory when called on it from two threads: one at a time.
            lock = threading.RLock()

            def host_solve(scale, rhs):
                with lock:
                    return _host_solve(scale, rhs)

            def _host_solve(scale, rhs):
                # Under jacrev the backward pass is vmapped over the responses:
                # rhs arrives as (R, C, ndof) with scale (1, Ne, Q), and every
                # response's adjoints go to the solver in one call.
                scale, rhs = np.asarray(scale), np.asarray(rhs)
                if scale.ndim == 3 and scale.shape[0] > 1:   # vmapped over the model too
                    return np.stack([host_solve(s[None], r) for s, r in
                                     zip(scale, np.broadcast_to(rhs, (len(scale),) + rhs.shape[1:]))])
                scale = scale.reshape(scale.shape[-2:])
                key = hashlib.sha1(scale.tobytes()).digest()
                if cache["key"] != key:
                    fem.factorize(scale)
                    cache["key"] = key
                return fem.solve_rhs(rhs.reshape(-1, ndof)).reshape(rhs.shape)

            out = jax.ShapeDtypeStruct(F.shape, jnp.float64)

            def linsolve(scale, rhs):
                return jax.pure_callback(host_solve, out, scale, rhs, vmap_method="expand_dims")
        else:
            flat = basis.reshape(Q, -1)
            diag_basis = jnp.stack([jnp.diag(b) for b in basis])        # (Q, 24)

            def linsolve(scale, rhs):
                Ke = (E * (scale @ flat)).reshape(-1, 24, 24)            # (Ne, 24, 24)

                def K(x):
                    fe = jnp.einsum("ei,eij->ej", (x * mask)[edof], Ke)
                    return mask * (jnp.zeros(ndof).at[edof].add(fe) + springs * x) + (1.0 - mask) * x
                diag = jnp.zeros(ndof).at[edof].add(E * (scale @ diag_basis)) + springs
                inv = jnp.where(mask > 0, 1.0 / jnp.where(diag > 0, diag, 1.0), 1.0)

                def one(b):
                    x, _ = _jax_cg(K, b * mask, M=lambda r: inv * r, tol=be.tol, maxiter=be.maxiter)
                    return x * mask
                return jnp.stack([one(b) for b in rhs])                  # one CG per case

        @jax.custom_vjp
        def solve(scale):
            return linsolve(scale, F)

        def solve_fwd(scale):
            u = linsolve(scale, F)
            return u, (scale, u)

        def solve_bwd(res, ubar):
            scale, u = res
            lam = linsolve(scale, ubar)                                  # K symmetric
            dscale = -E * jnp.einsum("cei,qij,cej->eq", lam[:, edof], basis, u[:, edof])
            return (dscale,)

        solve.defvjp(solve_fwd, solve_bwd)
        return solve

    # -- the differentiable model -------------------------------------------------
    def _forward(self, x, scales):
        """Finite-cell model of the geometry.  x: all parameter values
        (ordered like ``param_names``); scales: one stress-aggregate scale per
        response.  Returns (responses, aux)."""
        values = {n: x[i] for i, n in enumerate(self.param_names)}
        ctx = EvalContext(values, [], self.ops)
        p = self.sub_points
        return self._from_sdf(self.study.geometry.sdf(ctx, (p[:, 0], p[:, 1], p[:, 2])), scales)

    def _from_sdf(self, phi, scales, hold_weights=False):
        """Finite-cell model of SDF values at the sub-cell samples (Ne*Q,).
        ``hold_weights``: the stress samples' weights carry no gradient
        (``Analysis.run_sdf``)."""
        d = self.discretization
        Ne, Q = d.grid.n_elements, d.xi_sub.shape[0]

        def fill(u):  # Discretization.inside: integrated hat, C1
            u = jnp.clip(u, -1.0, 1.0)
            return jnp.where(u < 0, 0.5 * (1 + u) ** 2, 1 - 0.5 * (1 - u) ** 2)
        r = phi / d.projection_width
        a = fill(-r).reshape(Ne, Q)
        ws = fill(1.0 - r).reshape(Ne, Q)
        if hold_weights:
            ws = jax.lax.stop_gradient(ws)
        scale = d.emin + (1.0 - d.emin) * a
        if d.incl_fill is not None:          # theory (5.6), as NumpyAnalysis.shape_model
            room = 1.0 - d.incl_fill
            a, ws = jnp.minimum(a, room), jnp.minimum(ws, room)
            scale = d.emin + (1.0 - d.emin) * a + d.incl_fill * d.incl_scale
        return self._respond("shape", a.mean(1), scale, jnp.maximum(ws, 1e-9), scales)

    def _physics(self, rho, scales):
        """Density model: element densities -> (responses, aux)."""
        d = self.discretization
        scale = d.emin + (1.0 - d.emin) * rho ** d.penal
        if d.incl_fill_el is None:
            return self._respond("density", rho, scale[:, None], rho[:, None], scales)
        keep = 1.0 - d.incl_fill_el
        scale = keep * scale + d.incl_fill_el * d.incl_scale_el
        vol = rho * keep
        return self._respond("density", vol, scale[:, None], jnp.maximum(vol, 1e-9)[:, None], scales)

    def _respond(self, kind, vol, scale, ws, scales):
        u = self._solves[kind](scale)                                    # (C, ndof)
        DB = self.models[kind][1]
        sig = jnp.einsum("cei,sai->cesa", u[:, self.edof], DB)          # (C, Ne, S, 6)
        vm = VON_MISES.value(sig, xp=jnp)                                # (C, Ne, S)
        measures = {label: vm if m is VON_MISES else m.value(sig, xp=jnp)
                    for label, m in self.stress_measures.items()}
        state = {"rho": vol, "vol": vol, "ws": ws, "u": u, "vm": vm, "measures": measures,
                 "scale": scale, "kind": kind, "analysis": self}
        vals, peaks = [], []
        for i, r in enumerate(self.responses):
            v, peak = self.backend._impls[type(r)](state, r, scales[i])
            vals.append(v)
            peaks.append(jnp.nan if peak is None else peak)
        out = jnp.stack(vals)
        return out, (out, jnp.stack(peaks), vol, vm[:, :, 0].max(axis=0), u)

    # -- Analysis interface ----------------------------------------------------------
    def _scales(self):
        return jnp.asarray([self.stress_scales.get(r.label, 1.0) for r in self.responses],
                           dtype=jnp.float64)

    def _evaluation(self, vals, design, out, peaks, rho, vm, J, wrt):
        out, peaks = np.asarray(out), np.asarray(peaks)
        res, grads, pk = {}, {}, {}
        for i, r in enumerate(self.responses):
            res[r.label] = float(out[i])
            grads[r.label] = np.asarray(J[i]) if J is not None else np.zeros(0)
            if not np.isnan(peaks[i]):
                pk[r.label] = float(peaks[i])
        fields = {"rho": np.asarray(rho), "von_mises": np.asarray(vm)}
        return Evaluation(vals, design, res, grads, pk, fields, self.discretization, "jax", wrt)

    def run(self, values=None, gradients=True) -> Evaluation:
        vals = self._values(values)
        x = jnp.asarray([float(vals[n]) for n in self.param_names])
        design = [p.name for p in self.study.design_params()] if gradients else []
        J = None
        if gradients:
            J, (out, peaks, rho, _, u) = self._jac(x, self._scales())
            J = np.asarray(J)[:, [self.param_names.index(n) for n in design]]
        else:
            out, (_, peaks, rho, _, u) = self._fwd(x, self._scales())
        peaks, vm = self._recover_peaks(self.study.geometry, vals, u, rho, peaks)
        return self._evaluation(vals, design, out, peaks, rho, vm.max(axis=0), J, "params")

    def _recover_peaks(self, geometry, vals, u, rho, peaks):
        """Explicit shape: the reported peaks are recovered on the surface
        (host side).  Returns them and the surface von Mises stress (C, Ne)."""
        u, rho_np = np.asarray(u), np.asarray(rho)
        vm = self.discretization.surface_von_mises(geometry, vals, u, rho_np)    # (C, Ne)
        found = self._surface_peaks(geometry, vals, u, rho_np, vm)
        peaks = np.asarray(peaks).copy()
        for i, r in enumerate(self.responses):
            if r.label in found:
                peaks[i] = found[r.label]
        return peaks, vm

    def run_sdf(self, phi, geometry, gradients=True, hold_weights=False) -> Evaluation:
        phi = jnp.asarray(np.asarray(phi, float))
        J = None
        if gradients:
            J, (out, peaks, rho, _, u) = self._sdf_jac[bool(hold_weights)](phi, self._scales())
        else:
            out, (_, peaks, rho, _, u) = self._sdf(phi, self._scales())
        peaks, vm = self._recover_peaks(geometry, {}, u, rho, peaks)
        return self._evaluation({}, [], out, peaks, rho, vm.max(axis=0), J, "sdf")

    def run_density(self, rho, gradients=True) -> Evaluation:
        rho = jnp.asarray(np.clip(np.asarray(rho, float), 1e-9, 1.0))
        J = None
        if gradients:
            J, (out, peaks, rho, vm, _) = self._phys_jac(rho, self._scales())
        else:
            out, (_, peaks, rho, vm, _) = self._phys(rho, self._scales())
        return self._evaluation({}, [], out, peaks, rho, vm, J, "density")


# ---------------------------------------------------------------------------
# Response implementations: forward only, JAX differentiates them.
# ---------------------------------------------------------------------------

def _sym(state):
    return state["analysis"].discretization.sym_factor


@JaxBackend.implements(Mass)
def _mass(state, r, scale):
    d = state["analysis"].discretization
    return jnp.sum(state["vol"]) * d.grid.h ** 3 * d.material.density * 1e-9 * d.sym_factor, None


@JaxBackend.implements(Volume)
def _volume(state, r, scale):
    d = state["analysis"].discretization
    return jnp.sum(state["vol"]) * d.grid.h ** 3 * d.sym_factor, None


@JaxBackend.implements(Compliance)
def _compliance(state, r, scale):
    an = state["analysis"]
    k = an.case_idx[r.label]
    return sum(an.F[c] @ state["u"][c] for c in k) * _sym(state), None


@JaxBackend.implements(Displacement)
def _displacement(state, r, scale):
    an = state["analysis"]
    return an.disp_vectors[r.label] @ state["u"][an.case_idx[r.label][0]], None


@JaxBackend.implements(ReactionForce)
@JaxBackend.implements(ReactionMoment)
def _reaction(state, r, scale):
    """l . (F - K u) + offset, with K assembled from the run's weights and
    without the springs (theory (7.5))."""
    an = state["analysis"]
    c = an.case_idx[r.label][0]
    basis = an.bases[state["kind"]]
    u = state["u"][c]
    fe = an.discretization.E0 * jnp.einsum("eq,qij,ej->ei", state["scale"], basis, u[an.edof])
    Ku = jnp.zeros(an.discretization.ndof).at[an.edof].add(fe)
    return an.reaction_vectors[r.label] @ (an.F[c] - Ku) + r.offset, None


@JaxBackend.implements(MaxVonMises)
@JaxBackend.implements(MaxFailureIndex)
def _max_stress(state, r, scale):
    an = state["analysis"]
    keep = jnp.asarray(an.discretization.stress_mask(r.ignore_near_bcs, r.within))
    measure = state["measures"][r.label][jnp.asarray(an.case_idx[r.label])]  # (c, Ne, S)
    s = keep[:, None] * state["ws"] ** r.relax * measure                     # (c, Ne, S) samples
    peak = jnp.max(s)
    smax = jax.lax.stop_gradient(peak)  # normalization only; S is independent of it
    S = scale * smax * jnp.sum((s / smax) ** r.P) ** (1.0 / r.P)
    return S, peak
