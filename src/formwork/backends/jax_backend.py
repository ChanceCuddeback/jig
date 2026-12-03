"""JAX analysis backend: the whole chain is one differentiable JAX function.

    params -> SDF (same geometry graph, via JaxOps) -> density -> FEM -> responses

``jax.jacrev`` differentiates it end to end, so a new response or geometry
node needs only a forward implementation: no hand-written adjoints.

The linear solve is the one piece JAX cannot differentiate efficiently on its
own.  It is wrapped in ``jax.custom_vjp`` using the self-adjoint rule
``d(u)/d(s_e) = -K^-1 (dK/ds_e) u``, and two solvers are offered:

``solver="direct"`` (default)
    SciPy SuperLU on the host through ``jax.pure_callback``.  Exact, the same
    numbers as the numpy backend, CPU only.  The LU factors are cached so the
    adjoint solves reuse the forward factorization.
``solver="cg"``
    Matrix-free Jacobi-preconditioned conjugate gradients written in JAX.  No
    host round trip, so it can run on GPU, but it is iterative: check
    ``tol`` against the direct solver for your problem.

The backend enables 64-bit floats in JAX (``jax_enable_x64``): the void
stiffness ratio of 1e-6 makes float32 solves unreliable.
"""

from __future__ import annotations

import hashlib
from typing import Callable

import numpy as np

from ..expr import EvalContext
from ..ops import Ops
from ..physics.discretize import Discretization
from ..physics.fem import _V, LinearElastic
from ..responses import Compliance, Displacement, Mass, MaxVonMises, Volume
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

    def smin(self, a, b, k):
        k = jnp.asarray(k)
        ks = jnp.where(k > 0, k, 1.0)  # safe denominator for the sharp branch
        h = jnp.clip(0.5 + 0.5 * (b - a) / ks, 0.0, 1.0)
        smooth = b * (1.0 - h) + a * h - ks * h * (1.0 - h)
        return jnp.where(k > 0, smooth, self.minimum(a, b))


# fn(state, response, scale) -> (value, peak or None); state is a dict of JAX arrays
ResponseImpl = Callable[[dict, object, object], tuple]


@register_analysis
class JaxBackend(AnalysisBackend):
    """End-to-end JAX differentiation with a custom-VJP linear solve."""

    name = "jax"
    _impls: dict[type, ResponseImpl] = {}

    def __init__(self, solver: str = "direct", tol: float = 1e-10, maxiter: int = 20_000,
                 jit: bool = True):
        if solver not in ("direct", "cg"):
            raise ValueError("solver must be 'direct' or 'cg'")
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
        self.param_names = [p.name for p in study.geometry.params()]
        self.ops = JaxOps()

        # Constant arrays, transferred once.
        self.centers = jnp.asarray(d.centers)
        self.edof = jnp.asarray(d.edof)
        self.ke = jnp.asarray(d.ke)
        self.DB = jnp.asarray(d.D0 @ d.B0)
        self.F = jnp.asarray(d.F)
        free = np.zeros(d.ndof)
        free[d.free] = 1.0
        self.free_mask = jnp.asarray(free)
        self.disp_vectors = {r.label: jnp.asarray(d.mean_displacement_vector(r.region, r.direction))
                             for r in self.responses if isinstance(r, Displacement)}
        self._solve = self._make_solve()

        wrap = jax.jit if backend.jit else (lambda f: f)
        self._fwd = wrap(self._forward)
        self._jac = wrap(jax.jacrev(self._forward, has_aux=True))
        self._phys = wrap(self._physics)
        self._phys_jac = wrap(jax.jacrev(self._physics, has_aux=True))

    # -- linear solve with a custom VJP ------------------------------------------
    def _make_solve(self) -> Callable:
        d, be = self.discretization, self.backend
        E = d.material.E
        edof, ke, F, mask = self.edof, self.ke, self.F, self.free_mask
        ndof = d.ndof

        if be.solver == "direct":
            fem = LinearElastic(d.grid, E, d.material.nu, d.penal, d.emin)
            fem.set_bcs(d.fixed, d.F)
            cache = {"key": None}

            def host_solve(scale, rhs):
                scale = np.asarray(scale)
                key = hashlib.sha1(scale.tobytes()).digest()
                if cache["key"] != key:
                    fem.factorize(scale)
                    cache["key"] = key
                return fem.solve_rhs(np.asarray(rhs))

            out = jax.ShapeDtypeStruct((ndof,), jnp.float64)

            def linsolve(scale, rhs):
                return jax.pure_callback(host_solve, out, scale, rhs, vmap_method="sequential")
        else:
            def matvec_for(scale):
                def K(x):
                    xe = (x * mask)[edof]                               # (Ne, 24)
                    fe = (xe @ ke) * (E * scale)[:, None]
                    return mask * jnp.zeros(ndof).at[edof].add(fe) + (1.0 - mask) * x
                return K

            def linsolve(scale, rhs):
                diag = jnp.zeros(ndof).at[edof].add(jnp.diag(ke)[None, :] * (E * scale)[:, None])
                inv = jnp.where(mask > 0, 1.0 / jnp.where(diag > 0, diag, 1.0), 1.0)
                x, _ = _jax_cg(matvec_for(scale), rhs * mask, M=lambda r: inv * r,
                               tol=be.tol, maxiter=be.maxiter)
                return x * mask

        @jax.custom_vjp
        def solve(scale):
            return linsolve(scale, F)

        def solve_fwd(scale):
            u = linsolve(scale, F)
            return u, (scale, u)

        def solve_bwd(res, ubar):
            scale, u = res
            lam = linsolve(scale, ubar)                                  # K symmetric
            dscale = -E * jnp.einsum("ei,ij,ej->e", lam[edof], ke, u[edof])
            return (dscale,)

        solve.defvjp(solve_fwd, solve_bwd)
        return solve

    # -- the differentiable model -------------------------------------------------
    def _forward(self, x, scales):
        """x: all parameter values (ordered like ``param_names``); scales: one
        stress-aggregate scale per response.  Returns (responses, aux)."""
        d = self.discretization
        values = {n: x[i] for i, n in enumerate(self.param_names)}
        ctx = EvalContext(values, [], self.ops)
        c = self.centers
        phi = self.study.geometry.sdf(ctx, (c[:, 0], c[:, 1], c[:, 2]))
        rho = jnp.clip(0.5 * (1.0 - jnp.tanh(phi / d.projection_width)), 1e-9, 1.0)
        return self._physics(rho, scales)

    def _physics(self, rho, scales):
        """Element densities -> (responses, aux).  Shared by parametric and
        density (topology) runs."""
        d = self.discretization
        scale = d.emin + (1.0 - d.emin) * rho ** d.penal
        u = self._solve(scale)
        sig = u[self.edof] @ self.DB.T                                    # (Ne, 6)
        vm = jnp.sqrt(jnp.maximum(jnp.einsum("ei,ij,ej->e", sig, jnp.asarray(_V), sig), 1e-30))
        state = {"rho": rho, "u": u, "vm": vm, "analysis": self}
        vals, peaks = [], []
        for i, r in enumerate(self.responses):
            v, peak = self.backend._impls[type(r)](state, r, scales[i])
            vals.append(v)
            peaks.append(jnp.nan if peak is None else peak)
        out = jnp.stack(vals)
        return out, (out, jnp.stack(peaks), rho, vm)

    # -- Analysis interface ----------------------------------------------------------
    def _scales(self):
        return jnp.asarray([getattr(r, "scale", 1.0) for r in self.responses], dtype=jnp.float64)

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
            J, (out, peaks, rho, vm) = self._jac(x, self._scales())
            J = np.asarray(J)[:, [self.param_names.index(n) for n in design]]
        else:
            out, (_, peaks, rho, vm) = self._fwd(x, self._scales())
        return self._evaluation(vals, design, out, peaks, rho, vm, J, "params")

    def run_density(self, rho, gradients=True) -> Evaluation:
        rho = jnp.asarray(np.clip(np.asarray(rho, float), 1e-9, 1.0))
        J = None
        if gradients:
            J, (out, peaks, rho, vm) = self._phys_jac(rho, self._scales())
        else:
            out, (_, peaks, rho, vm) = self._phys(rho, self._scales())
        return self._evaluation({}, [], out, peaks, rho, vm, J, "density")


# ---------------------------------------------------------------------------
# Response implementations: forward only, JAX differentiates them.
# ---------------------------------------------------------------------------

def _sym(state):
    return state["analysis"].discretization.sym_factor


@JaxBackend.implements(Mass)
def _mass(state, r, scale):
    d = state["analysis"].discretization
    return jnp.sum(state["rho"]) * d.grid.h ** 3 * d.material.density * 1e-9 * d.sym_factor, None


@JaxBackend.implements(Volume)
def _volume(state, r, scale):
    d = state["analysis"].discretization
    return jnp.sum(state["rho"]) * d.grid.h ** 3 * d.sym_factor, None


@JaxBackend.implements(Compliance)
def _compliance(state, r, scale):
    return state["analysis"].F @ state["u"] * _sym(state), None


@JaxBackend.implements(Displacement)
def _displacement(state, r, scale):
    return state["analysis"].disp_vectors[r.label] @ state["u"], None


@JaxBackend.implements(MaxVonMises)
def _max_von_mises(state, r, scale):
    s = state["rho"] ** r.relax * state["vm"]
    peak = jnp.max(s)
    smax = jax.lax.stop_gradient(peak)  # normalization only; S is independent of it
    S = scale * smax * jnp.sum((s / smax) ** r.P) ** (1.0 / r.P)
    return S, peak
