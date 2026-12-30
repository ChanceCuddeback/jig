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
    field makes a host round trip, so it can run on GPU, but it is iterative:
    check ``tol`` against the direct solver for your problem.  A solve,
    forward or adjoint, that has not reached ``tol`` in ``maxiter``
    iterations raises ``SolverError``.

**Physics and responses written in NumPy run here unchanged.**  Elasticity
and jig's older responses have native JAX versions (above).  Any other
physics (``physics/base.py``) is called on the host through
``jax.pure_callback``, with its ``solve`` as the forward pass and its
``vjp`` as the backward one, and any other response likewise through
``Response.evaluate``.  With ``solver="cg"`` those parts still run on the
host.  A solver that has a ``trace`` method (``physics.autodiff``) is
differentiated by JAX directly.

The backend enables 64-bit floats in JAX (``jax_enable_x64``): the void
stiffness ratio of 1e-6 makes float32 solves unreliable.
"""

from __future__ import annotations

import functools
import hashlib
import threading
from typing import Callable

import numpy as np

from ..errors import ModelError, SolverError
from ..expr import EvalContext
from ..ops import Ops
from ..physics.base import Model, ResponseView, add_states, prepare_physics
from ..physics.discretize import Discretization
from ..physics.elasticity import ElasticitySolver
from ..physics.fem import VON_MISES, LinearElastic
from ..responses import (Compliance, Displacement, Mass, MaxFailureIndex, MaxVonMises, Reaction,
                         ReactionForce, ReactionMoment, Volume)
from .base import Analysis, AnalysisBackend, Evaluation, register_analysis

try:  # optional dependency
    import jax
    import jax.numpy as jnp
    import jax.scipy.ndimage  # noqa: F401
except ImportError:  # pragma: no cover - depends on environment
    jax = jnp = None


class JaxOps(Ops):
    """Geometry operations on JAX arrays.  Gradients come from tracing."""

    name = "jax"
    xp = jnp

    def value(self, x): return jax.lax.stop_gradient(jnp.asarray(x))
    def pick(self, values, index): return jnp.stack([jnp.asarray(v, dtype=float) for v in values])[index]
    def sin(self, x): return jnp.sin(x)
    def cos(self, x): return jnp.cos(x)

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

    def where(self, cond, a, b): return jnp.where(cond, a, b)

    def only_where(self, mask, fn, p, default):
        # Shapes must be static under tracing: evaluate every point.
        return jnp.where(mask, fn(p), default)

    def stop(self, x): return jax.lax.stop_gradient(jnp.asarray(x))

    def gradient(self, field, p):
        p = tuple(p)
        one, zero = jnp.ones_like(p[0]), jnp.zeros_like(p[0])
        out = [jax.jvp(lambda *q: field(q), p, tuple(one if j == i else zero for j in range(3)))
               for i in range(3)]
        return out[0][0], [d for _, d in out]

    def repeat(self, step, x, y, n, tol, where):
        return jax.lax.fori_loop(0, n, lambda _, y: step(x, y), tuple(y))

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


def _pcg(K, b, inv, tol: float, maxiter: int):
    """Conjugate gradients for K x = b from x = 0, preconditioned by the
    diagonal ``inv``.  Returns x, the relative residual |r| / |b| (0 for
    b = 0) and the number of iterations.  The algorithm, and the numbers,
    of ``jax.scipy.sparse.linalg.cg``, which does not say whether it
    converged."""
    bb = b @ b
    target = jnp.square(tol) * bb

    def going(state):
        _, r, gamma, _, k = state
        return (r @ r > target) & (gamma > 0) & (k < maxiter)

    def step(state):
        x, r, gamma, p, k = state
        Kp = K(p)
        pKp = p @ Kp
        alpha = jnp.where(pKp > 0, gamma / pKp, 0.0)
        x, r = x + alpha * p, r - alpha * Kp
        z = inv * r
        gamma_new = jnp.where(pKp > 0, r @ z, 0.0)
        return x, r, gamma_new, z + (gamma_new / gamma) * p, k + 1

    z = inv * b
    x, r, _, _, k = jax.lax.while_loop(going, step, (jnp.zeros_like(b), b, b @ z, z, 0))
    return x, jnp.sqrt(r @ r / jnp.where(bb > 0, bb, 1.0)), k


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
        self.solvers = prepare_physics(d)
        self.elastic = next((s for s in self.solvers if isinstance(s, ElasticitySolver)), None)
        self.param_names = [p.name for p in study.geometry.params()]
        self.ops = JaxOps()

        #: Most iterations any CG solve of the last run took (0 with "direct").
        self.cg_iterations = 0
        self._cg_solves: list[tuple[float, int]] = []    # (relative residual, iterations)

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
        self._solves = {k: self._make_solve(basis) for k, (basis, _) in self.models.items()} \
            if self.elastic is not None else {}
        ex = self.elastic.expansion if self.elastic is not None else None
        self.expansion = None if ex is None else {
            "T0": ex.T0, "D_alpha": jnp.asarray(ex.D_alpha), "nodes": jnp.asarray(d.element_nodes),
            "g": {k: jnp.asarray(v) for k, v in ex.g.items()},
            "incl_scale": {k: jnp.asarray(v) for k, v in ex.incl_scale.items()},
            "N": {k: jnp.asarray(v) for k, v in ex.N.items()},
            "incl": jnp.asarray(ex.incl), "incl_load": jnp.asarray(ex.incl_load)}
        self._hosted = {(id(s), k): _hosted_physics(s, d, k) for s in self.solvers
                        if s is not self.elastic and not hasattr(s, "trace") for k in self.models}
        self._hosted_responses = {(r.label, k): _hosted_response(r, d, k) for r in self.responses
                                  if backend.implementation(type(r)) == "evaluate"
                                  for k in self.models}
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
        """``solve(scale, F)`` for weights (Ne, Q) on the unit-modulus stiffness
        basis (Q, 24, 24): K_e = E * sum_q scale[e, q] * basis[q], and loads
        (C, ndof).  Returns one displacement per load case, (C, ndof)."""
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
                    x, residual, k = _pcg(K, b * mask, inv, be.tol, be.maxiter)
                    # Two numbers to the host, also from a vmapped adjoint;
                    # _run raises from them, which traced code cannot.
                    jax.debug.callback(self._cg_done, residual, k)
                    return x * mask
                return jnp.stack([one(b) for b in rhs])                  # one CG per case

        @jax.custom_vjp
        def solve(scale, rhs):
            return linsolve(scale, rhs)

        def solve_fwd(scale, rhs):
            u = linsolve(scale, rhs)
            return u, (scale, u)

        def solve_bwd(res, ubar):
            scale, u = res
            lam = linsolve(scale, ubar)                                  # K symmetric
            dscale = -E * jnp.einsum("cei,qij,cej->eq", lam[:, edof], basis, u[:, edof])
            return dscale, lam          # lam is zero at the held DOFs

        solve.defvjp(solve_fwd, solve_bwd)
        return solve

    def _cg_done(self, residual, iterations):
        self._cg_solves += zip(np.ravel(residual).tolist(), np.ravel(iterations).tolist())

    def _run(self, fn, *args):
        """``fn(*args)``, refusing its results if a CG solve in it, forward or
        adjoint, stopped short of ``tol``."""
        self._cg_solves.clear()
        out = fn(*args)
        if self.backend.solver == "cg":
            jax.block_until_ready(out)
            jax.effects_barrier()        # every _cg_done has run
            self.cg_iterations = max((k for _, k in self._cg_solves), default=0)
            tol = self.backend.tol
            # "not <=" so that NaN counts as failed; the margin is round-off's
            failed = [s for s in self._cg_solves if not s[0] <= tol * (1 + 1e-6)]
            if failed:
                residual, k = max(failed, key=lambda s: np.inf if np.isnan(s[0]) else s[0])
                raise SolverError(
                    f"conjugate gradients did not converge in {len(failed)} of "
                    f"{len(self._cg_solves)} solves: relative residual {residual:.2g} after {k} "
                    f"iterations, against tol={tol:g}.  Raise maxiter (JaxBackend(solver='cg', "
                    "maxiter=...)), loosen tol, or use a direct solver (backend='numpy')")
        return out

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
        return self._respond("shape", a, a.mean(1), scale, jnp.maximum(ws, 1e-9), scales)

    def _physics(self, rho, scales):
        """Density model: element densities -> (responses, aux)."""
        d = self.discretization
        scale = d.emin + (1.0 - d.emin) * rho ** d.penal
        if d.incl_fill_el is None:
            return self._respond("density", rho[:, None], rho, scale[:, None], rho[:, None], scales)
        keep = 1.0 - d.incl_fill_el
        scale = keep * scale + d.incl_fill_el * d.incl_scale_el
        vol = rho * keep
        return self._respond("density", rho[:, None], vol, scale[:, None],
                             jnp.maximum(vol, 1e-9)[:, None], scales)

    def _elasticity(self, kind, scale, states):
        """Displacements, stresses at the samples and the loads they answer to."""
        F = external = self.F if "force_input" not in states else self.F + states["force_input"]
        thermal = None
        if self.expansion is not None:       # theory (7.6a), as elasticity.ThermalExpansion
            ex = self.expansion
            rise = states["temperature"][:, ex["nodes"]] - ex["T0"]                 # (C, Ne, 8)
            fe = jnp.einsum("eq,cen,qni->cei", scale - ex["incl_scale"][kind], rise, ex["g"][kind])
            fe = fe.at[:, ex["incl"]].add(
                jnp.einsum("cen,eni->cei", rise[:, ex["incl"]], ex["incl_load"]))
            F = F + jax.vmap(lambda f: jnp.zeros(F.shape[1]).at[self.edof].add(f))(fe)
            thermal = (rise @ ex["N"][kind].T)[..., None] * ex["D_alpha"]           # (C, Ne, S, 6)
        u = self._solves[kind](scale, F)                                 # (C, ndof)
        sig = jnp.einsum("cei,sai->cesa", u[:, self.edof], self.models[kind][1])    # (C, Ne, S, 6)
        if thermal is not None:
            sig = sig - thermal
        vm = VON_MISES.value(sig, xp=jnp)                                # (C, Ne, S)
        measures = {label: vm if m is VON_MISES else m.value(sig, xp=jnp)
                    for label, m in self.stress_measures.items()}
        if self.hot_strength:
            d = self.discretization
            T = states["temperature"][:, jnp.asarray(d.element_nodes)] @ d._sample_functions(kind).T
            for label, hot in self.hot_strength.items():
                measures[label] = measures[label] / hot.strength_factor(T, xp=jnp)
        return {"u": u, "F": F, "external": external, "vm": vm, "measures": measures}

    def _respond(self, kind, fill, vol, scale, ws, scales):
        fields = {"fill": fill, "vol": vol, "ws": ws, "scale": scale}
        state = {**fields, "rho": vol, "kind": kind, "analysis": self}
        states = {}
        for s in self.solvers:
            if s is self.elastic:
                state.update(self._elasticity(kind, scale, states))
                states["displacement"] = state["u"]
            elif hasattr(s, "trace"):
                add_states(states, s.trace(kind, fields, states))
            else:
                add_states(states, self._hosted[id(s), kind](fields, states))
        state["states"] = states
        vals, peaks = [], []
        for i, r in enumerate(self.responses):
            how = self.backend.implementation(type(r))
            if how == "evaluate":
                v, peak = self._hosted_responses[r.label, kind](fields, states, scales[i])
            else:
                v, peak = how(state, r, scales[i])
            vals.append(v)
            peaks.append(jnp.nan if peak is None else peak)
        out = jnp.stack(vals)
        stress = {}                       # the stress fields of a density model
        if self.elastic is not None:
            stress["von_mises"] = state["vm"][:, :, 0].max(axis=0)
            if self.index_label is not None:
                stress["failure_index"] = state["measures"][self.index_label][:, :, 0].max(axis=0)
        return out, (out, jnp.stack(peaks), vol, stress, states)

    # -- Analysis interface ----------------------------------------------------------
    def _scales(self):
        return jnp.asarray([self.stress_scales.get(r.label, 1.0) for r in self.responses],
                           dtype=jnp.float64)

    def _evaluation(self, vals, design, out, peaks, rho, stress, states, J, wrt):
        out, peaks = np.asarray(out), np.asarray(peaks)
        res, grads, pk = {}, {}, {}
        for i, r in enumerate(self.responses):
            res[r.label] = float(out[i])
            grads[r.label] = np.asarray(J[i]) if J is not None else np.zeros(0)
            if not np.isnan(peaks[i]):
                pk[r.label] = float(peaks[i])
        fields = {"rho": np.asarray(rho), **{k: np.asarray(v) for k, v in stress.items()}}
        states = {k: np.asarray(v) for k, v in states.items()}
        for s in self.solvers:
            fields.update(s.element_fields(states))
        self.discretization.record_inputs(states)
        return Evaluation(vals, design, res, grads, pk, fields, self.discretization, "jax", wrt, states,
                          self._shape_warnings(wrt, vals)
                          + [w for s in self.solvers for w in s.warnings(states)]
                          + self._strength_warnings(states, fields["rho"]))

    def run(self, values=None, gradients=True) -> Evaluation:
        vals = self._values(values)
        x = jnp.asarray([float(vals[n]) for n in self.param_names])
        design = [p.name for p in self.study.design_params()] if gradients else []
        J = None
        if gradients:
            J, (out, peaks, rho, _, states) = self._run(self._jac, x, self._scales())
            J = np.asarray(J)[:, [self.param_names.index(n) for n in design]]
        else:
            out, (_, peaks, rho, _, states) = self._run(self._fwd, x, self._scales())
        peaks, stress = self._recover_peaks(self.study.geometry, vals, states, rho, peaks)
        return self._evaluation(vals, design, out, peaks, rho, stress, states, J, "params")

    def _recover_peaks(self, geometry, vals, states, rho, peaks):
        """Explicit shape: the reported stress peaks are recovered on the
        surface (host side).  Returns them and the stress fields they come
        from (none without elasticity)."""
        if self.elastic is None:
            return peaks, {}
        u, rho_np = np.asarray(states["displacement"]), np.asarray(rho)
        ex = self.elastic.expansion
        thermal = None if ex is None else (ex.rise(np.asarray(states["temperature"])), ex.D_alpha)
        vm = self.discretization.surface_von_mises(geometry, vals, u, rho_np, thermal)    # (C, Ne)
        found, stress = self._surface_peaks(geometry, vals, u, rho_np, vm, thermal,
                                            states.get("temperature"))
        peaks = np.asarray(peaks).copy()
        for i, r in enumerate(self.responses):
            if r.label in found:
                peaks[i] = found[r.label]
        return peaks, stress

    def run_sdf(self, phi, geometry, gradients=True, hold_weights=False) -> Evaluation:
        phi = jnp.asarray(np.asarray(phi, float))
        J = None
        if gradients:
            J, (out, peaks, rho, _, states) = self._run(self._sdf_jac[bool(hold_weights)], phi,
                                                            self._scales())
        else:
            out, (_, peaks, rho, _, states) = self._run(self._sdf, phi, self._scales())
        peaks, stress = self._recover_peaks(geometry, {}, states, rho, peaks)
        return self._evaluation({}, [], out, peaks, rho, stress, states, J, "sdf")

    def run_density(self, rho, gradients=True) -> Evaluation:
        rho = jnp.asarray(np.clip(np.asarray(rho, float), 1e-9, 1.0))
        J = None
        if gradients:
            J, (out, peaks, rho, stress, states) = self._run(self._phys_jac, rho, self._scales())
        else:
            out, (_, peaks, rho, stress, states) = self._run(self._phys, rho, self._scales())
        return self._evaluation({}, [], out, peaks, rho, stress, states, J, "density")


# ---------------------------------------------------------------------------
# NumPy physics and responses inside the JAX graph
# ---------------------------------------------------------------------------

def _host_model(disc, kind, fields) -> Model:
    f = {k: np.asarray(v) for k, v in fields.items()}
    return Model(f["vol"], f["scale"], f["ws"], disc.DB_sub if kind == "shape" else disc.DB_el,
                 kind, f["fill"])


def _hosted_physics(solver, disc, kind):
    """``f(fields, states) -> states`` running a NumPy ``PhysicsSolver`` on the
    host, differentiated by its ``vjp``."""
    shapes = {k: jax.ShapeDtypeStruct(s, jnp.float64) for k, s in solver.shapes().items()}
    solved = {"key": None}
    lock = threading.RLock()           # as _make_solve's: XLA may run callbacks at once

    def key_of(fields, states):
        h = hashlib.sha1()
        for tree in (fields, states):
            for k in sorted(tree):
                h.update(np.asarray(tree[k]).tobytes())
        return h.digest()

    def host_solve(fields, states):
        with lock:
            states = {k: np.asarray(v) for k, v in states.items()}
            out = solver.solve(_host_model(disc, kind, fields), states)
            solved["key"] = key_of(fields, states)
            return {k: np.asarray(out[k], float) for k in shapes}

    def one(x, ndim):
        """An argument that jacrev did not batch, without the leading axes of
        length 1 that ``expand_dims`` gives it."""
        x = np.asarray(x)
        return x.reshape(x.shape[x.ndim - ndim:])

    def host_vjp(fields, states, out, cot):
        # Under jacrev, cot has a leading axis, one row per response.
        fields = {k: one(v, 1 if k == "vol" else 2) for k, v in fields.items()}
        states = {k: one(v, 2) for k, v in states.items()}
        out = {k: one(v, 2) for k, v in out.items()}
        lead = next(iter(cot.values())).shape[:-2]
        cot = {k: np.asarray(v).reshape((-1,) + v.shape[-2:]) for k, v in cot.items()}
        zeros = {k: np.zeros(lead + v.shape) for k, v in {**fields, **states}.items()}
        with lock:
            if solved["key"] != key_of(fields, states):     # another model was solved since
                host_solve(fields, states)
            got = solver.vjp(_host_model(disc, kind, fields), {**states, **out}, cot)
        zeros.update({k: np.asarray(v, float).reshape(zeros[k].shape) for k, v in got.items()})
        return ({k: zeros[k] for k in fields}, {k: zeros[k] for k in states})

    @jax.custom_vjp
    def f(fields, states):
        return jax.pure_callback(host_solve, shapes, fields, states, vmap_method="sequential")

    def fwd(fields, states):
        out = f(fields, states)
        return out, (fields, states, out)

    def bwd(res, cot):
        fields, states, out = res
        like = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, jnp.float64), (fields, states))
        return jax.pure_callback(host_vjp, like, fields, states, out, cot, vmap_method="expand_dims")

    f.defvjp(fwd, bwd)
    return f


def _hosted_response(r, disc, kind):
    """``f(fields, states, scale) -> (value, peak)`` running
    ``Response.evaluate`` on the host; its partials are the residuals."""
    def host(fields, states, scale):
        states = {k: np.asarray(v) for k, v in states.items()}
        value, grads, peak = r.evaluate(
            ResponseView(disc, _host_model(disc, kind, fields), states, float(scale)))
        full = {k: np.asarray(grads.get(k, np.zeros(np.shape(v))), float)
                for k, v in {**fields, **states}.items()}
        return (np.asarray(value, float), np.asarray(np.nan if peak is None else peak, float),
                {k: full[k] for k in fields}, {k: full[k] for k in states})

    def call(fields, states, scale):
        num = jax.ShapeDtypeStruct((), jnp.float64)
        like = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, jnp.float64), (fields, states))
        return jax.pure_callback(host, (num, num, *like), fields, states, scale,
                                 vmap_method="sequential")

    @jax.custom_vjp
    def f(fields, states, scale):
        return call(fields, states, scale)[:2]

    def fwd(fields, states, scale):
        value, peak, dfields, dstates = call(fields, states, scale)
        return (value, peak), (dfields, dstates)

    def bwd(res, cot):
        dfields, dstates = jax.tree.map(lambda x: cot[0] * x, res)
        return dfields, dstates, jnp.zeros(())      # the drivers own the scale

    f.defvjp(fwd, bwd)
    return f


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
    return sum(state["external"][c] @ state["u"][c] for c in k) * _sym(state), None


@JaxBackend.implements(Displacement)
def _displacement(state, r, scale):
    an = state["analysis"]
    return an.disp_vectors[r.label] @ state["u"][an.case_idx[r.label][0]], None


@JaxBackend.implements(ReactionForce)
@JaxBackend.implements(ReactionMoment)
def _reaction(state, r, scale):
    """l . (F - K u) + offset, with K assembled from the run's weights and
    without the springs (theory (7.5)); F includes the thermal load."""
    an = state["analysis"]
    c = an.case_idx[r.label][0]
    basis = an.bases[state["kind"]]
    u = state["u"][c]
    fe = an.discretization.E0 * jnp.einsum("eq,qij,ej->ei", state["scale"], basis, u[an.edof])
    Ku = jnp.zeros(an.discretization.ndof).at[an.edof].add(fe)
    return an.reaction_vectors[r.label] @ (state["F"][c] - Ku) + r.offset, None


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
