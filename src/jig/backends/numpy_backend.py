"""The built-in analysis backend: NumPy + SciPy, no optional dependencies.

Gradients come from two hand-written pieces chained together:

* geometry -> material fields: forward-mode dual numbers (``ad.py``) give
  the derivatives of the finite-cell fields with respect to the design
  parameters, cost O(params x sub-cell points);
* material fields -> response: an adjoint per response and load case,
  reusing the forward factorization.  A response asks for its adjoint with
  ``an.adjoint_term``; once every response has run, all their right-hand
  sides go to the solver in one call, which costs much less per right-hand
  side than one call each.  Without gradients no adjoint is solved.

A model run produces three per-element fields, and every response is
differentiated with respect to them (see ``Model``):

``vol``   (Ne,)     material volume fraction: mass and volume;
``scale`` (Ne, Q)   weights on the stiffness basis: the stiffness;
``ws``    (Ne, S)   inside-ness of each stress sample point: stress.

Each response type has a small implementation function registered with
``@NumpyBackend.implements(ResponseType)``.  It returns
``(value, {field: d value / d field}, peak or None)``.  A partial that
needs the adjoint is ``an.adjoint_term(dR_du, u)`` in place of an array.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .. import ad
from ..expr import EvalContext
from ..ops import NUMPY_OPS
from ..physics.discretize import Discretization
from ..physics.fem import VON_MISES, LinearElastic
from ..responses import (Compliance, Displacement, Mass, MaxFailureIndex, MaxVonMises,
                         ReactionForce, ReactionMoment, Volume)
from .base import Analysis, AnalysisBackend, Evaluation, register_analysis

# fn(analysis, response) -> (value, {field: gradient}, peak or None)
ResponseImpl = Callable[["NumpyAnalysis", object], tuple]


@dataclass
class Model:
    """Material fields of one run, and the constant matrices they act on."""

    vol: np.ndarray        # (Ne,)
    scale: np.ndarray      # (Ne, Q)
    ws: np.ndarray         # (Ne, S)
    DB: np.ndarray         # (S, 6, 24) stress at each sample point
    kind: str              # "shape" or "density"


class AdjointTerm:
    """A response's stiffness partial ``explicit - lam . (dK/d scale) u`` with
    K lam = rhs (theory (7.4)), its adjoint to be solved together with every
    other response's.  ``rhs`` and ``u`` are (c, ndof), one row per load case."""

    __slots__ = ("rhs", "u", "explicit")

    def __init__(self, rhs, u, explicit=None):
        self.rhs, self.u, self.explicit = np.atleast_2d(rhs), np.atleast_2d(u), explicit


@register_analysis
class NumpyBackend(AnalysisBackend):
    """Forward-mode AD for geometry, adjoint FEM for physics (CPU, SuperLU)."""

    name = "numpy"
    _impls: dict[type, ResponseImpl] = {}

    @classmethod
    def implements(cls, response_type: type):
        def deco(fn):
            cls._impls[response_type] = fn
            return fn
        return deco

    def supports(self, response_type):
        return response_type in self._impls

    def prepare(self, study):
        return NumpyAnalysis(self, study)


class NumpyAnalysis(Analysis):
    def __init__(self, backend: NumpyBackend, study, discretization: Discretization | None = None):
        self.backend, self.study = backend, study
        self.discretization = disc = discretization or Discretization(study)
        for r in study.responses():
            if not backend.supports(type(r)):
                raise NotImplementedError(f"numpy backend has no implementation of {r.kind}")
        self._init_stress_scales()
        self._fems = {
            "shape": LinearElastic(disc.grid, disc.E0, disc.D_hat, 1.0, disc.emin,
                                   basis=disc.K_sub),
            "density": LinearElastic(disc.grid, disc.E0, disc.D_hat, disc.penal, disc.emin,
                                     basis=disc.K_el),
        }
        for fem in self._fems.values():
            fem.set_bcs(disc.fixed, disc.F, disc.springs)

    # Exposed for response implementations.
    @property
    def sym_factor(self):
        return self.discretization.sym_factor

    def adjoint_term(self, rhs: np.ndarray, u: np.ndarray, explicit=None) -> AdjointTerm:
        """A response's ``"scale"`` partial ``explicit - lam . (dK/d scale) u``
        with K lam = rhs = dR/du (theory (7.4)).  ``rhs`` and ``u``: (ndof,),
        or (c, ndof) with one row per load case, the contractions summed
        (7.4a).  The adjoint is solved later, with every other response's."""
        return AdjointTerm(rhs, u, explicit)

    def _solve_adjoints(self, out: dict, gradients: bool) -> dict:
        """Replace every ``AdjointTerm`` in the responses' partials: all their
        right-hand sides in one ``solve_rhs``, or none without gradients."""
        fem = self.fem
        terms = [x for _, g, _ in out.values() for x in g.values() if isinstance(x, AdjointTerm)]
        done = {}
        if gradients and terms:
            lam = fem.solve_rhs(np.concatenate([t.rhs for t in terms]))
            start = 0
            for t in terms:
                n = t.rhs.shape[0]
                dK = fem.contract(lam[start:start + n], t.u)
                done[id(t)] = -dK if t.explicit is None else t.explicit - dK
                start += n
        return {lab: (v, {k: done[id(x)] if isinstance(x, AdjointTerm) else x
                          for k, x in g.items() if gradients or not isinstance(x, AdjointTerm)}, p)
                for lab, (v, g, p) in out.items()}

    # -- material models ----------------------------------------------------------
    def shape_model(self, values: dict, design: list[str]):
        """Finite-cell fields of the geometry at ``values`` and their
        derivatives with respect to ``design`` (P leading axis), or None."""
        d = self.discretization
        Ne, Q, P = d.grid.n_elements, d.xi_sub.shape[0], len(design)
        pts = d.sub_points
        ctx = EvalContext(values, design, NUMPY_OPS)
        phi = self.study.geometry.sdf(ctx, tuple(ad.Dual(pts[:, i]) for i in range(3)))
        model, (da_dphi_part, dws_dphi_part) = self.sdf_model(phi.v)
        if not P:
            return model, None
        dphi = ad.stack_grad(phi, P)              # (P, Ne*Q)
        da = (dphi * da_dphi_part).reshape(P, Ne, Q)
        dws = (dphi * dws_dphi_part).reshape(P, Ne, Q)
        return model, {"vol": da.mean(2), "scale": (1.0 - d.emin) * da, "ws": dws}

    def sdf_model(self, phi: np.ndarray):
        """Finite-cell fields of the SDF values ``phi`` at the sub-cell
        samples (Ne*Q,), and the derivatives of fill and stress weight with
        respect to them."""
        d = self.discretization
        Ne, Q = d.grid.n_elements, d.xi_sub.shape[0]
        a, da_dphi = d.inside(phi)            # fill of each sub-cell
        ws, dws_dphi = d.inside(phi, shift=1.0)     # stress samples: on the surface counts fully
        # Inclusions (theory (5.6)): the part's material is only what lies
        # outside them, min(a, 1 - beta), and they add their own stiffness.
        # In an insert's hole a is already 1 - beta; where the part is solid
        # under an inclusion, the inclusion replaces it.
        if d.incl_fill is not None:
            room = (1.0 - d.incl_fill).ravel()
            da_dphi = np.where(a < room, da_dphi, 0.0)
            dws_dphi = np.where(ws < room, dws_dphi, 0.0)
            a, ws = np.minimum(a, room), np.minimum(ws, room)
        ws = np.maximum(ws, 1e-9)
        scale = d.emin + (1.0 - d.emin) * a
        if d.incl_fill is not None:
            scale = scale + (d.incl_fill * d.incl_scale).ravel()
        model = Model(a.reshape(Ne, Q).mean(1), scale.reshape(Ne, Q), ws.reshape(Ne, Q),
                      d.DB_sub, "shape")
        return model, (da_dphi, dws_dphi)

    def density_model(self, rho: np.ndarray) -> Model:
        d = self.discretization
        scale = d.emin + (1.0 - d.emin) * rho ** d.penal
        if d.incl_fill_el is None:
            return Model(rho, scale[:, None], rho[:, None], d.DB_el, "density")
        keep = 1.0 - d.incl_fill_el                     # theory (6.3): the inclusions' share
        scale = keep * scale + d.incl_fill_el * d.incl_scale_el
        vol = rho * keep
        return Model(vol, scale[:, None], np.maximum(vol, 1e-9)[:, None], d.DB_el, "density")

    # -- solve and respond ----------------------------------------------------------
    def _physics(self, model: Model, values: dict, gradients: bool = True, geometry=None):
        """Solve every load case, then every response's value, field
        gradients (if ``gradients``) and peak.  ``fem.u`` is (C, ndof), one
        row per case.  ``geometry`` (default: the study's) is the shape whose
        surface the peaks are recovered on."""
        geometry = self.study.geometry if geometry is None else geometry
        self.model = model
        self.rho = model.vol
        self.fem = fem = self._fems[model.kind]
        fem.factorize(model.scale)
        fem.u = fem.solve_rhs(fem.F)
        sig = np.stack([np.einsum("ei,sai->esa", uc[fem.edof], model.DB)
                        for uc in fem.u])                                   # (C, Ne, S, 6)
        self.sig = sig
        self.vm = VON_MISES.value(sig)
        # Each stress response's measure at the samples, (C, Ne, S).
        self.measures = {label: self.vm if m is VON_MISES else m.value(sig)
                         for label, m in self.stress_measures.items()}
        out = {}
        for r in self.study.responses():
            out[r.label] = self.backend._impls[type(r)](self, r)
        out = self._solve_adjoints(out, gradients)
        if model.kind == "shape":
            vm_cases = self.discretization.surface_von_mises(geometry, values, fem.u,
                                                                model.vol)   # (C, Ne)
            peaks = self._surface_peaks(geometry, values, fem.u, model.vol, vm_cases)
            out = {lab: (v, g, peaks.get(lab, p)) for lab, (v, g, p) in out.items()}
        else:
            vm_cases = self.vm[:, :, 0]
        return out, vm_cases.max(axis=0)

    def _evaluation(self, out, vm_field, chain, vals, design, wrt) -> Evaluation:
        res, grads, peaks = {}, {}, {}
        for label, (v, g, peak) in out.items():
            res[label] = float(v)
            grads[label] = chain(g)
            if peak is not None:
                peaks[label] = float(peak)
        fields = {"rho": self.model.vol, "von_mises": vm_field}
        return Evaluation(vals, design, res, grads, peaks, fields, self.discretization, "numpy", wrt)

    def run(self, values=None, gradients=True) -> Evaluation:
        vals = self._values(values)
        design = [p.name for p in self.study.design_params()] if gradients else []
        model, dmodel = self.shape_model(vals, design)
        out, vm_field = self._physics(model, vals, bool(design))

        def chain(g):
            if dmodel is None:
                return np.zeros(0)
            total = np.zeros(len(design))
            for k, gk in g.items():
                total += np.tensordot(dmodel[k], gk, axes=gk.ndim)
            return total
        return self._evaluation(out, vm_field, chain, vals, design, "params")

    def run_density(self, rho, gradients=True) -> Evaluation:
        rho = np.clip(np.asarray(rho, float), 1e-9, 1.0)
        d = self.discretization
        out, vm_field = self._physics(self.density_model(rho), {}, gradients)
        keep = 1.0 if d.incl_fill_el is None else 1.0 - d.incl_fill_el
        dscale = keep * (1.0 - d.emin) * d.penal * rho ** (d.penal - 1.0)

        def chain(g):
            if not gradients:
                return np.zeros(0)
            total = np.zeros_like(rho)
            if "vol" in g:
                total += g["vol"] * keep
            if "scale" in g:
                total += g["scale"][:, 0] * dscale
            if "ws" in g:
                total += g["ws"][:, 0] * keep
            return total
        return self._evaluation(out, vm_field, chain, {}, [], "density")

    def run_sdf(self, phi, geometry, gradients=True, hold_weights=False) -> Evaluation:
        d = self.discretization
        phi = np.asarray(phi, float)
        model, (da_dphi, dws_dphi) = self.sdf_model(phi)
        out, vm_field = self._physics(model, {}, gradients, geometry=geometry)
        Ne, Q = model.scale.shape

        def chain(g):     # (2) of the design note: fields -> phi at each sample
            if not gradients:
                return np.zeros(0)
            total = np.zeros((Ne, Q))
            if "vol" in g:
                total += g["vol"][:, None] / Q * da_dphi.reshape(Ne, Q)
            if "scale" in g:
                total += g["scale"] * (1.0 - d.emin) * da_dphi.reshape(Ne, Q)
            if "ws" in g and not hold_weights:
                total += g["ws"] * dws_dphi.reshape(Ne, Q)
            return total.ravel()
        return self._evaluation(out, vm_field, chain, {}, [], "sdf")


# ---------------------------------------------------------------------------
# Response implementations
# ---------------------------------------------------------------------------

@NumpyBackend.implements(Mass)
def _mass(an, r):
    d = an.discretization
    w = d.grid.h ** 3 * d.material.density * 1e-9 * an.sym_factor
    return np.sum(an.model.vol) * w, {"vol": np.full(an.model.vol.shape, w)}, None


@NumpyBackend.implements(Volume)
def _volume(an, r):
    w = an.discretization.grid.h ** 3 * an.sym_factor
    return np.sum(an.model.vol) * w, {"vol": np.full(an.model.vol.shape, w)}, None


@NumpyBackend.implements(Compliance)
def _compliance(an, r):
    """Sum over the response's load cases of F_c . u_c (theory (7.2))."""
    fem, k = an.fem, an.discretization.response_cases(r)
    u = fem.u[k]
    value = sum(fem.F[c] @ fem.u[c] for c in k)
    return value * an.sym_factor, {"scale": -fem.contract(u, u) * an.sym_factor}, None


@NumpyBackend.implements(Displacement)
def _displacement(an, r):
    fem, d = an.fem, an.discretization
    u = fem.u[d.response_cases(r)[0]]
    l = d.mean_displacement_vector(r.region, r.direction, r.point)
    return l @ u, {"scale": an.adjoint_term(l, u)}, None


@NumpyBackend.implements(ReactionForce)
@NumpyBackend.implements(ReactionMoment)
def _reaction(an, r):
    """R = l . (F - K u) + offset on the held and spring DOFs (theory
    (7.5)), K without the springs.  The springs do not depend on the design,
    so with K_ff lam = -(K l)_f (K_ff with them),
    dR/ds = -l . (dK/ds) u - lam . (dK/ds) u (7.5a)."""
    fem, d = an.fem, an.discretization
    c = d.response_cases(r)[0]
    u = fem.u[c]
    l = d.reaction_vector(r.region, r.direction, getattr(r, "about", None))
    value = l @ (fem.F[c] - fem.apply(u)) + r.offset
    return value, {"scale": an.adjoint_term(-fem.apply(l), u, explicit=-fem.contract(l, u))}, None


@NumpyBackend.implements(MaxVonMises)
@NumpyBackend.implements(MaxFailureIndex)
def _max_stress(an, r):
    """P-norm of relaxed samples of the response's stress measure, over the
    samples of every load case it reads (theory (8.3), (7.4a))."""
    fem, m, P, q = an.fem, an.model, r.P, r.relax
    k = an.discretization.response_cases(r)
    measure = an.stress_measures[r.label]
    keep = an.discretization.stress_mask(r.ignore_near_bcs, r.within)[:, None]
    scale = an.stress_scales[r.label]
    vm, ws, sig = an.measures[r.label][k], m.ws, an.sig[k]         # (c, Ne, S), sig (c, Ne, S, 6)
    s = keep * ws ** q * vm                                        # (c, Ne, S) samples
    smax = s.max()
    ratio = s / smax
    A = np.sum(ratio ** P)
    S = scale * smax * A ** (1.0 / P)
    w = scale * A ** (1.0 / P - 1.0) * ratio ** (P - 1.0)         # dS/ds (0 where ignored)
    dws = (w * keep * q * ws ** (q - 1.0) * vm).sum(axis=0)        # ws is shared by the cases
    if measure.m is None:   # sqrt(s^T M s): d/ds = M s / value
        coef = w * keep * ws ** q / vm                             # dS/dvm / vm
        dvm = sig @ measure.M                                      # (c, Ne, S, 6)
    else:                   # with a linear term (Tsai-Wu): theory (8.4a)
        coef = w * keep * ws ** q                                  # dS/dvm
        dvm = measure.gradient(sig)
    dSdu = np.stack([np.bincount(fem.edof.ravel(),
                                 np.einsum("es,esa,sai->ei", coef[c], dvm[c], m.DB,
                                           optimize=True).ravel(), minlength=fem.ndof)
                     for c in range(len(k))])                      # (c, ndof)
    return S, {"ws": dws, "scale": an.adjoint_term(dSdu, fem.u[k])}, smax
