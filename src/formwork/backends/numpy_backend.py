"""The built-in analysis backend: NumPy + SciPy, no optional dependencies.

Gradients come from two hand-written pieces chained together:

* geometry -> density: forward-mode dual numbers (``ad.py``) give
  d(rho)/d(theta), cost O(params x elements);
* density -> response: one adjoint solve per response, reusing the forward
  LU factorization (SuperLU).

Each response type has a small implementation function registered with
``@NumpyBackend.implements(ResponseType)``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .. import ad
from ..expr import EvalContext
from ..ops import NUMPY_OPS
from ..physics.discretize import Discretization
from ..physics.fem import _V, LinearElastic
from ..responses import Compliance, Displacement, Mass, MaxVonMises, Volume
from .base import Analysis, AnalysisBackend, Evaluation, register_analysis

# fn(analysis, response) -> (value, d value / d rho, peak or None)
ResponseImpl = Callable[["NumpyAnalysis", object], tuple]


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
        self.fem = LinearElastic(disc.grid, disc.material.E, disc.material.nu,
                                 disc.penal, disc.emin)
        self.fem.set_bcs(disc.fixed, disc.F)

    # Exposed for response implementations.
    @property
    def sym_factor(self):
        return self.discretization.sym_factor

    def density(self, values: dict, design: list[str]):
        """SDF at element centres -> density and d(density)/d(theta)."""
        c = self.discretization.centers
        ctx = EvalContext(values, design, NUMPY_OPS)
        phi = self.study.geometry.sdf(ctx, tuple(ad.Dual(c[:, i]) for i in range(3)))
        w = self.discretization.projection_width
        t = np.tanh(phi.v / w)
        rho = 0.5 * (1.0 - t)
        drho_dphi = -0.5 * (1.0 - t * t) / w
        dphi = ad.stack_grad(phi, len(design))
        return np.clip(rho, 1e-9, 1.0), dphi * drho_dphi[None, :]

    def _physics(self, rho, drho, vals, design, wrt) -> Evaluation:
        """Solve at density ``rho``; chain response sensitivities through
        ``drho`` (d rho / d theta), or return them per element if None."""
        self.rho = rho
        self.fem.solve(rho)
        res, grads, peaks = {}, {}, {}
        for r in self.study.responses():
            v, dv, peak = self.backend._impls[type(r)](self, r)
            res[r.label] = float(v)
            grads[r.label] = dv if drho is None else drho @ dv
            if peak is not None:
                peaks[r.label] = float(peak)
        fields = {"rho": rho, "von_mises": self.fem.von_mises()}
        return Evaluation(vals, design, res, grads, peaks, fields, self.discretization, "numpy", wrt)

    def run(self, values=None, gradients=True) -> Evaluation:
        vals = self._values(values)
        design = [p.name for p in self.study.design_params()] if gradients else []
        rho, drho = self.density(vals, design)
        return self._physics(rho, drho, vals, design, "params")

    def run_density(self, rho, gradients=True) -> Evaluation:
        rho = np.clip(np.asarray(rho, float), 1e-9, 1.0)
        ev = self._physics(rho, None, {}, [], "density")
        if not gradients:
            ev.gradients = {k: np.zeros(0) for k in ev.gradients}
        return ev


# ---------------------------------------------------------------------------
# Response implementations
# ---------------------------------------------------------------------------

@NumpyBackend.implements(Mass)
def _mass(an, r):
    w = an.discretization.grid.h ** 3 * an.discretization.material.density * 1e-9 * an.sym_factor
    return np.sum(an.rho) * w, np.full(an.rho.shape, w), None


@NumpyBackend.implements(Volume)
def _volume(an, r):
    w = an.discretization.grid.h ** 3 * an.sym_factor
    return np.sum(an.rho) * w, np.full(an.rho.shape, w), None


@NumpyBackend.implements(Compliance)
def _compliance(an, r):
    fem = an.fem
    return fem.F @ fem.u * an.sym_factor, -fem.dK_contract(fem.u, fem.u) * an.sym_factor, None


@NumpyBackend.implements(Displacement)
def _displacement(an, r):
    fem = an.fem
    l = an.discretization.mean_displacement_vector(r.region, r.direction)
    lam = fem.adjoint(l)
    return l @ fem.u, -fem.dK_contract(lam, fem.u), None


@NumpyBackend.implements(MaxVonMises)
def _max_von_mises(an, r):
    fem, rho, P, q = an.fem, an.rho, r.P, r.relax
    vm = fem.von_mises()
    s = rho ** q * vm
    smax = s.max()
    ratio = s / smax
    A = np.sum(ratio ** P)
    S = r.scale * smax * A ** (1.0 / P)
    w = r.scale * A ** (1.0 / P - 1.0) * ratio ** (P - 1.0)      # dS/ds_e
    ds_drho = q * rho ** (q - 1.0) * vm
    sig = fem.element_stress()                                     # (Ne, 6)
    dvm_due = ((sig @ _V) / vm[:, None]) @ (fem.D0 @ fem.B0)      # (Ne, 24)
    g_e = (w * rho ** q)[:, None] * dvm_due
    dSdu = np.bincount(fem.edof.ravel(), g_e.ravel(), minlength=fem.ndof)
    lam = fem.adjoint(dSdu)
    return S, w * ds_drho - fem.dK_contract(lam, fem.u), smax
