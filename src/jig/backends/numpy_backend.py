"""The built-in analysis backend: NumPy, SciPy and compiled loops
(``kernels.py``), no optional dependencies.

Gradients come from two hand-written pieces chained together:

* geometry -> material fields: forward-mode dual numbers (``ad.py``) give
  the derivatives of the finite-cell fields with respect to the design
  parameters, cost O(params x sub-cell points);
* material fields -> response: each response returns its partials with
  respect to the fields and to the physics' states (displacements,
  temperatures).  Once every response has run, the physics carry the state
  partials back to the fields, last physics first (``PhysicsSolver.vjp``):
  all the adjoint right-hand sides of one physics go to the solver in one
  call.
  Without gradients no adjoint is solved.

A model run produces per-element material fields (``physics.base.Model``):

``fill``  (Ne, Q)   how full of material each sub-cell is;
``vol``   (Ne,)     material volume fraction: mass and volume;
``scale`` (Ne, Q)   weights on the stiffness basis: the stiffness;
``ws``    (Ne, S)   inside-ness of each stress sample point: stress.

A response is computed by its own ``evaluate`` or by a function registered
with ``@NumpyBackend.implements(ResponseType)``, which gets this analysis
instead of a ``ResponseView``.  Both return
``(value, {field or state: partial}, peak or None)``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .. import ad, kernels
from ..bodies import BodyResponse
from ..contact import ContactForce, ContactPressure
from ..errors import ModelError, SolverError
from ..expr import EvalContext
from ..joints import JointResponse
from ..ops import NUMPY_OPS, in_blocks
from ..physics.base import INPUTS, Model, ResponseView, add_states, prepare_physics
from ..physics.discretize import Discretization
from ..physics.contact import FLOOR
from ..physics.elasticity import ElasticitySolver, state_of
from ..physics.fem import VON_MISES
from ..physics.voxel_buckling import VoxelBuckling
from ..responses import (BucklingIndex, Compliance, Displacement, Mass, MaxFailureIndex, MaxVonMises,
                         ReactionForce, ReactionMoment, StressResponse, Volume)
from ..threads import serial_blas
from .base import Analysis, AnalysisBackend, Evaluation, register_analysis

# fn(analysis, response) -> (value, {field: gradient}, peak or None)
ResponseImpl = Callable[["NumpyAnalysis", object], tuple]


#: An element all of whose stress samples weigh less than this holds no
#: material: a shape's analysis leaves it out.
NO_MATERIAL = 1e-3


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
        self.gradients = True           # whether the run at hand needs any: responses may skip their partials
        self._buckling, self.buckling_unchecked = None, {}
        self.solvers = prepare_physics(disc)
        # jig's elasticity, whose stresses the stress responses share, if the
        # study has it.
        self.elastic = next((s for s in self.solvers if isinstance(s, ElasticitySolver)), None)
        #: The study's other elastic bodies: only their responses are read here.
        self.mates = {}
        for name, d in disc.mates.items():
            self.mates[name] = mate = NumpyAnalysis(backend, d.study, d)
            mate.model = mate.shape_model({}, [])[0]

    def _read_bodies(self) -> None:
        """Hand the other bodies the displacements just solved for."""
        for (name, mate), fem in zip(self.mates.items(), self.elastic.touching.joined.fems if self.mates else ()):
            mate.states = {"displacement": self.states[state_of(name)]}
            mate.gradients = self.gradients
            own = mate.elastic.fems["shape"]
            own.u, own.scale = mate.states["displacement"], fem.scale
            mate._stresses()
            mate.peaks = None

    # Exposed for response implementations.
    @property
    def sym_factor(self):
        return self.discretization.sym_factor

    def state_rows(self, state: str, cases: list[int], rows: np.ndarray) -> np.ndarray:
        """A partial with respect to a state, (C, n), from its rows for the
        load cases a response reads; the other cases' are zero."""
        out = np.zeros(self.states[state].shape)
        out[cases] = rows
        return out

    def _pull_back(self, out: dict) -> dict:
        """Carry every response's state partials back to the material fields,
        last physics first (theory §7.8)."""
        partials = {lab: dict(g) for lab, (_, g, _) in out.items()}
        for solver in reversed(self.solvers):
            names = solver.shapes()
            labels = [lab for lab, g in partials.items() if any(n in g for n in names)]
            if not labels:
                continue
            # Every physics that provides an input gets the same partial of it.
            take = {n: dict.get if n in INPUTS else dict.pop for n in names}
            grads = {n: np.stack([take[n](partials[lab], n) if n in partials[lab] else np.zeros(shape)
                                  for lab in labels]) for n, shape in names.items()}
            for name, g in solver.vjp(self.model, self.states, grads).items():
                for lab, row in zip(labels, g):
                    have = partials[lab].get(name)
                    partials[lab][name] = row if have is None else have + row
        return {lab: (v, {n: g for n, g in partials[lab].items() if n not in INPUTS}, p)
                for lab, (v, _, p) in out.items()}

    # -- material models ----------------------------------------------------------
    def shape_model(self, values: dict, design: list[str]):
        """Finite-cell fields of the geometry at ``values`` and their
        derivatives with respect to ``design`` (P leading axis), or None."""
        d = self.discretization
        Ne, Q, P = d.grid.n_elements, d.xi_sub.shape[0], len(design)
        pts = d.sub_points
        ctx = EvalContext(values, design, NUMPY_OPS)
        phi = in_blocks(lambda p: self.study.geometry.sdf(ctx, p), [pts[:, i] for i in range(3)])
        d.remember_sdf(self.study.geometry, values, phi.v)
        model, (da_dphi_part, dws_dphi_part) = self.sdf_model(phi.v)
        if not P:
            return model, None
        dphi = ad.stack_grad(phi, P)              # (P, Ne*Q)
        da = (dphi * da_dphi_part).reshape(P, Ne, Q)
        dws = (dphi * dws_dphi_part).reshape(P, Ne, Q)
        return model, {"vol": da.mean(2), "scale": (1.0 - d.emin) * da, "ws": dws, "fill": da}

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
        scale = d.emin + (1.0 - d.emin) * a
        # Elements that neither hold material nor have their stress sampled
        # leave the system (theory §5.4).
        gone = np.repeat(ws.reshape(Ne, Q).max(1) <= NO_MATERIAL, Q)
        if d.incl_fill is not None:
            scale = scale + (d.incl_fill * d.incl_scale).ravel()
            gone &= np.repeat(d.incl_fill.max(1) == 0, Q)
        ws = np.where(gone, 1e-9, np.maximum(ws, 1e-9))
        dws_dphi, scale = np.where(gone, 0.0, dws_dphi), np.where(gone, 0.0, scale)
        a = a.reshape(Ne, Q)
        model = Model(a.mean(1), scale.reshape(Ne, Q), ws.reshape(Ne, Q), d.DB_sub, "shape", a)
        return model, (da_dphi, dws_dphi)

    def density_model(self, rho: np.ndarray) -> Model:
        d = self.discretization
        scale = d.emin + (1.0 - d.emin) * rho ** d.penal
        if d.incl_fill_el is None:
            return Model(rho, scale[:, None], rho[:, None], d.DB_el, "density", rho[:, None])
        keep = 1.0 - d.incl_fill_el                     # theory (6.3): the inclusions' share
        scale = keep * scale + d.incl_fill_el * d.incl_scale_el
        vol = rho * keep
        return Model(vol, scale[:, None], np.maximum(vol, 1e-9)[:, None], d.DB_el, "density",
                     rho[:, None])

    # -- solve and respond ----------------------------------------------------------
    def _physics(self, model: Model, values: dict, gradients: bool = True, geometry=None):
        """Solve every physics for every load case, then every response's
        value, field gradients (if ``gradients``) and peak.  ``geometry``
        (default: the study's) is the shape whose surface the peaks are
        recovered on."""
        geometry = self.study.geometry if geometry is None else geometry
        self.model, self.gradients = model, gradients
        self.rho = model.vol
        self.states = {}
        for solver in self.solvers:
            add_states(self.states, solver.solve(model, self.states))
        if self.elastic is not None:
            self._stresses()
        self._read_bodies()
        out = {}
        for r in self.study.responses():
            how = self.backend.implementation(type(r))
            if how == "evaluate":
                out[r.label] = r.evaluate(ResponseView(self.discretization, model, self.states,
                                                       self.stress_scales.get(r.label, 1.0)))
            else:
                out[r.label] = how(self, r)
        if gradients:
            out = self._pull_back(out)
        fields = {"rho": model.vol}
        if self.elastic is not None:
            u = self.states["displacement"]
            if model.kind == "shape":
                vm_cases = self.discretization.surface_von_mises(geometry, values, u, model.vol,
                                                                 self.thermal)     # (C, Ne)
                peaks, stress = self._surface_peaks(geometry, values, u, model.vol, vm_cases,
                                                    self.thermal, self.states.get("temperature"))
                out = {lab: (v, g, peaks.get(lab, p)) for lab, (v, g, p) in out.items()}
            else:
                stress = {"von_mises": self.vm[:, :, 0].max(axis=0)}
                if self.index_label is not None:
                    stress["failure_index"] = self.measures[self.index_label][:, :, 0].max(axis=0)
            fields.update(stress)
        for solver in self.solvers:
            fields.update(solver.element_fields(self.states))
        return out, fields

    def _stresses(self):
        """Stress at the samples, (C, Ne, S, 6), and each stress response's
        measure of it, (C, Ne, S)."""
        model, u = self.model, self.states["displacement"]
        self.fem = fem = self.elastic.fems[model.kind]
        sig = np.stack([np.einsum("ei,sai->esa", uc[fem.edof], model.DB) for uc in u])
        expansion, self.thermal = self.elastic.expansion, None
        if expansion is not None:
            T = self.states["temperature"]
            self.thermal = expansion.rise(T), expansion.D_alpha
            sig = sig - expansion.stress(model.kind, T)
        self.sig = sig
        self.vm = VON_MISES.value(sig)
        self.measures = {label: self.vm if m is VON_MISES else m.value(sig)
                         for label, m in self.stress_measures.items()}
        # Strength falls with temperature: the index is over what is left of it.
        self.left = {}
        for label, hot in self.hot_strength.items():
            T = self.discretization.at_samples(model.kind, self.states["temperature"])
            self.left[label] = hot.strength_factor(T), hot.strength_slope(T)
            self.measures[label] = self.measures[label] / self.left[label][0]

    def _evaluation(self, out, fields, chain, vals, design, wrt) -> Evaluation:
        res, grads, peaks = {}, {}, {}
        for label, (v, g, peak) in out.items():
            res[label] = float(v)
            grads[label] = chain(g)
            if peak is not None:
                peaks[label] = float(peak)
        self.discretization.record_inputs(self.states)
        return Evaluation(vals, design, res, grads, peaks, fields, self.discretization, "numpy", wrt,
                          self.states, self._shape_warnings(wrt, vals) + self.discretization.warnings
                          + [w for s in self.solvers for w in s.warnings(self.states)]
                          + self._strength_warnings(self.states, fields["rho"]))

    @serial_blas()
    def run(self, values=None, gradients=True) -> Evaluation:
        vals = self._values(values)
        design = [p.name for p in self.study.design_params()] if gradients else []
        model, dmodel = self.shape_model(vals, design)
        out, fields = self._physics(model, vals, bool(design))

        def chain(g):
            if dmodel is None:
                return np.zeros(0)
            total = np.zeros(len(design))
            for k, gk in g.items():
                total += np.tensordot(dmodel[k], gk, axes=gk.ndim)
            return total
        return self._evaluation(out, fields, chain, vals, design, "params")

    def amount(self, rho, response) -> float:
        self.model = self.density_model(rho)
        return float(self.backend.implementation(type(response))(self, response)[0])

    @serial_blas()
    def run_density(self, rho, gradients=True) -> Evaluation:
        rho = np.clip(np.asarray(rho, float), 1e-9, 1.0)
        d = self.discretization
        out, fields = self._physics(self.density_model(rho), {}, gradients)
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
            if "fill" in g:
                total += g["fill"][:, 0]
            if "ws" in g:
                total += g["ws"][:, 0] * keep
            return total
        return self._evaluation(out, fields, chain, {}, [], "density")

    @serial_blas()
    def run_sdf(self, phi, geometry, gradients=True, hold_weights=False) -> Evaluation:
        d = self.discretization
        phi = np.asarray(phi, float)
        model, (da_dphi, dws_dphi) = self.sdf_model(phi)
        d.remember_sdf(geometry, {}, phi)
        out, fields = self._physics(model, {}, gradients, geometry=geometry)
        Ne, Q = model.scale.shape

        def chain(g):     # (2) of the design note: fields -> phi at each sample
            if not gradients:
                return np.zeros(0)
            total = np.zeros((Ne, Q))
            if "vol" in g:
                total += g["vol"][:, None] / Q * da_dphi.reshape(Ne, Q)
            if "scale" in g:
                total += g["scale"] * (1.0 - d.emin) * da_dphi.reshape(Ne, Q)
            if "fill" in g:
                total += g["fill"] * da_dphi.reshape(Ne, Q)
            if "ws" in g and not hold_weights:
                total += g["ws"] * dws_dphi.reshape(Ne, Q)
            return total.ravel()
        return self._evaluation(out, fields, chain, {}, [], "sdf")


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


@NumpyBackend.implements(BodyResponse)
def _of_body(an, r):
    """The response of another body: its shape is given, so only what it
    owes to that body's displacements has a partial."""
    if r.body not in an.mates:
        raise ModelError(f"{r.label}: the study has no body {r.body!r}; it has {list(an.mates)}")
    mate, inner = an.mates[r.body], r.response
    scale = an.stress_scales.get(r.label, 1.0)
    how = an.backend.implementation(type(inner))
    if how == "evaluate":
        value, grads, peak = inner.evaluate(ResponseView(mate.discretization, mate.model, mate.states, scale))
    else:
        if inner.label in mate.stress_scales:
            mate.stress_scales[inner.label] = scale
        value, grads, peak = how(mate, inner)
    if isinstance(inner, StressResponse):
        if mate.peaks is None:
            geometry, u, fill = mate.study.geometry, mate.states["displacement"], mate.model.vol
            mate.peaks = mate._surface_peaks(geometry, {}, u, fill, mate.discretization.surface_von_mises(
                geometry, {}, u, fill))[0]
        peak = mate.peaks[inner.label]
    return value, {state_of(r.body): grads["displacement"]} if "displacement" in grads else {}, peak


@NumpyBackend.implements(Compliance)
def _compliance(an, r):
    """Sum over the response's load cases of F_c . u_c (theory (7.2)), the
    work of the applied loads, the surface's pressures included.  Thermal
    strain adds to u but is not work of theirs, so with it u is no longer its
    own adjoint; nor is it where the loads follow the shape, or something
    touches or was tightened."""
    fem, k = an.fem, an.discretization.response_cases(r)
    u, F = fem.u[k], an.elastic.external(an.states)
    value = sum(F[c] @ fem.u[c] for c in k)
    if an.elastic.expansion is not None or "force_input" in an.states or an.elastic.touching:
        grads = {"displacement": an.state_rows("displacement", k, F[k] * an.sym_factor)}
        if "force_input" in an.states:
            grads["force_input"] = an.state_rows("force_input", k, u * an.sym_factor)
        for name, mate in an.mates.items():
            theirs = mate.discretization.F
            value += sum(theirs[c] @ mate.states["displacement"][c] for c in k)
            grads[state_of(name)] = an.state_rows(state_of(name), k, theirs[k] * an.sym_factor)
        return value * an.sym_factor, grads, None
    if not an.gradients:
        return value * an.sym_factor, {}, None
    return value * an.sym_factor, {"scale": -fem.contract(u, u) * an.sym_factor}, None


@NumpyBackend.implements(BucklingIndex)
def _buckling(an, r):
    """The largest eigenvalue ``mu`` of a case, and its partials (theory
    §11.4), which leave out the temperature's part in the stress."""
    if an.model.kind != "shape" or an.mates:
        return np.nan, {}, None
    c, d = an.discretization.response_cases(r)[0], an.discretization
    if an._buckling is None:
        an._buckling = VoxelBuckling(d)
    brace, touching = None, an.elastic.touching
    if touching is not None:                 # what a small move meets now
        path, pts, problem = touching.paths["shape"][c], d.contact, touching.problem
        still = pts.symmetric(pts.law(path.u, path.old)[1])
        brace = problem.springs.k + FLOOR * problem.all, pts.blocks(still)
    scale, sig = an.model.scale, an.sig[c]
    try:
        mu, mode, fem = an._buckling.solve(scale, sig, brace)
    except SolverError as e:
        an.buckling_unchecked[r.case] = str(e)
        return np.nan, {}, None
    if not an.gradients or not mu:
        return mu, {}, None
    dscale, du = an._buckling.partials(mu, mode, fem, scale, sig)
    return mu, {"scale": dscale, "displacement": an.state_rows("displacement", [c], du)}, None


@NumpyBackend.implements(Displacement)
def _displacement(an, r):
    fem, d = an.fem, an.discretization
    c = d.response_cases(r)
    l = d.mean_displacement_vector(r.region, r.direction, r.point)
    return l @ fem.u[c[0]], {"displacement": an.state_rows("displacement", c, l)}, None


@NumpyBackend.implements(ReactionForce)
@NumpyBackend.implements(ReactionMoment)
def _reaction(an, r):
    """R = l . (F - K u) + offset on the held and spring DOFs (theory
    (7.5)), K without the springs.  The springs do not depend on the design,
    so with K_ff lam = -(K l)_f (K_ff with them),
    dR/ds = -l . (dK/ds) u - lam . (dK/ds) u (7.5a)."""
    l = _reaction_vector(an, r)
    c = an.discretization.response_cases(r)[0]
    residual, partials = _support_forces(an, c)
    return l @ residual + r.offset, partials(l), None


def _reaction_vector(an, r):
    return an.discretization.reaction_vector(r.region, r.direction, getattr(r, "about", None))


def _support_forces(an, c):
    """F - K u of load case ``c``, and the function that gives the partials of
    l . (F - K u).  With thermal strain F includes its load f_th, whose own
    partials are explicit ones."""
    fem, expansion, u = an.fem, an.elastic.expansion, an.fem.u[c]
    F = an.elastic.external(an.states)[c]
    if expansion is not None:
        kind, T = an.model.kind, an.states["temperature"][[c]]
        F = F + expansion.load(kind, an.model.scale, T)[0]

    def partials(l):
        if not an.gradients:
            return {}
        grads = {"scale": -fem.contract(l, u)}
        if "force_input" in an.states:
            grads["force_input"] = an.state_rows("force_input", [c], l)
        if expansion is not None:
            ds, dT = expansion.load_vjp(kind, an.model.scale, T, l[None])
            grads["scale"] = grads["scale"] + ds
            grads["temperature"] = an.state_rows("temperature", [c], dT)
        grads["displacement"] = an.state_rows("displacement", [c], -fem.apply(l))
        return grads
    return F - fem.apply(u), partials


@NumpyBackend.implements(ContactForce)
@NumpyBackend.implements(ContactPressure)
def _contact(an, r):
    """The pressures of one contact in one load case: their integral, or the
    highest (whose partials are those of the point it is at)."""
    d, touching = an.discretization, an.elastic.touching
    names, c = [k.name for k in an.study.contacts], d.response_cases(r)[0]
    here = d.contact.which == r.index(names)
    if isinstance(r, ContactForce):
        weight = d.contact.area * here * an.sym_factor
    else:
        p = touching.paths[an.model.kind][c].found.pressure * (d.contact.area > 0)
        weight = np.zeros(len(p))
        weight[np.argmax(np.where(here, p, -1.0))] = 1.0
    value, by_u, by_point = touching.pressure(an.model, c, weight)
    states = ["displacement", *map(state_of, an.mates)]
    grads = {s: an.state_rows(s, [c], g) for s, g in zip(states, touching.split(by_u))}
    if isinstance(r, ContactForce) and an.model.kind == "shape":
        fill, own = np.zeros(an.model.fill.shape), touching.of_part
        np.add.at(fill.reshape(-1), d.contact.cell[own], (touching.bare * by_point * here * an.sym_factor)[own])
        grads["fill"] = fill
    return value, grads, None


@NumpyBackend.implements(JointResponse)
def _joint(an, r):
    """A function of reactions (theory §9.1): its partials are those of one
    reaction, weighted by the function's derivatives."""
    reactions = r.reactions()
    of = np.array([an.discretization.response_cases(q)[0] for q in reactions])
    ls = np.stack([_reaction_vector(an, q) for q in reactions])
    forces = {c: _support_forces(an, c) for c in np.unique(of)}
    value, weights = r.combine(np.array([l @ forces[c][0] for l, c in zip(ls, of)]))
    total = {}
    for c, (_, partials) in forces.items():
        for k, g in partials(weights[of == c] @ ls[of == c]).items():
            total[k] = total[k] + g if k in total else g
    return value, total, None


@NumpyBackend.implements(MaxVonMises)
@NumpyBackend.implements(MaxFailureIndex)
def _max_stress(an, r):
    """P-norm of relaxed samples of the response's stress measure, over the
    samples of every load case it reads (theory (8.3), (7.4a))."""
    fem, m, P, q = an.fem, an.model, r.P, r.relax
    k = an.discretization.response_cases(r)
    measure = an.stress_measures[r.label]
    keep = an.discretization.stress_mask(r.ignore_near_bcs, r.within)
    # Only the elements it reads: ``generate``'s regional responses read few.
    on = np.flatnonzero(keep)
    on = on if on.size else np.arange(len(keep))
    keep, edof = keep[on, None], fem.edof[on]
    scale = an.stress_scales[r.label]
    # Below, Ne counts the elements in ``on``.
    vm, ws = an.measures[r.label][np.ix_(k, on)], m.ws[on]         # (c, Ne, S)
    sig = an.sig[np.ix_(k, on)]                                    # (c, Ne, S, 6)

    def everywhere(x, axis):
        out = np.zeros(x.shape[:axis] + (len(m.ws),) + x.shape[axis + 1:])
        out[(slice(None),) * axis + (on,)] = x
        return out
    s = keep * ws ** q * vm                                        # (c, Ne, S) samples
    smax = s.max()
    ratio = s / smax
    A = np.sum(ratio ** P)
    S = scale * smax * A ** (1.0 / P)
    if not an.gradients:
        return S, {}, smax
    w = scale * A ** (1.0 / P - 1.0) * ratio ** (P - 1.0)         # dS/ds (0 where ignored)
    dws = (w * keep * q * ws ** (q - 1.0) * vm).sum(axis=0)        # ws is shared by the cases
    left = an.left.get(r.label)                                    # (strength left, its slope)
    if left is not None:                                           # value = measure / left(T)
        left = left[0][np.ix_(k, on)], left[1][np.ix_(k, on)]
        dS_dT = -w * keep * ws ** q * vm * left[1] / left[0]
        w, vm = w / left[0], vm * left[0]
    if measure.m is None:   # sqrt(s^T M s): d/ds = M s / value
        coef = w * keep * ws ** q / vm                             # dS/dvm / vm
        dvm = sig @ measure.M                                      # (c, Ne, S, 6)
    else:                   # with a linear term (Tsai-Wu): theory (8.4a)
        coef = w * keep * ws ** q                                  # dS/dvm
        dvm = measure.gradient(sig)
    dSdu = np.stack([kernels.stress_to_nodes(coef[c], dvm[c], m.DB, edof, fem.ndof)
                     for c in range(len(k))])                      # (c, ndof)
    grads = {"ws": everywhere(dws, 0), "displacement": an.state_rows("displacement", k, dSdu)}
    if an.elastic.expansion is not None:     # sigma = D B u - D alpha (T - T_0)
        ex = an.elastic.expansion
        dSdrise = -np.einsum("ces,cesa,a,sn->cen", coef, dvm, ex.D_alpha, ex.N[m.kind], optimize=True)
        grads["temperature"] = an.state_rows("temperature", k, ex.to_nodes(everywhere(dSdrise, 1)))
    if left is not None:
        more = an.state_rows("temperature", k, an.discretization.from_samples(m.kind, everywhere(dS_dT, 1)))
        grads["temperature"] = grads.get("temperature", 0.0) + more
    return S, grads, smax
