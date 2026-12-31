"""Linear elasticity, with thermal expansion when the study has a temperature.

``Elasticity`` provides ``displacement`` (C, 3 Nn).  It uses ``temperature``
(C, Nn) and adds ``force_input`` (C, 3 Nn), N, to its loads, if another
physics provides them.  It implements the interface of
``physics/base.py``; the supports, loads and stiffness basis it works on are
the ``Discretization``'s, and its linear algebra is ``fem.LinearElastic``.

**Thermal expansion** (theory manual §7.6).  The strain that makes stress is
the total strain less ``alpha (T - T_0)``, with ``T`` the trilinear
temperature inside the element.  It adds a load ``f_th`` that scales with
the stiffness, so it depends on the design, and a stress
``-D alpha (T - T_0)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..errors import ModelError
from .base import Physics, PhysicsSolver
from .fem import LinearElastic, shape_functions, strain_matrix, subcell_points
from .contact import Ties
from .joined import Joined


@dataclass(eq=False)
class Elasticity(Physics):
    """Small-strain linear elasticity.  A study has it whenever it has
    supports or loads; put one on ``Study.physics`` to set
    ``stress_free_temperature`` (deg C), the temperature at which the part
    has no thermal strain."""

    provides: ClassVar[tuple] = ("displacement",)
    uses: ClassVar[tuple] = ("temperature", "force_input")

    stress_free_temperature: float = 20.0

    def accepts(self, condition):
        return False          # supports and loads are on the study itself

    def prepare(self, disc):
        return ElasticitySolver(self, disc)

    def prepare_body_fitted(self, mesh_model):
        from ..body_fitted import TetElasticity
        return TetElasticity(self, mesh_model)


class ElasticitySolver(PhysicsSolver):
    def __init__(self, physics: Elasticity, disc):
        self.physics, self.disc = physics, disc
        self.fems = {
            "shape": LinearElastic(disc.grid, disc.E0, disc.D_hat, 1.0, disc.emin,
                                   basis=disc.K_sub),
            "density": LinearElastic(disc.grid, disc.E0, disc.D_hat, disc.penal, disc.emin,
                                     basis=disc.K_el),
        }
        for fem in self.fems.values():
            fem.set_bcs(disc.fixed, disc.F, disc.springs)
        self.touching = Touching(self, disc) if disc.contact is not None else None
        self.expansion = thermal_expansion(physics, disc)

    def shapes(self):
        return {"displacement": self.disc.F.shape} | {
            state_of(n): d.F.shape for n, d in self.disc.mates.items()}

    def solve(self, model, states):
        fem = self.fems[model.kind]
        F = self.external(states)
        self._keep_loaded(model, F)
        if self.expansion is not None:
            F = F + self.expansion.load(model.kind, model.scale, states["temperature"])
        if self.touching is not None:
            fem.u, *theirs = self.touching.solve(fem, model, F)
            return {"displacement": fem.u} | dict(zip(map(state_of, self.disc.mates), theirs))
        fem.factorize(model.scale)
        fem.u = fem.solve_rhs(F)
        return {"displacement": fem.u}

    def _keep_loaded(self, model, F) -> None:
        """Keep the void in the system where something pulls on it, so that a
        load that acts on nothing shows as a huge displacement, and does not
        vanish.  (``Discretization.unsupported_loads`` reports it.)"""
        out = ~model.scale.any(1)
        if not out.any():
            return
        d, touched = self.disc, np.zeros(self.disc.ndof, bool)
        touched[d.edof[~out]] = True
        pulled = F.any(0) | d.preload.any(0)
        if d.springs is not None:
            pulled = pulled | (d.springs > 0)
        lost = pulled & ~touched
        lost[d.fixed] = False
        if lost.any():
            model.scale[out & lost[d.edof].any(1)] = d.emin

    def external(self, states) -> np.ndarray:
        """The loads of the study and of other physics, (C, ndof)."""
        more = states.get("force_input")
        return self.disc.F if more is None else self.disc.F + more

    def vjp(self, model, states, grads):
        """One solver call for every response and case that needs an adjoint
        (theory (7.4a)), then a contraction per response."""
        fem, g = self.fems[model.kind], np.concatenate([grads[s] for s in self.shapes()], 2)
        u = states["displacement"]
        r_of, c_of = np.nonzero(g.any(axis=2))
        dscale = np.zeros((len(g),) + model.scale.shape)
        out = {"scale": dscale}
        if self.expansion is not None:
            out["temperature"] = np.zeros((len(g),) + states["temperature"].shape)
        if "force_input" in states:
            out["force_input"] = np.zeros(g.shape)
        if not len(r_of):
            return out
        if self.touching is not None:
            lam, more = self.touching.vjp(fem, model, r_of, c_of, g)    # the part's unknowns only
            dscale += more["scale"]
            out["fill"] = more["fill"]
        else:
            lam = fem.solve_rhs(g[r_of, c_of])
        if "force_input" in out:
            out["force_input"][r_of, c_of] = lam
        for r in np.unique(r_of):
            rows = r_of == r
            c = c_of[rows]
            dscale[r] -= fem.contract(lam[rows], u[c])
            if self.expansion is not None:
                ds, dT = self.expansion.load_vjp(model.kind, model.scale, states["temperature"][c],
                                                 lam[rows])
                dscale[r] += ds
                out["temperature"][r, c] = dT
        return out


def state_of(body: str) -> str:
    """The state that holds the displacements of another body."""
    return f"displacement@{body}"


class Touching:
    """Contacts and preloads on the voxel grid (``contact.py``, theory manual
    §3.10): each load case's path, kept from one design to the next so that
    the next starts from it."""

    def __init__(self, solver: ElasticitySolver, disc):
        self.disc, self.bare = disc, disc.contact.area.copy()
        self.joined = Joined(disc) if disc.mates else None
        self.discs = [disc, *disc.mates.values()]
        self.springs = np.concatenate([np.zeros(d.ndof) if d.springs is None else d.springs for d in self.discs])
        self.preload = np.concatenate([d.preload for d in self.discs], 1)
        self.ties = None
        if disc.ties:
            start = dict(zip(["", *disc.mates], self.joined.start))
            self.ties = Ties([(k, [(3 * a + i, wa), (start[n] + 3 * b + i, -wb)])
                              for i, k, (a, wa), n, (b, wb) in disc.ties], self.joined.ndof)
        self.of_part = disc.contact.cell >= 0       # the points on the design, not on another body
        self.paths, self.problem = {}, None

    def weights(self, model) -> np.ndarray:
        """The share of each point's area that has material: a shape's fill.
        The density model needs none: its void is too soft to push with."""
        return np.where(self.of_part, model.fill.ravel()[self.disc.contact.cell], 1.0) if model.kind == "shape" \
            else np.ones(self.bare.size)

    def solve(self, fem, model, F) -> list[np.ndarray]:
        """The displacements (C, ndof) of each body under the part's loads
        ``F`` and the others' own."""
        from .contact import ContactProblem
        d, points = self.disc, self.disc.contact
        points.area = self.bare * self.weights(model)
        nodes, fixed, bodies, apply = d.nodes, d.fixed, None, fem.apply
        if self.joined is not None:
            F = np.concatenate([F, *(m.F for m in d.mates.values())], 1)
            nodes, fixed, bodies = self.joined.nodes, self.joined.fixed, self.joined.bodies

            def apply(u):
                return self.joined.apply(fem, u)

        def factor(k, extra):
            if self.joined is not None:
                return self.joined.factor(fem, model.scale, k, extra)
            fem.springs, fem.extra = k, extra
            fem.factorize(model.scale)
            return fem.solve_rhs
        before = self.paths.get(model.kind)
        # A case that was not tightened has no such state to start from.
        start = None if before is None else points.stuck(before[0].found)
        self.problem = ContactProblem(factor, apply, points, self.springs, nodes, fixed, start, bodies,
                                      self.ties, None if before is None else self.problem)
        self.paths[model.kind] = [self.problem.run(f, self.preload[c], before and before[c]) for c, f in enumerate(F)]
        return self.split(np.stack([p.u for p in self.paths[model.kind]]))

    def split(self, x: np.ndarray) -> list[np.ndarray]:
        """What is numbered through all bodies (..., ndof), body by body."""
        return [x] if self.joined is None else self.joined.split(x)

    def pressure(self, model, c: int, weight: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """``sum weight p`` over the points of case ``c``, its partial by the
        displacements of all bodies, and the pressures (P,)."""
        points, path = self.disc.contact, self.paths[model.kind][c]
        p = path.found.pressure
        pull = -(weight * points.kn * (path.found.gap <= 0))[:, None] * points.normal
        return float(weight @ p), points.BT @ pull.ravel(), p

    def vjp(self, fem, model, r_of, c_of, g):
        lam, dscale = np.zeros((len(r_of), len(self.springs))), np.zeros((len(g),) + model.scale.shape)
        dfill = np.zeros((len(g),) + model.fill.shape)
        for c in np.unique(c_of):
            path, at = self.paths[model.kind][c], np.flatnonzero(c_of == c)
            lam[at], tight = self.problem.adjoint(path, g[r_of[at], c])
            for k, i in enumerate(at):
                r, l0 = r_of[i], None if tight is None else tight[k]
                if l0 is not None:
                    dscale[r] -= fem.contract(self.split(l0)[0], self.split(path.tight)[0])
                if model.kind == "shape":
                    np.add.at(dfill[r].reshape(-1), self.disc.contact.cell[self.of_part],
                              (self.bare * self.problem.by_area(path, lam[i], l0))[self.of_part])
        return self.split(lam)[0], {"scale": dscale, "fill": dfill}


def thermal_expansion(physics: Elasticity, disc) -> "ThermalExpansion | None":
    """The coupling, if the study has a temperature and its material expands."""
    if not any("temperature" in p.provides for p in disc.physics):
        return None
    if not np.any(disc.material.thermal_properties()[1]) and not any(
            inc.material.thermal_properties()[1].any() for inc in disc.study.inclusions):
        return None
    return ThermalExpansion(disc, physics.stress_free_temperature)


class ThermalExpansion:
    """Loads and stresses of thermal strain on the voxel grid (§7.6)."""

    def __init__(self, disc, T0: float):
        self.disc, self.T0 = disc, float(T0)
        h, n = disc.grid.h, disc.cells
        alpha = disc.material.thermal_properties()[1]                        # (6,) grid axes, 1/K
        self.D_alpha = disc.D0 @ alpha                                       # (6,) MPa/K
        # g[q, a] = integral over sub-cell q of N_a B^T D alpha: the element's
        # load per kelvin at its node a.  The sub-cells' sum to the element's.
        gauss = np.sign(subcell_points(2)) / (np.sqrt(3.0) * n)
        xi = subcell_points(n)[:, None, :] + gauss[None]                     # (Q, 8, 3)
        N, B = shape_functions(xi), strain_matrix(xi, h)                     # (Q, 8, 8), (Q, 8, 6, 24)
        w = (h / 2.0) ** 3 / n ** 3
        sub = np.einsum("qgn,qgai,a->qni", N, B, self.D_alpha) * w
        self.g = {"shape": sub, "density": sub.sum(0)[None]}                 # (Q, 8, 24)
        self.N = {"shape": shape_functions(subcell_points(n)),               # (S, 8) at the samples
                  "density": shape_functions(np.zeros((1, 3)))}
        # Inclusions: stiffness weight beta m, and their own expansion.  This
        # part of the load per kelvin does not depend on the design.
        self.incl_scale = {"shape": 0.0, "density": 0.0}
        self.incl = np.zeros(0, int)                                         # elements that hold one
        self.incl_load = np.zeros((0, 8, 24))
        if disc.incl_fill is not None:
            bm = disc.incl_fill * disc.incl_scale                            # (Ne, Q)
            self.incl = np.flatnonzero(bm.any(1))
            own = disc.inclusion_property(lambda m: m.thermal_properties()[1])[self.incl]   # (., Q, 6)
            unit = np.einsum("qgn,qgai,ab->qnbi", N, B, disc.D0) * w         # (Q, 8, 6, 24)
            self.incl_load = np.einsum("eq,eqb,qnbi->eni", bm[self.incl], own, unit, optimize=True)
            self.incl_scale = {"shape": bm, "density": (disc.incl_fill_el * disc.incl_scale_el)[:, None]}

    def rise(self, T: np.ndarray) -> np.ndarray:
        """Temperature above stress-free at each element's nodes, (C, Ne, 8), K."""
        return T[:, self.disc.element_nodes] - self.T0

    def load(self, kind: str, scale: np.ndarray, T: np.ndarray) -> np.ndarray:
        """The nodal loads f_th (C, ndof) of thermal strain, N."""
        d, g, s = self.disc, self.g[kind], scale - self.incl_scale[kind]
        out = np.empty((len(T), d.ndof))
        for c, t in enumerate(self.rise(T)):
            fe = np.einsum("eq,en->eqn", s, t).reshape(len(t), -1) @ g.reshape(-1, 24)
            fe[self.incl] += np.einsum("en,eni->ei", t[self.incl], self.incl_load)
            out[c] = np.bincount(d.edof.ravel(), fe.ravel(), minlength=d.ndof)
        return out

    def load_vjp(self, kind: str, scale: np.ndarray, T: np.ndarray, lam: np.ndarray):
        """Partials of ``sum_c lam_c . f_th_c``: with respect to ``scale``
        (Ne, Q) and to the temperatures (C, Nn)."""
        g, s = self.g[kind], scale - self.incl_scale[kind]
        dscale, dnode = np.zeros(scale.shape), np.empty((len(T),) + self.disc.element_nodes.shape)
        for c, (t, l) in enumerate(zip(self.rise(T), lam)):
            le = l[self.disc.edof]                                           # (Ne, 24)
            lg = (le @ g.reshape(-1, 24).T).reshape(len(le), *g.shape[:2])   # (Ne, Q, 8)
            dscale += np.einsum("eqn,en->eq", lg, t)
            dnode[c] = np.einsum("eqn,eq->en", lg, s)
            dnode[c, self.incl] += np.einsum("ei,eni->en", le[self.incl], self.incl_load)
        return dscale, self.to_nodes(dnode)

    def to_nodes(self, per_node: np.ndarray) -> np.ndarray:
        """Carry partials with respect to ``rise`` (C, Ne, 8) back to the
        nodal temperatures (C, Nn)."""
        d = self.disc
        return np.stack([np.bincount(d.element_nodes.ravel(), g.ravel(), minlength=d.grid.n_nodes)
                         for g in per_node])

    def stress(self, kind: str, T: np.ndarray) -> np.ndarray:
        """``D alpha (T - T_0)`` at the stress samples, (C, Ne, S, 6), MPa:
        what the stress of the total strain is reduced by."""
        return (self.rise(T) @ self.N[kind].T)[..., None] * self.D_alpha


def require_thermal(material, what: str) -> None:
    """Refuse a material without thermal properties, naming who needs them."""
    if getattr(material, "thermal", None) is None:
        raise ModelError(f"{what} needs the thermal properties of {material.name!r}: give the "
                         "material thermal=jig.Thermal(conductivity=..., expansion=...)")
