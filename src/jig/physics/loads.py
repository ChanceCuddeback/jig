"""Pressure on the part's surface, wherever the design puts it (theory §3.9).

``SurfaceLoads`` provides ``force_input`` (C, 3 Nn), N, the nodal input that
elasticity adds to its loads.  It is switched on by any ``SurfacePressure``:

* ``Pressure``: a pressure, uniform or varying along an axis;
* ``AeroPressure``: a pressure coefficient times the dynamic pressure;
* ``NozzlePressure`` (``physics/nozzle.py``): the gas in a rocket nozzle.

The force on a closed surface under a uniform pressure adds up to exactly
zero, as it must.  Where the domain cuts the part off there is no surface
and no pressure (``SurfaceMeasure``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..errors import ModelError
from ..expr import Node
from ..responses import Region
from .base import Physics, PhysicsSolver
from .fem import shape_functions
from .surface import Given, GivenAt, SurfaceMeasure, SurfacePressure, mesh_fields, region_mask

AXES = "xyz"


@dataclass(eq=False)
class Profile(Node):
    """A quantity that varies along a grid ``axis``: ``points`` are
    ``(position in mm, value)``, linear between them and constant beyond."""

    axis: str
    points: tuple

    def __post_init__(self):
        self.points = tuple((float(x), float(v)) for x, v in self.points)
        x = [p[0] for p in self.points]
        if self.axis not in tuple(AXES) or len(x) < 2 or any(b <= a for a, b in zip(x, x[1:])):
            raise ModelError("Profile needs an axis 'x', 'y' or 'z' and at least two points with "
                             f"increasing positions, not {self.axis!r} and {self.points}")

    def at(self, pts: np.ndarray) -> np.ndarray:
        x, v = np.array(self.points).T
        return np.interp(np.asarray(pts)[..., AXES.index(self.axis)], x, v)


def value_at(v, pts) -> np.ndarray:
    """A number or a ``Profile``, at points (..., 3)."""
    return v.at(pts) if isinstance(v, Profile) else np.full(np.shape(pts)[:-1], float(v))


class GivenPressure(SurfacePressure):
    """A pressure that depends on the place, not on the shape."""

    def at(self, pts: np.ndarray) -> np.ndarray:
        """MPa at points (..., 3)."""
        raise NotImplementedError

    def surface_field(self, disc, measure):
        mask = region_mask(disc, self.region)
        return Given(mask * self.at(disc.sub_points).reshape(mask.shape))

    def on_mesh(self, mesh_model):
        return GivenAt(lambda x: (self.at(x),))


@dataclass(eq=False)
class Pressure(GivenPressure):
    """A pressure (MPa) on the part's surface inside ``region``: a number, or
    a ``Profile`` along an axis.  Positive pushes into the part.  Without
    ``case`` it acts in every load case."""

    region: Region
    pressure: float | Profile
    case: str = ""

    def at(self, pts):
        return value_at(self.pressure, pts)


@dataclass(eq=False)
class AeroPressure(GivenPressure):
    """Aerodynamic pressure on the part's surface inside ``region``: the
    dynamic pressure ``density * speed**2 / 2`` times the pressure
    coefficient ``cp`` (a number or a ``Profile``), over the pressure of the
    still air.  Negative ``cp`` is suction.

    ``cp`` is yours: from a chart, a wind tunnel or another program.  jig
    computes no flow here, so it does not change as the shape does."""

    region: Region
    cp: float | Profile
    speed: float                # m/s
    density: float = 1.225      # kg/m^3, air at sea level
    case: str = ""

    def __post_init__(self):
        if not (self.speed > 0 and self.density > 0):
            raise ModelError(f"AeroPressure {self.region.name!r}: speed and density must be positive")

    def at(self, pts):
        return 0.5e-6 * self.density * self.speed ** 2 * value_at(self.cp, pts)


@dataclass(eq=False)
class SurfaceLoads(Physics):
    """The nodal forces of every ``SurfacePressure`` of the study."""

    provides: ClassVar[tuple] = ("force_input",)

    def accepts(self, condition):
        return isinstance(condition, SurfacePressure)

    def prepare(self, disc):
        return SurfaceLoadSolver(disc)

    def prepare_body_fitted(self, mesh_model):
        from ..body_fitted import TetSurfaceLoads
        fields = mesh_fields(pressures_of(mesh_model.study), mesh_model)
        return None if fields is None else TetSurfaceLoads(mesh_model, fields)


def pressures_of(study) -> list:
    return [c for c in study.conditions if isinstance(c, SurfacePressure)]


class SurfaceLoadSolver(PhysicsSolver):
    """``f_a = sum_q p_q N_a(x_q) A_q`` with ``A_q`` the sub-cell's vector area."""

    def __init__(self, disc):
        self.disc, self.measure = disc, SurfaceMeasure(disc)
        self.N = shape_functions(disc.xi_sub)                                  # (Q, 8)
        self.terms = []
        for c in pressures_of(disc.study):
            case = getattr(c, "case", "")
            rows = [disc.cases.index(case)] if case else list(range(len(disc.cases)))
            self.terms.append((c, c.surface_field(disc, self.measure), rows))

    def shapes(self):
        return {"force_input": (len(self.disc.cases), self.disc.ndof)}

    def solve(self, model, states):
        F = np.zeros(self.shapes()["force_input"])
        if not self.terms:
            return {"force_input": F}
        A = self.measure.vector(model.fill)
        for c, field, rows in self.terms:
            p, = field.values(model.fill)
            if not np.any(np.abs(A).sum(-1) * (p != 0)):
                raise ModelError(f"{c.kind} {c.region.name!r} finds no surface of the part in its "
                                 "region" + ("" if np.any(p) else ", or its pressure is zero there"))
            fe = np.einsum("eq,eqi,qn->eni", p, A, self.N, optimize=True)
            F[rows] += np.bincount(self.disc.edof.ravel(), fe.ravel(), minlength=self.disc.ndof)
        return {"force_input": F}

    def vjp(self, model, states, grads):
        g = grads["force_input"]
        out = np.zeros((len(g),) + model.fill.shape)
        if not self.terms:
            return {"fill": out}
        A, values = self.measure.vector(model.fill), [f.values(model.fill)[0] for _, f, _ in self.terms]
        for r in np.flatnonzero(g.any(axis=(1, 2))):
            dA = np.zeros(A.shape)
            for (_, field, rows), p in zip(self.terms, values):
                at = g[r, rows].sum(0)[self.disc.edof].reshape(-1, 8, 3)       # (Ne, 8, 3)
                push = np.einsum("eni,qn->eqi", at, self.N)
                dA += p[..., None] * push
                more = field.vjp(model.fill, ((push * A).sum(-1),))
                if more is not None:
                    out[r] += more
            out[r] += self.measure.vector_vjp(model.fill, dA)
        return {"fill": out}

    def warnings(self, states):
        return [w for _, field, _ in self.terms for w in field.warnings()]
