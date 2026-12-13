"""The part's own surface: its area, films and pressures on it, and what other
physics feed into jig's (``heat_input``, ``force_input``)."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.backends import JaxBackend
from jig.physics.surface import SurfaceMeasure

needs_jax = pytest.mark.skipif(not JaxBackend.is_available(), reason="JAX not installed")
BACKENDS = ["numpy", pytest.param("jax", marks=needs_jax)]

E, NU, K = 70_000.0, 0.3, 10.0
MAT = jig.Material("test alloy", E, NU, 2700.0, 200.0, thermal=jig.Thermal(K, 20e-6))
EVERYWHERE = jig.Region("everywhere", G.Box((0, 0, 0), (999, 999, 999)))


def check_gradients(an, rel=2e-3):
    """Every response against central differences at a generic point."""
    x = {p.name: p.value + 0.0137 * (p.bounds[1] - p.bounds[0]) for p in an.study.design_params()}
    ev = an.run(x)
    for j, p in enumerate(an.study.design_params()):
        eps = 1e-5 * (p.bounds[1] - p.bounds[0])
        hi = an.run({**x, p.name: x[p.name] + eps}, gradients=False).responses
        lo = an.run({**x, p.name: x[p.name] - eps}, gradients=False).responses
        for label, g in ev.gradients.items():
            fd = (hi[label] - lo[label]) / (2 * eps)
            assert g[j] == pytest.approx(fd, rel=rel, abs=1e-6 * abs(ev.responses[label])), (label, p.name)
    return ev


# -- the measure ------------------------------------------------------------------------

def measure_of(shape, h=1.0, half=12.0, **kw):
    study = jig.Study(shape, MAT, jig.Domain((-half,) * 3, (half,) * 3, h, **kw), [], [],
                      jig.Minimize(jig.Mass()), conditions=[jig.FixedTemperature(EVERYWHERE, 0.0)])
    an = study.analysis("numpy")
    return SurfaceMeasure(an.discretization), an.shape_model({}, [])[0].fill


@pytest.mark.parametrize("shape, area, tol", [
    (G.Sphere((0.2, -0.1, 0.3), 8.0), 4 * np.pi * 64, 0.01),
    (G.Cylinder((0.3, 0.1, 0.0), 6.0, 99.0), 2 * np.pi * 6 * 24, 0.01),
    (G.Box((0.2, 0.1, -0.3), (12.0, 10.0, 8.0)), 2 * (120 + 96 + 80), 0.03),
], ids=["sphere", "cut cylinder", "box"])
def test_area_of_known_shapes(shape, area, tol):
    """The cylinder's ends are cut by the domain, so only its side counts."""
    m, fill = measure_of(shape)
    assert m.area(fill).sum() == pytest.approx(area, rel=tol)


def test_vector_area_of_a_closed_surface_is_zero():
    m, fill = measure_of(G.Sphere((0.2, -0.1, 0.3), 8.0))
    assert np.abs(m.vector(fill).sum((0, 1))).max() < 1e-4 * m.area(fill).sum()


def test_a_symmetry_plane_is_not_surface():
    ball = G.Sphere((0.0, 0.0, 0.0), 8.0)
    (full, f), (half, g) = measure_of(ball), measure_of(ball, symmetry="y")
    assert half.area(g).sum() == pytest.approx(0.5 * full.area(f).sum(), rel=1e-9)


def test_transposes():
    m, fill = measure_of(G.Sphere((0.2, -0.1, 0.3), 8.0), h=3.0)
    rng = np.random.default_rng(0)
    v = rng.standard_normal(fill.shape) * (fill > 0) * (fill < 1)
    g, G3 = rng.standard_normal(fill.shape), rng.standard_normal((*fill.shape, 3))
    d = 1e-6
    for f, vjp, grad in ((m.area, m.area_vjp, g), (m.vector, m.vector_vjp, G3)):
        fd = (grad * (f(fill + d * v) - f(fill - d * v))).sum() / (2 * d)
        assert (vjp(fill, grad) * v).sum() == pytest.approx(fd, rel=1e-4)


# -- pressure and films: a thick tube ------------------------------------------------------

A, B, LZ, P = 10.0, 16.0, 4.0, 10.0
BORE = jig.Region("bore", G.Cylinder((0, 0, 0), 13.0, 60.0))
OUTSIDE = jig.Region("outside", G.Difference(G.Box((0, 0, 0), (80, 80, 80)), G.Cylinder((0, 0, 0), 13.0, 90.0)))


def tube(h=2.0, a=A, off=(0.31, -0.17)):
    """In plane strain, its ends cut by the domain."""
    def hold(name, p, dofs):
        return jig.Fixed(jig.Region(name, G.Box(p, (0.02, 0.02, 50.0))), dofs)
    body = G.Difference(G.Cylinder((*off, 0), B, 50.0), G.Cylinder((*off, 0), a, 60.0))
    return jig.Study(
        body, MAT, jig.Domain((-20, -20, 0), (20, 20, LZ), h),
        [jig.Fixed(EVERYWHERE, "z"), hold("top", (0, 14, 0), "x"), hold("bottom", (0, -14, 0), "x"),
         hold("right", (14, 0, 0), "y"), hold("left", (-14, 0, 0), "y")], [],
        jig.Minimize(jig.Compliance()),
        monitor=[jig.MaxVonMises(within=G.Cylinder((0, 0, 0), 12.0, 99.0)), jig.MaxTemperature(), jig.Mass()],
        conditions=[jig.Pressure(BORE, P), jig.Convection(BORE, 2000.0, ambient=500.0),
                    jig.Convection(OUTSIDE, 500.0, ambient=20.0)],
        physics=[jig.Elasticity()])


def lame():
    """(radial displacement, von Mises) at the bore, plane strain."""
    c = P * A ** 2 / (B ** 2 - A ** 2)
    sr, st = -P, c * (1 + (B / A) ** 2)
    sz = NU * (sr + st)
    return (1 + NU) / E * A * c * (1 - 2 * NU + (B / A) ** 2), \
        np.sqrt(0.5 * ((sr - st) ** 2 + (st - sz) ** 2 + (sz - sr) ** 2))


def bore_temperature():
    hi, ho = 2000e-3, 500e-3                                  # mW/(mm^2 K)
    R = [1 / (2 * np.pi * A * hi), np.log(B / A) / (2 * np.pi * K), 1 / (2 * np.pi * B * ho)]
    return 500.0 - 480.0 * R[0] / sum(R)


def test_pressurised_cooled_tube_converges_to_the_closed_forms():
    errors = []
    work = P * 2 * np.pi * A * LZ * lame()[0]
    for h in (2.0, 1.0):
        study = tube(h)
        study.material = jig.Material("cold", E, NU, 2700.0, 200.0, thermal=jig.Thermal(K, 0.0))
        ev = study.evaluate(gradients=False, backend="numpy")
        errors.append(ev.responses["compliance"] / work - 1)
        F = ev.states["force_input"].reshape(-1, 3)
        assert np.abs(F.sum(0)).max() < 1e-5 * np.abs(F).sum()
        assert ev.peaks["max_temperature"] == pytest.approx(bore_temperature(), abs=2.0)
        assert abs(ev.peaks["max_von_mises"] - lame()[1]) < 0.5 * P
    assert abs(errors[0]) < 0.06 and abs(errors[1]) < 0.6 * abs(errors[0]), errors


@pytest.mark.parametrize("backend", BACKENDS)
def test_gradients_of_pressure_and_films(backend):
    """The bore moves, and with it the pressure and the film on it; thermal
    stress couples the two."""
    a = jig.Param("a", 10.0, bounds=(8.0, 12.0))
    check_gradients(tube(2.0, a).analysis(backend))


def test_body_fitted_check_agrees():
    study = tube(1.0)
    v = jig.validate(study, size=2.5)
    ev = study.evaluate(gradients=False, backend="numpy")
    assert v.responses["max_temperature"] == pytest.approx(bore_temperature(), abs=0.5)
    assert v.responses["compliance"] == pytest.approx(ev.responses["compliance"], rel=0.04)


def test_symmetry_halves_the_loads_and_films():
    """The half model gives the whole part's answer; a one-sided region is refused."""
    def study(sym, region=BORE):
        s = tube(2.0, off=(0.31, 0.0))
        s.domain = jig.Domain(s.domain.lo, s.domain.hi, 2.0, symmetry=sym)
        s.conditions = [jig.Pressure(region, P), jig.Convection(BORE, 2000.0, ambient=500.0),
                        jig.Convection(OUTSIDE, 500.0, ambient=20.0)]
        return s
    full, half = (study(s).evaluate(gradients=False, backend="numpy") for s in (None, "y"))
    assert half.responses["compliance"] == pytest.approx(full.responses["compliance"], rel=1e-6)
    for k in ("max_temperature", "max_von_mises"):
        assert half.peaks[k] == pytest.approx(full.peaks[k], rel=1e-6), k
    with pytest.raises(jig.ModelError, match="one side of the symmetry"):
        study("y", jig.Region("upper", G.Box((0, 8, 0), (40, 10, 40)))).evaluate()


def test_pressure_varies_along_an_axis_and_by_case():
    study = tube(2.0)
    profile = jig.Profile("x", ((-20, 0.0), (20, 8.0)))
    study.conditions = [jig.Pressure(BORE, profile, case="a"), jig.AeroPressure(BORE, -0.5, speed=100.0, case="b")]
    study.objective = jig.Minimize(jig.Compliance())
    study.monitor = []
    F = study.evaluate(gradients=False, backend="numpy").states["force_input"].reshape(2, -1, 3).sum(1)
    # the net force of p = p0 + g x on a bore is g times its volume, along +x on the wall
    assert F[0, 0] == pytest.approx(8.0 / 40 * np.pi * A ** 2 * LZ, rel=0.05)
    q = 0.5 * 1.225 * 100.0 ** 2 * 1e-6
    an = study.analysis("numpy")
    an.run(gradients=False)
    f = an.states["force_input"][1].reshape(-1, 3)
    r = an.discretization.nodes[:, :2] - (0.31, -0.17)
    assert (f[:, :2] * r).sum() / (2 * np.pi * A * LZ * A) == pytest.approx(-0.5 * q, rel=0.05)


def test_refusals():
    study = tube(2.0)
    an = study.analysis("numpy")
    with pytest.raises(jig.ModelError, match="density model has no surface"):
        an.run_density(np.ones(an.discretization.grid.n_elements))
    study.conditions[0] = jig.Pressure(jig.Region("solid", G.Cylinder((13, 0, 0), 1.0, 99.0)), 1.0)
    with pytest.raises(jig.ModelError, match="finds no surface"):
        study.evaluate()
    with pytest.raises(jig.ModelError, match="increasing"):
        jig.Profile("x", ((1, 2), (1, 3)))


def test_surface_conditions_round_trip_json():
    study = tube(2.0)
    study.conditions.append(jig.AeroPressure(OUTSIDE, jig.Profile("x", ((-5, 1.0), (5, -0.4))), 30.0))
    again = jig.from_dict(study.to_dict())
    assert again.to_dict() == study.to_dict()
    assert again.evaluate(gradients=False).responses == study.evaluate(gradients=False).responses


# -- inputs from other physics ------------------------------------------------------------

@dataclass(eq=False)
class Glow(jig.Physics, kind="tests.Glow"):
    """Heat made evenly in the material, ``power`` (W/mm^3), and a body force
    along x that is the same number in N/mm^3."""

    provides: ClassVar[tuple] = ("heat_input", "force_input")
    power: float = 0.01

    def prepare(self, disc):
        return GlowSolver(self, disc)


@dataclass(eq=False)
class Ember(Glow, kind="tests.Ember"):
    """A second provider of the same inputs."""


class GlowSolver(jig.PhysicsSolver):
    def __init__(self, physics, disc):
        self.disc, n = disc, disc.grid.n_nodes
        self.k = physics.power * disc.grid.h ** 3 / 8
        self.sizes = {"heat_input": (len(disc.cases), n), "force_input": (len(disc.cases), 3 * n)}

    def shapes(self):
        return self.sizes

    def solve(self, model, states):
        nodes = self.disc.element_nodes
        at = self.k * np.bincount(nodes.ravel(), np.repeat(model.vol, 8), minlength=self.disc.grid.n_nodes)
        heat, force = (np.zeros(self.sizes[k]) for k in ("heat_input", "force_input"))
        heat += 1000 * at
        force[:, ::3] = at
        return {"heat_input": heat, "force_input": force}

    def vjp(self, model, states, grads):
        g = 1000 * grads["heat_input"].sum(1) + grads["force_input"].sum(1)[:, ::3]
        return {"vol": self.k * g[:, self.disc.element_nodes].sum(2)}


def glowing(physics):
    L, b = 40.0, jig.Param("b", 8.0, bounds=(5.0, 10.0))
    wall = jig.Region("wall", G.box_between((-1, -20, -20), (0.1, 20, 20)))
    tip = jig.Region("tip", G.box_between((39.9, -2, -2), (41, 2, 2)))
    return jig.Study(G.Box((20, 0, 0), (L, b, 8.0)), MAT, jig.Domain((0, -6, -6), (40, 6, 6), 2.0),
                     [jig.Fixed(wall)], [], jig.Minimize(jig.Mass()),
                     monitor=[jig.MeanTemperature(tip), jig.Displacement(tip, (1, 0, 0), name="pull"),
                              jig.Compliance(), jig.ReactionForce(wall, (1, 0, 0), name="hold")],
                     conditions=[jig.FixedTemperature(wall, 0.0)], physics=physics)


@pytest.mark.parametrize("backend", BACKENDS)
def test_several_physics_feed_conduction_and_elasticity(backend):
    """A bar heated evenly inside, q L^2 / 2k at its far end, by two physics
    that each put in half; and the body force they add."""
    an = glowing([Glow(power=0.004), Ember(power=0.006), jig.Elasticity(stress_free_temperature=0.0)]
                 ).analysis(backend)
    ev = check_gradients(an)
    assert ev.responses["mean_temperature[tip]"] == pytest.approx(1000 * 0.01 * 40 ** 2 / (2 * K), rel=0.02)
    volume = ev.responses["mass"] / (2700e-9)
    assert ev.responses["hold"] == pytest.approx(0.01 * volume, rel=1e-6)
    one = glowing([Glow(power=0.01), jig.Elasticity(stress_free_temperature=0.0)]).evaluate(
        {"b": ev.values["b"]}, gradients=False, backend=backend)
    for k, v in one.responses.items():
        assert v == pytest.approx(ev.responses[k], rel=1e-9), k


def test_an_input_that_reaches_nothing_fails_the_load_path():
    an = glowing([Glow()]).analysis("numpy")
    d = an.discretization
    fill = an.run(gradients=False).fields["rho"]
    assert d.unsupported_loads(fill) == 0
    cut = np.where(np.abs(d.centers[:, 0] - 20) < 3, 0.0, fill)
    assert d.unsupported_loads(cut) > 0
    assert d.unsupported_loads(np.where(d.centers[:, 0] > 20, 0.0, fill)) > 0     # it lands on nothing
