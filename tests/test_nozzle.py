"""Nozzle gas: isentropic flow, the correlations against JPL's measured heat
transfer, and both on a turned nozzle."""

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.physics.nozzle import (adiabatic_wall_ratio, area_ratio, bartz, mach_number, pipe_flow,
                                static_pressure_ratio)
from jig.physics.surface import Given, GivenAt

from test_surface import BACKENDS, MAT, check_gradients

GAS = jig.Gas("LOX/methane, roughly", gamma=1.2, molar_mass=22.0, viscosity=9e-5, prandtl=0.6)


def test_isentropic_tables():
    """NACA Report 1135, gamma = 1.4: M 2 at A/A* 1.6875 and p/p0 0.1278;
    M 0.5 at 1.3398 and 0.8430."""
    for M, ratio, p in ((2.0, 1.6875, 0.1278), (0.5, 1.3398, 0.8430)):
        assert area_ratio(M, 1.4) == pytest.approx(ratio, rel=1e-4)
        assert static_pressure_ratio(M, 1.4) == pytest.approx(p, rel=5e-4)
        assert mach_number(np.array([ratio]), 1.4, np.array([M > 1]))[0] == pytest.approx(M, rel=1e-3)


# Back, Massier & Gier (1965), JPL TR 32-415 Rev. 1: heated air through a cooled
# nozzle of throat diameter 1.803 in, the throat at z/L = 0.603.
# Table B-2: z/L, A/A*, p/p0 (test 306).
CONTOUR = np.array([
    (0.107, 7.001, 0.997), (0.222, 4.691, 0.991), (0.3396, 2.939, 0.977), (0.395, 2.255, 0.957),
    (0.455, 1.631, 0.907), (0.506, 1.235, 0.784), (0.529, 1.135, 0.723), (0.554, 1.054, 0.640),
    (0.587, 1.0078, 0.500), (0.6018, 1.0012, 0.451), (0.642, 1.028, 0.312), (0.691, 1.176, 0.203),
    (0.722, 1.297, 0.179), (0.753, 1.423, 0.163), (0.789, 1.582, 0.140), (0.819, 1.716, 0.125),
    (0.852, 1.866, 0.114), (0.887, 2.049, 0.098), (0.921, 2.210, 0.085), (0.949, 2.379, 0.078),
    (0.985, 2.574, 0.069)])
# Table B-3, test 268 (150.6 psia, 1484 R): z/L, wall temperature (R), h (1e-4 Btu/(in^2 s R)).
TEST_268 = np.array([
    (0.133, 754, 1.79), (0.204, 751, 1.80), (0.276, 789, 2.08), (0.336, 880, 3.13), (0.385, 866, 3.98),
    (0.429, 888, 4.49), (0.469, 954, 6.23), (0.512, 974, 6.90), (0.573, 959, 7.18), (0.603, 915, 5.17),
    (0.634, 891, 5.14), (0.664, 891, 5.40), (0.693, 850, 3.98), (0.717, 849, 4.21), (0.750, 830, 4.73),
    (0.782, 814, 3.60), (0.825, 778, 3.35), (0.864, 804, 3.58), (0.864, 787, 3.97), (0.905, 752, 2.95),
    (0.938, 707, 2.52)])
AIR = jig.Gas("air at 824 K", gamma=1.35, molar_mass=28.97, viscosity=3.75e-5, prandtl=0.71,
              viscosity_exponent=0.68)


def test_one_dimensional_pressure_against_jpl():
    """Within 1% upstream.  Past the throat the sonic line is curved, so the
    wall's pressure falls earlier than the one-dimensional one, which reads up
    to 40% high there, and within 10% of it again by z/L 0.8."""
    z, ratio, p = CONTOUR.T
    off = static_pressure_ratio(mach_number(ratio, 1.35, z > 0.603), 1.35) / p - 1
    assert np.abs(off[z < 0.5]).max() < 0.01
    assert 0.0 < off[(z > 0.5) & (z < 0.8)].max() < 0.40
    assert np.abs(off[z > 0.8]).max() < 0.06


def test_correlations_against_jpl():
    """Bartz is above every measurement, by 21% to 116% (44% at the peak); the
    pipe-flow form is between -10% and +78%.  Conservative, not accurate."""
    z, wall, h = TEST_268.T
    h = h * 1e-4 * 1055.06 / 0.0254 ** 2 * 1.8                   # W/(m^2 K)
    ratio = np.maximum(np.interp(z, *CONTOUR.T[:2]), 1.0)
    M = mach_number(ratio, AIR.gamma, z > 0.603)
    D = 1.803 * 25.4
    args = (M, ratio, D, AIR, 150.6 * 0.00689476, 1484 / 1.8, wall / 1.8, D)    # r_c = 2 r*, from the contour
    over = bartz(*args) / h - 1
    assert 0.15 < over.min() and over.max() < 1.25
    assert over[np.argmax(h)] == pytest.approx(0.44, abs=0.03)
    pipe = pipe_flow(*args) / h - 1
    assert -0.15 < pipe.min() and pipe.max() < 0.85
    assert pipe[np.argmax(h)] == pytest.approx(0.16, abs=0.03)


# -- on the grid ------------------------------------------------------------------------------

L = 36.0


def chamber(h=2.0, throat=5.0, exit_=8.0, axis="x", sym=None, conditions=None):
    """A turned nozzle: an 18 mm bore narrowing to ``throat`` (radius) and
    opening to ``exit_``, in a cylinder of 13 mm radius, cut by the domain."""
    flip = -1 if axis == "-x" else 1
    bore = [(-1, 0), (-1, 9), (8, 9), (18, throat), (22, throat), (L + 1, exit_), (L + 1, 0)]
    body = G.Difference(G.Cylinder((L / 2, 0, 0), 13.0, 99.0, axis="x"),
                        G.Revolve([(L / 2 + flip * (x - L / 2), r) for x, r in bore], axis="x"))
    region = jig.Region("bore", G.Cylinder((L / 2, 0, 0), 11.0, 99.0, axis="x"))
    outside = jig.Region("outside", G.Difference(G.Box((L / 2, 0, 0), (99, 99, 99)),
                                                 G.Cylinder((L / 2, 0, 0), 11.5, 99.0, axis="x")))
    nozzle = jig.Nozzle(region, GAS, 2.0, 3000.0, axis=axis)
    end = jig.Region("end", G.Box((0 if flip > 0 else L, 0, 0), (0.1, 99, 99)))
    return jig.Study(
        body, MAT, jig.Domain((0, -14, -14), (L, 14, 14), h, symmetry=sym), [jig.Fixed(end)], [],
        jig.Minimize(jig.Mass()),
        monitor=[jig.MaxTemperature(), jig.Compliance(), jig.ReactionForce(end, (1, 0, 0), name="push")],
        conditions=conditions or [
            jig.NozzleHeat(nozzle, wall_temperature=600.0, throat_curvature=10.0, factor=0.05),
            jig.NozzlePressure(nozzle), jig.Convection(outside, 20000.0, ambient=100.0)])


def test_the_flow_is_read_off_the_shape():
    an = chamber(2.0).analysis("numpy")
    ev = an.run(gradients=False)
    heat = next(s for s in an.solvers if "temperature" in s.shapes())
    flow = heat.films[0][1].flow
    assert flow.throat == pytest.approx(10.0, rel=0.01)
    assert 18 < flow.at[flow.t] < 22
    inlet = flow.at < 7
    np.testing.assert_allclose(flow.ratio[inlet], (9 / 5) ** 2, rtol=0.02)
    assert flow.M[0] == pytest.approx(mach_number(np.array([3.24]), 1.2, np.array([False]))[0], rel=0.03)
    last = (5 + 3 * (flow.at[-1] - 22) / (L + 1 - 22)) / 5
    assert flow.M[-1] == pytest.approx(mach_number(np.array([last ** 2]), 1.2, np.array([True]))[0], rel=0.02)
    # force along the axis: the integral of (p - p_amb) dA over the contour
    push = np.trapezoid(2.0 * static_pressure_ratio(flow.M, 1.2) - 0.101325, flow.A)
    assert ev.responses["push"] == pytest.approx(-push, rel=0.03)


def test_the_hot_gas_is_hottest_at_the_throat():
    """The heat flux peaks at the throat, and all of it leaves through the outside."""
    an = chamber(2.0).analysis("numpy")
    ev = an.run(gradients=False)
    heat = next(s for s in an.solvers if "temperature" in s.shapes())
    T = heat.at_cells(ev.states["temperature"][0])
    flux = [((v[1] - T) * v[0] * heat.area) for v in heat.film_values]
    assert flux[0].sum() == pytest.approx(-flux[1].sum(), rel=1e-6)
    field = heat.films[0][1]
    assert abs(field.flow.at[np.argmax(field.h)] - 20) < 3
    r = adiabatic_wall_ratio(1.0, GAS)
    assert 0.97 < r < 1.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_gradients(backend):
    """With respect to the throat and the exit: Mach number, pressure and film
    everywhere follow from them."""
    study = chamber(2.0, jig.Param("throat", 5.0, bounds=(4.0, 6.0)), jig.Param("exit", 8.0, bounds=(7.0, 9.0)))
    check_gradients(study.analysis(backend), rel=1e-2)


def test_the_same_nozzle_pointing_the_other_way_and_halved():
    one = chamber().evaluate(gradients=False, backend="numpy")
    for kw in ({"axis": "-x"}, {"sym": "y"}):
        other = chamber(**kw).evaluate(gradients=False, backend="numpy")
        assert other.peaks["max_temperature"] == pytest.approx(one.peaks["max_temperature"], rel=1e-4)
        assert other.responses["compliance"] == pytest.approx(one.responses["compliance"], rel=1e-4)
        assert abs(other.responses["push"]) == pytest.approx(abs(one.responses["push"]), rel=1e-4)


def test_warnings_and_refusals():
    study = chamber()
    nozzle = study.conditions[0].nozzle
    study.conditions[0].wall_temperature = 2500.0
    assert any("the wall came out at" in w for w in study.evaluate(gradients=False).warnings)
    study.conditions[1] = jig.NozzlePressure(nozzle, ambient=1.5)
    assert any("not choked" in w for w in study.evaluate(gradients=False).warnings)
    study.conditions[1] = jig.NozzlePressure(nozzle, ambient=0.9)
    assert any("separate" in w for w in study.evaluate(gradients=False).warnings)
    with pytest.raises(jig.ModelError, match="correlation is one of"):
        jig.NozzleHeat(nozzle, 600.0, 10.0, correlation="magic")
    plug = G.Union([chamber().geometry, G.Cylinder((1, 0, 0), 12.0, 4.0, axis="x")])
    study = chamber()
    study.geometry = plug
    with pytest.raises(jig.ModelError, match="closed"):
        study.evaluate()


def test_round_trips_json():
    study = chamber()
    again = jig.from_dict(study.to_dict())
    assert again.to_dict() == study.to_dict()
    assert again.evaluate(gradients=False).responses == study.evaluate(gradients=False).responses


# -- the body-fitted check ------------------------------------------------------------------------

def test_body_fitted_nozzle():
    """The gas pushes as its pressure integrated over the exact contour, and
    the wall is as hot as on the grid.  (Where the throat has a sharp
    corner the peak scatters by about 2% between meshings.)"""
    study = chamber(1.25)
    grid = study.evaluate(gradients=False, backend="numpy")
    v = jig.validate(study, size=3.0)
    assert not v.not_checked
    x = np.linspace(0, L, 4001)
    A = np.pi * np.interp(x, [8, 18, 22, L + 1], [9, 5, 5, 8]) ** 2
    M = mach_number(A / A.min(), 1.2, x > 20)
    push = np.trapezoid(2.0 * static_pressure_ratio(M, 1.2) - 0.101325, A)
    assert v.responses["push"] == pytest.approx(-push, rel=0.01)
    assert v.responses["compliance"] == pytest.approx(grid.responses["compliance"], rel=0.02)
    assert v.responses["max_temperature"] == pytest.approx(grid.peaks["max_temperature"], rel=0.06)


def test_body_fitted_warnings():
    study = chamber()
    nozzle = study.conditions[0].nozzle
    study.conditions[0].wall_temperature = 2500.0
    study.conditions[1] = jig.NozzlePressure(nozzle, ambient=0.9)
    found = jig.validate(study, size=4.0).warnings
    assert any("the wall came out at" in w for w in found) and any("separate" in w for w in found)


def test_a_film_of_ones_own_says_how_it_acts_on_the_mesh():
    """``on_mesh`` is the interface jig's own films use.  Without it the
    results are not checked, also where a parent class has it."""
    from dataclasses import dataclass

    @dataclass(eq=False)
    class Doubled(jig.Convection):
        def surface_field(self, disc, measure):
            h, T = super().surface_field(disc, measure).values(None)
            return Given(2 * h, T)

    @dataclass(eq=False)
    class DoubledOnMesh(Doubled):
        def on_mesh(self, mesh_model):
            return GivenAt(lambda x: (np.full(len(x), 2e-3 * self.coefficient), np.full(len(x), self.ambient)))

    def found(film):
        study = chamber()
        outside = study.conditions[2].region
        study.supports, study.monitor = [], [jig.Mass(name="m"), jig.MaxTemperature()]
        study.conditions = [jig.Convection(study.conditions[0].nozzle.region, 500.0, ambient=1000.0),
                            film(outside, 400.0, ambient=100.0)]
        return jig.validate(study, size=4.0)
    with pytest.raises(jig.ModelError, match="can solve none"):
        found(Doubled)
    one, two = found(DoubledOnMesh), found(lambda r, h, ambient: jig.Convection(r, 2 * h, ambient=ambient))
    assert one.responses["max_temperature"] == pytest.approx(two.responses["max_temperature"], rel=0.01)
