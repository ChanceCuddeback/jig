"""The nozzle sized from a thrust, and the thrust read back off a shape."""

import dataclasses

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.expr import value_of
from jig.physics.moc import optimum_bell, thrust_of_wall
from jig.physics.nozzle import area_ratio, mach_number, static_pressure_ratio, thrust

from test_surface import BACKENDS, MAT, check_gradients

GAS = jig.Gas("burnt gas", gamma=1.2, molar_mass=23.0, viscosity=9e-5, prandtl=0.6)


def sized(force=500.0, p0=2.0, **kw):
    return jig.NozzleContour.for_thrust(force, GAS, p0, 2900.0, **{"characteristic_length": 1000.0, **kw})


def corners(contour, **kw):
    return np.array([[value_of(v) for v in p] for p in contour.points(**kw)])


# -- the equations ----------------------------------------------------------------------------

@pytest.mark.parametrize("ratio", [1.5, 4.0, 20.0])
def test_thrust_is_the_pressure_on_the_walls(ratio):
    """Without divergence, (3.17) must equal the momentum and pressure of the
    gas entering plus the pressure on every wall, integrated along the bore."""
    p0, g, pa, inlet = 2.0, 1.2, 0.1, 5.0
    A = np.concatenate([np.geomspace(inlet, 1.0, 20001), np.geomspace(1.0, ratio, 20001)[1:]])
    M = mach_number(A, g, np.arange(len(A)) > 20000)
    M[20000] = 1.0
    p = p0 * static_pressure_ratio(M, g)
    entering = p[0] * A[0] * (1 + g * M[0] ** 2)
    walls = np.trapezoid(p, A)
    assert float(thrust(1.0, ratio, 0.0, g, p0, pa)) == pytest.approx(entering + walls - pa * ratio, rel=1e-6)


def test_the_matched_exit_gives_the_most_thrust():
    ratios = np.linspace(1.5, 8.0, 2001)
    F = thrust(1.0, ratios, 0.0, 1.2, 2.0, 0.101325)
    c = sized()
    assert ratios[np.argmax(F)] == pytest.approx(c.expansion, rel=2e-3)
    M = mach_number(np.array(c.expansion), 1.2, np.array(True))
    assert 2.0 * static_pressure_ratio(M, 1.2) == pytest.approx(0.101325, rel=1e-6)
    assert area_ratio(M, 1.2) == pytest.approx(c.expansion)


# -- the contour ------------------------------------------------------------------------------

@pytest.mark.parametrize("force, p0", [(70.0, 0.35), (500.0, 2.0), (20_000.0, 7.0)])
def test_the_contour_is_what_was_asked_for(force, p0):
    c = sized(force, p0)
    back = thrust(np.pi * c.throat_radius ** 2, c.expansion, np.radians(c.exit_angle), 1.2, p0, 0.101325)
    assert float(back) == pytest.approx(force, rel=1e-9) and c.exit_angle == pytest.approx(15.0)
    assert c.chamber_volume() / (np.pi * c.throat_radius ** 2) == pytest.approx(1000.0)
    x, r = corners(c, exit_at=50.0).T
    assert np.all(np.diff(x) > 0) and x[-1] == pytest.approx(50.0)
    assert r.min() == pytest.approx(c.throat_radius) and x[np.argmin(r)] == pytest.approx(50.0 - c.length)
    assert r[-1] == pytest.approx(c.exit_radius) and r[0] == pytest.approx(c.chamber_radius)
    # No corner anywhere: the wall turns by an arc's share at a time.
    turn = np.degrees(np.abs(np.diff(np.arctan2(np.diff(r), np.diff(x)))))
    assert turn.max() < 30.0 / 6 + 0.1


def test_the_cone_follows_the_exit():
    """With Params, the cone's angle is what the exit and the length make it."""
    c = sized()
    p = dataclasses.replace(c, exit_radius=jig.Param("exit", c.exit_radius, bounds=(13.0, 16.0)))
    values = {"exit": 15.5}
    x, r = np.array([[value_of(v, values) for v in q] for q in p.points()]).T
    slope = np.arctan2(r[-1] - r[-2], x[-1] - x[-2])
    assert p.nominal(values).exit_angle == pytest.approx(np.degrees(slope), rel=1e-9)
    # ... and it leaves the throat's arc along its tangent.
    centre = (-c.length, c.throat_radius * (1 + c.downstream_arc))
    assert (x[-2] - centre[0]) * np.cos(slope) + (r[-2] - centre[1]) * np.sin(slope) == pytest.approx(0, abs=1e-9)


def test_refusals():
    with pytest.raises(jig.ModelError, match="does not choke"):
        sized(p0=0.15)
    with pytest.raises(jig.ModelError, match="in vacuum"):
        sized(ambient=0.0)
    assert sized(ambient=0.0, expansion=40.0).expansion == pytest.approx(40.0)
    with pytest.raises(jig.ModelError, match="converging part alone"):
        sized(characteristic_length=20.0)
    with pytest.raises(jig.ModelError, match="converging arcs need"):
        sized(contraction=1.5)
    c = sized()
    with pytest.raises(jig.ModelError, match="wider than the throat.*exit = 7"):
        dataclasses.replace(c, exit_radius=jig.Param("exit", c.exit_radius, bounds=(7.0, 16.0)))
    with pytest.raises(jig.ModelError, match="too short"):
        dataclasses.replace(c, length=2.0)


# -- on the grid ------------------------------------------------------------------------------

L = 48.0


def chamber(h=2.0, c=None, sym=None, axis="x", sector=1.0, ambient=0.101325):
    """The nozzle of 500 N in a block, its exit in the domain's end face."""
    c = c or sized()
    flip = (lambda x: L - x) if axis == "-x" else (lambda x: x)
    line = [(flip(x), r) for x, r in [*c.points(exit_at=L), (L + 9.0, c.exit_radius)]]
    bore = G.Revolve([(line[0][0], 0), *line, (line[-1][0], 0)], axis="x")
    everywhere = jig.Region("everywhere", G.Box((0, 0, 0), (999, 999, 999)))
    nozzle = jig.Nozzle(jig.Region("bore", G.Cylinder((L / 2, 0, 0), 22.0, 99.0, axis="x")), GAS, 2.0,
                        2900.0, axis=axis, sector=sector)
    low = 0 if sector < 1 else -24
    return jig.Study(
        G.Difference(G.Cylinder((L / 2, 0, 0), 23.0, 99.0, axis="x"), bore), MAT,
        jig.Domain((0, -24, low), (L, 24, 24), h, symmetry=sym), [], [], jig.Minimize(jig.Mass()),
        constraints=[jig.Thrust(nozzle, ambient) >= 450.0],
        conditions=[jig.FixedTemperature(everywhere, 0.0)])


def test_thrust_off_the_shape():
    """+0.2% at 2 mm of a nozzle sized for 500 N, whole, halved, quartered
    or turned round."""
    one = chamber().evaluate(gradients=False).responses["thrust"]
    assert one == pytest.approx(500.0, rel=0.005)
    for kw in ({"sym": "y"}, {"sym": "y", "sector": 0.5}, {"axis": "-x"}):
        assert chamber(**kw).evaluate(gradients=False).responses["thrust"] == pytest.approx(one, rel=1e-3)
    c = sized()
    vacuum = chamber(ambient=0.0).evaluate(gradients=False).responses["thrust"]
    assert vacuum - one == pytest.approx(0.101325 * np.pi * c.exit_radius ** 2, rel=0.01)


@pytest.mark.parametrize("backend", BACKENDS)
def test_gradients(backend):
    """Every dimension at once, the arcs and the cone through the square root."""
    c = sized()
    P = jig.Param
    c = dataclasses.replace(c, throat_radius=P("throat", 7.6, bounds=(7.0, 8.2)),
                            exit_radius=P("exit", 14.4, bounds=(13.0, 16.0)),
                            length=P("length", 25.0, bounds=(22.0, 28.0)),
                            chamber_radius=P("chamber", 20.0, bounds=(19.0, 21.0)))
    study = chamber(c=c, sym="y", sector=0.5)
    ev = check_gradients(study.analysis(backend), rel=1e-2)
    by = dict(zip([p.name for p in study.design_params()], ev.gradients["thrust"]))
    assert by["throat"] > 0 and by["length"] > 0          # a longer cone diverges less


def test_the_nozzle_must_show_its_throat_and_exit():
    study = chamber(h=2.0)
    study.constraints[0].response.nozzle.region = jig.Region("front", G.Box((0, 0, 0), (46.5, 99, 99)))
    with pytest.raises(jig.ModelError, match="between the throat and the exit"):
        study.evaluate()


def test_round_trips_json():
    c = sized()
    study = chamber(c=dataclasses.replace(c, exit_radius=jig.Param("exit", c.exit_radius, bounds=(13.0, 16.0))))
    again = jig.from_dict(study.to_dict())
    assert again.to_dict() == study.to_dict()
    assert again.evaluate(gradients=False).responses == study.evaluate(gradients=False).responses
    assert jig.from_dict(c.to_dict()).to_dict() == c.to_dict()


# -- the bell ---------------------------------------------------------------------------------

def cone_wall(expansion, angle=15.0, n=150, arc=0.382):
    a = np.radians(angle)
    start = (arc * np.sin(a), 1 + arc * (1 - np.cos(a)))
    x = np.linspace(start[0], start[0] + (np.sqrt(expansion) - start[1]) / np.tan(a), n)
    return x, start[1] + (x - start[0]) * np.tan(a)


@pytest.fixture(scope="module")
def a1():
    """The A-1 engine's nozzle of Huzel & Huang (NASA SP-125, sample
    calculation 4-3): area ratio 14, 80% of a 15 degree cone."""
    return optimum_bell(14.0, 0.8 * cone_wall(14.0)[0][-1], 1.23)


def test_the_bell_against_the_published_angles(a1):
    """Their chart of Rao's parabolas gives 27.4 degrees at the start and 9.8
    at the exit.  The bell itself turns on a little after the arc."""
    steepest = np.degrees(np.arctan2(*np.diff(a1.wall, axis=0).T[::-1])).max()
    assert a1.start == pytest.approx(26.4, abs=0.1) and steepest == pytest.approx(27.4, abs=0.5)
    assert a1.end == pytest.approx(9.8, abs=0.5)
    np.testing.assert_allclose(a1.wall[-1], (0.8 * cone_wall(14.0)[0][-1], np.sqrt(14.0)), rtol=1e-5)


def test_the_bell_keeps_mass_and_momentum(a1):
    """What leaves through the control surface is what enters and what the
    walls add; the discharge coefficient is that of the transonic flow."""
    assert a1.vacuum_thrust == pytest.approx(a1.from_walls, rel=5e-4)
    assert a1.mass == pytest.approx(0.995, abs=1e-3)
    fine = optimum_bell(14.0, 0.8 * cone_wall(14.0)[0][-1], 1.23, points=100)
    assert fine.from_walls == pytest.approx(a1.from_walls, rel=1e-4) and fine.start == pytest.approx(a1.start, abs=0.05)


def test_no_neighbour_of_the_bell_has_more_thrust(a1):
    """Analysed as a given wall: pushing it out or in loses the same thrust,
    to second order, and a cone of the same length is 1.3% worse."""
    from scipy.interpolate import CubicSpline
    (x0, _), (x1, _) = a1.wall[0], a1.wall[-1]
    wall = CubicSpline(*a1.wall.T, bc_type=((1, np.tan(np.radians(a1.start))), "not-a-knot"))
    s = np.linspace(0, 1, 150) ** 1.5
    x = x0 + (x1 - x0) * s

    def moved(by):
        return thrust_of_wall(x, wall(x) + by * np.sin(np.pi * s) ** 2, 1.23)[0]
    best = moved(0.0)
    assert best == pytest.approx(a1.from_walls, rel=1e-4)
    lost = {by: best - moved(by) for by in (-0.08, -0.04, 0.04, 0.08)}
    assert min(lost.values()) > 1e-4
    assert lost[0.04] == pytest.approx(lost[-0.04], rel=0.1) and lost[0.08] == pytest.approx(4 * lost[0.04], rel=0.15)
    assert thrust_of_wall(*cone_wall(14.0, 18.5645), 1.23)[0] / best - 1 == pytest.approx(-0.0128, abs=1e-3)


def test_a_bell_sized_for_a_thrust():
    c, cone = sized(bell=0.8), sized()
    assert c.expansion == pytest.approx(cone.expansion)
    assert c.length / c.throat_radius == pytest.approx(0.8 * cone.length / cone.throat_radius)
    assert 0.98 < c.flow_factor < 1.0
    x, r = corners(c).T
    assert np.all(np.diff(x) > 0) and r[-1] == pytest.approx(c.exit_radius)
    angle = np.degrees(np.arctan2(np.diff(r), np.diff(x)))
    assert np.abs(np.diff(angle)).max() < 5.1 and angle[-1] == pytest.approx(c.exit_angle)
    again = jig.from_dict(c.to_dict())
    assert corners(again) == pytest.approx(corners(c))
    # 500 N read off the grid, with the factor the flow field gives.
    study = chamber(c=c, sym="y", sector=0.5)
    study.constraints[0].response.factor = c.flow_factor
    assert study.evaluate(gradients=False).responses["thrust"] == pytest.approx(500.0, rel=0.005)
    with pytest.raises(jig.ModelError, match="the shortest is"):
        sized(bell=0.4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_gradients_of_a_bell(backend):
    c = sized(bell=0.8)
    c = dataclasses.replace(c, throat_radius=jig.Param("throat", 7.6, bounds=(7.0, 8.2)),
                            exit_radius=jig.Param("exit", 14.4, bounds=(13.0, 16.0)),
                            length=jig.Param("length", 21.0, bounds=(19.0, 23.0)))
    study = chamber(c=c, sym="y", sector=0.5)
    study.constraints[0].response.factor = c.flow_factor
    check_gradients(study.analysis(backend), rel=1e-2)


def test_body_fitted_thrust():
    """Read off sections of the exact shape, so it does not depend on the
    elements: within 0.2% for the cone and 0.4% for the bell."""
    bell = sized(bell=0.8)
    study = chamber(c=bell, sym="y", sector=0.5)
    study.constraints[0].response.factor = bell.flow_factor
    assert jig.validate(study, size=6.0).responses["thrust"] == pytest.approx(500.0, rel=0.005)
    assert jig.validate(chamber(axis="-x"), size=6.0).responses["thrust"] == pytest.approx(500.0, rel=0.002)
