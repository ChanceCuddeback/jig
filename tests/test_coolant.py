"""Coolant channels: pipe-flow closed forms, energy balance, gradients."""

from dataclasses import dataclass, fields
from typing import ClassVar

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.physics import tet_flow
from jig.physics.correlations import darcy_friction, nusselt

from test_surface import BACKENDS, check_gradients

MAT = jig.Material("alloy", 70_000.0, 0.3, 2700.0, 200.0, thermal=jig.Thermal(167.0, 20e-6))
WATER = jig.Fluid("water, 20 degC", 998.0, 1.0e-3, 0.6, 4180.0, valid=(5.0, 60.0))
L, D = 40.0, 6.0
AROUND = jig.Region("around", G.Difference(G.Box((20, 0, 0), (99, 12.01, 12.01)),
                                           G.Cylinder((20, 0, 0), 5.0, 99.0, axis="x")))


def block(mdot, h=2.0, d=D, off=(0.31, -0.23), conditions=(), sym=None, at=None, **kw):
    """A 12 x 12 x 40 mm block with a channel through it, both ends at the
    domain's faces."""
    body = G.Difference(G.Box((20, 0, 0), (L, 12, 12)), G.Cylinder((20, *off), d * 0.5, 99.0, axis="x"))
    channel = jig.CoolantChannel("c", jig.Region("channel", G.Cylinder((20, 0, 0), 4.5, 99.0, axis="x")),
                                 ((0, *(at or off)), (L, *(at or off))), WATER, mdot, 20.0, 1.0)
    return jig.Study(body, MAT, jig.Domain((0, -8, -8), (L, 8, 8), h, symmetry=sym), [], [],
                     jig.Minimize(jig.Mass()),
                     monitor=[jig.CoolantOutletTemperature("c"), jig.CoolantPressureDrop("c"), jig.MaxTemperature()],
                     conditions=[channel, *(conditions or [jig.HeatSource(AROUND, 500.0)])], **kw)


def pipe(mdot):
    """(film coefficient, pressure drop in MPa) of the round pipe."""
    Re = np.array([4 * mdot / (np.pi * D * 1e-3 * WATER.viscosity)])
    u = mdot / WATER.density / (np.pi / 4 * D ** 2 * 1e-6)
    return (nusselt(Re, WATER.prandtl)[0] * WATER.conductivity / (D * 1e-3),
            darcy_friction(Re)[0] * L / D * 0.5 * WATER.density * u ** 2 * 1e-6)


def test_correlations_match_published_values():
    """Petukhov's friction against Colebrook for a smooth pipe (Moody chart:
    0.0309 at Re 1e4, 0.0180 at 1e5), Gnielinski within 20% of
    Dittus-Boelter for water, and continuity at the transition's ends."""
    f = darcy_friction(np.array([1000.0, 1e4, 1e5]))
    np.testing.assert_allclose(f, [0.064, 0.0309, 0.0180], rtol=0.02)
    Re = np.array([2e4, 1e5])
    np.testing.assert_allclose(nusselt(Re, 5.0), 0.023 * Re ** 0.8 * 5.0 ** 0.4, rtol=0.2)
    for fn in (darcy_friction, lambda r: nusselt(r, 5.0)):
        for edge in (2300.0, 4000.0):
            a, b = fn(np.array([edge * (1 - 1e-9), edge * (1 + 1e-9)]))
            assert a == pytest.approx(b, rel=1e-6)


@pytest.mark.parametrize("mdot", [0.004, 0.05], ids=["laminar", "turbulent"])
def test_the_coolant_takes_exactly_the_heat_put_in(mdot):
    ev = block(mdot).evaluate(gradients=False, backend="numpy")
    assert ev.responses["coolant_outlet[c]"] == pytest.approx(20 + 500 / (mdot * 4180), rel=1e-9)
    assert ev.responses["pressure_drop[c]"] == pytest.approx(pipe(mdot)[1], rel=0.05)


def test_constant_wall_temperature_gives_the_exponential():
    """T_w - T_b falls as exp(-h pi D x / mdot c).  Laminar flow, whose film
    resists 100 times more than the metal between it and the held nodes."""
    mdot = 0.004
    held = [jig.FixedTemperature(AROUND, 100.0)]
    ntu = pipe(mdot)[0] * np.pi * D * L * 1e-6 / (mdot * WATER.specific_heat)
    for h, tol in ((2.0, 0.03), (1.0, 0.015)):
        ev = block(mdot, h, conditions=held).evaluate(gradients=False, backend="numpy")
        assert ev.responses["coolant_outlet[c]"] - 20 == pytest.approx(80 * -np.expm1(-ntu), rel=tol)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mdot", [0.004, 0.0165, 0.05], ids=["laminar", "transition", "turbulent"])
def test_gradients(mdot, backend):
    """Of the wall, the coolant and its pressure, with respect to the bore and
    to its position, with a film outside and thermal stress."""
    d = jig.Param("d", 6.0, bounds=(5.0, 7.0))
    y = jig.Param("y", 0.0, bounds=(-1.0, 1.0))
    outer = jig.Convection(jig.Region("outer", G.Difference(G.Box((20, 0, 0), (99, 99, 99)),
                                                            G.Box((20, 0, 0), (99, 11, 11)))), 400.0, ambient=300.0)
    study = block(mdot, d=d, off=(y, 0.1), at=(0.0, 0.1), conditions=[outer, jig.HeatSource(AROUND, 200.0)])
    near = jig.Region("near", G.box_between((-1, -9, -9), (0.1, 9, 9)))
    study.supports = [jig.Fixed(near)]
    study.monitor = [*study.monitor, jig.MaxVonMises(ignore_near_bcs=3.0)]
    check_gradients(study.analysis(backend), rel=3e-3)


def test_two_channels_in_counterflow():
    """Coolant running the other way warms the other way; each channel's
    heat adds up to what went in."""
    def one(name, y, path):
        region = jig.Region(name, G.Box((20, y, 0), (99, 6.0, 7.0)))
        return jig.CoolantChannel(name, region, path, WATER, 0.01, 20.0)
    body = G.Difference(G.Box((20, 0, 0), (L, 14, 12)), G.union(
        *[G.Cylinder((20, y, 0), 2.0, 99.0, axis="x") for y in (-3.5, 3.5)]))
    heat = jig.HeatSource(jig.Region("top", G.box_between((-1, -9, 5.9), (41, 9, 6.1))), 800.0)
    study = jig.Study(body, MAT, jig.Domain((0, -8, -8), (L, 8, 8), 2.0), [], [], jig.Minimize(jig.Mass()),
                      monitor=[jig.CoolantOutletTemperature("a"), jig.CoolantOutletTemperature("b")],
                      conditions=[one("a", -3.5, ((0, -3.5, 0), (L, -3.5, 0))),
                                  one("b", 3.5, ((L, 3.5, 0), (0, 3.5, 0))), heat])
    ev = study.evaluate(gradients=False, backend="numpy")
    out = [ev.responses[f"coolant_outlet[{k}]"] - 20 for k in "ab"]
    assert sum(out) * 0.01 * 4180 == pytest.approx(800.0, rel=1e-9)
    assert out[0] == pytest.approx(out[1], rel=1e-6)         # the part is the same turned around


def test_a_channel_in_the_symmetry_plane_is_half_there():
    full, half = (block(0.05, off=(0.0, 0.3), sym=s).evaluate(gradients=False, backend="numpy")
                  for s in (None, "y"))
    for k in ("coolant_outlet[c]", "pressure_drop[c]"):
        assert half.responses[k] == pytest.approx(full.responses[k], rel=1e-6), k
    assert half.peaks["max_temperature"] == pytest.approx(full.peaks["max_temperature"], rel=1e-6)


def bent():
    """A channel through an L of two 45-degree legs, which the grid does not follow."""
    path = ((-3, -3, 0), (15, 15, 0), (33, -3, 0))
    cut = G.Union([G.Capsule(path[0], path[1], 3.0), G.Capsule(path[1], path[2], 3.0)])
    body = G.Difference(G.Box((15, 8, 0), (30, 22, 12)), cut)
    region = jig.Region("channel", G.Intersection(G.Box((15, 8, 0), (30, 22, 99)), cut.offset(1.2)))
    return jig.Study(body, MAT, jig.Domain((0, -3, -8), (30, 21, 8), 1.0), [], [], jig.Minimize(jig.Mass()),
                      monitor=[jig.CoolantOutletTemperature("c")],
                      conditions=[jig.CoolantChannel("c", region, ((1.5, 1.5, 0), path[1], (28.5, 1.5, 0)),
                                                     WATER, 0.05),
                                  jig.HeatSource(jig.Region("top", G.Box((15, 8, 6), (30, 22, 0.1))), 500.0)])


def test_a_bent_channel_has_the_length_and_area_of_its_path():
    an = bent().analysis("numpy")
    ev = an.run(gradients=False)
    ch = an.solvers[0].channels[0]
    inner = slice(2, -2)
    assert ch.c.length() == pytest.approx(2 * 13.5 * np.sqrt(2))
    straight = np.abs((np.arange(ch.n) + 0.5) * ch.ds - ch.c.length() / 2) > 5
    np.testing.assert_allclose(ch.area[inner][straight[inner]], np.pi * 9, rtol=0.06)
    assert ev.responses["coolant_outlet[c]"] == pytest.approx(20 + 500 / (0.05 * 4180), rel=1e-9)


def test_warnings_and_refusals():
    assert any("transition" in w for w in block(0.0165).evaluate(gradients=False).warnings)
    ev = block(0.002).evaluate(gradients=False)
    assert any("leaves the 5 to 60 degC" in w for w in ev.warnings)
    assert "OUTSIDE ITS RANGE" in ev.summary()
    with pytest.raises(jig.ModelError, match="is closed"):
        block(0.05, d=0.5).evaluate()
    study = block(0.05)
    study.monitor = [jig.CoolantOutletTemperature("z")]
    with pytest.raises(jig.ModelError, match="no coolant channel"):
        study.evaluate()
    with pytest.raises(jig.ModelError, match="symmetry plane"):
        block(0.05, off=(-0.31, 0.0), sym="y").evaluate()


def test_round_trips_json():
    study = block(0.05)
    again = jig.from_dict(study.to_dict())
    assert again.to_dict() == study.to_dict()
    assert again.evaluate(gradients=False).responses == study.evaluate(gradients=False).responses


def test_a_region_that_reaches_out_of_the_part_is_reported():
    study = block(0.05)
    assert not [w for w in study.evaluate(gradients=False).warnings if "outside the channel" in w]
    study.conditions[0].region = jig.Region("too big", G.Cylinder((20, 0, 0), 7.5, 99.0, axis="x"))
    assert [w for w in study.evaluate(gradients=False).warnings if "'too big' also takes in space outside" in w]


# -- the body-fitted check ------------------------------------------------------------------------

@pytest.mark.parametrize("mdot", [0.004, 0.05], ids=["laminar", "turbulent"])
def test_body_fitted_channel(mdot):
    """The heat put in comes out with the coolant, and the bore's area and
    perimeter, and with them the pressure drop, are the pipe's."""
    v = jig.validate(block(mdot), size=3.0)
    assert v.responses["coolant_outlet[c]"] == pytest.approx(20 + 500 / (mdot * 4180), rel=1e-7)
    assert v.responses["pressure_drop[c]"] == pytest.approx(pipe(mdot)[1], rel=2e-3)
    assert not v.not_checked
    assert any("its flow develops" in w for w in v.warnings)


def test_body_fitted_constant_wall_temperature():
    """``test_constant_wall_temperature_gives_the_exponential`` on the mesh."""
    mdot = 0.004
    ntu = pipe(mdot)[0] * np.pi * D * L * 1e-6 / (mdot * WATER.specific_heat)
    v = jig.validate(block(mdot, conditions=[jig.FixedTemperature(AROUND, 100.0)]), size=3.0)
    assert v.responses["coolant_outlet[c]"] - 20 == pytest.approx(80 * -np.expm1(-ntu), rel=0.01)


def test_body_fitted_channel_and_its_mirror_image():
    """A channel beside the symmetry plane stands for two.  The check meshes
    the whole part, and each of the two takes half of the heat."""
    body = G.Difference(G.Box((20, 0, 0), (L, 14, 12)), G.union(
        *[G.Cylinder((20, y, 0), 2.0, 99.0, axis="x") for y in (-3.5, 3.5)]))
    region = jig.Region("right", G.Box((20, 3.5, 0), (99, 6.0, 7.0)))
    study = jig.Study(body, MAT, jig.Domain((0, -8, -8), (L, 8, 8), 2.0, symmetry="y"), [], [],
                      jig.Minimize(jig.Mass()), monitor=[jig.CoolantOutletTemperature("a")],
                      conditions=[jig.CoolantChannel("a", region, ((0, 3.5, 0), (L, 3.5, 0)), WATER, 0.01, 20.0),
                                  jig.HeatSource(jig.Region("top", G.box_between((-1, -9, 5.9), (41, 9, 6.1))), 800.0)])
    rise = 800 / (2 * 0.01 * 4180)
    for found in (study.evaluate(gradients=False), jig.validate(study, size=3.0)):
        assert found.responses["coolant_outlet[a]"] - 20 == pytest.approx(rise, rel=0.01)


def test_body_fitted_bent_channel():
    study = bent()
    found = []
    solve = tet_flow.TetConjugateHeat.solve
    with pytest.MonkeyPatch.context() as m:
        m.setattr(tet_flow.TetConjugateHeat, "solve", lambda s, states: found.append(s.channels[0]) or solve(s, states))
        v = jig.validate(study, size=2.0)
    ch, = found
    straight = np.abs((np.arange(ch.n) + 0.5) * ch.ds - ch.c.length() / 2) > 5
    np.testing.assert_allclose(ch.area[2:-2][straight[2:-2]], np.pi * 9, rtol=0.01)
    assert v.responses["coolant_outlet[c]"] == pytest.approx(20 + 500 / (0.05 * 4180), rel=1e-7)


def test_body_fitted_warnings_and_refusals():
    study = block(0.05)
    study.conditions[0].region = jig.Region("too big", G.Cylinder((20, 0, 0), 7.5, 99.0, axis="x"))
    assert [w for w in jig.validate(study, size=3.0).warnings if "'too big' also takes in space outside" in w]
    study.conditions[0].region = jig.Region("elsewhere", G.Cylinder((20, 0, 0), 1.0, 99.0, axis="x"))
    with pytest.raises(jig.ModelError, match="holds no surface"):
        jig.validate(study, size=3.0)


# -- your own correlations and conditions ------------------------------------------------------

@dataclass(eq=False)
class Finned(jig.CoolantChannel):
    """Twice the smooth pipe's film and friction, as fins might give."""

    kind: ClassVar[str] = "test.Finned"

    def film(self, area, perimeter):
        return 2.0 * super().film(area, perimeter)

    def pressure_drop(self, area, perimeter, length):
        return 2.0 * super().pressure_drop(area, perimeter, length)


def test_a_channel_with_correlations_of_ones_own():
    """Overriding ``film`` and ``pressure_drop`` changes the voxel model and
    the body-fitted check alike, and keeps the gradients exact."""
    def study(cls, h=2.0):
        s = block(0.004, h, conditions=[jig.FixedTemperature(AROUND, 100.0)])
        s.conditions[0] = cls(**{f.name: getattr(s.conditions[0], f.name) for f in fields(jig.CoolantChannel)})
        return s
    for run in (lambda s: s.evaluate(gradients=False, backend="numpy"), lambda s: jig.validate(s, size=3.0)):
        smooth, finned = (run(study(cls)).responses for cls in (jig.CoolantChannel, Finned))
        # (two meshings of the body-fitted check differ slightly)
        assert finned["pressure_drop[c]"] == pytest.approx(2 * smooth["pressure_drop[c]"], rel=2e-3)
        assert finned["coolant_outlet[c]"] - 20 == pytest.approx(2 * (smooth["coolant_outlet[c]"] - 20), rel=0.05)
    s = study(Finned)
    s.geometry = G.Difference(G.Box((20, 0, 0), (L, 12, 12)),
                              G.Cylinder((20, 0.31, -0.23), jig.Param("r", 3.0, bounds=(2.5, 3.5)), 99.0, axis="x"))
    check_gradients(s.analysis("numpy"), rel=3e-3)


def test_a_condition_no_physics_reads_is_refused():
    """A condition that names jig's heat conduction but is none of its own is
    refused on both models, never left out."""
    from jig.physics.base import Condition

    @dataclass(eq=False)
    class Heater(Condition):
        physics: ClassVar[str] = "HeatConduction"
        kind: ClassVar[str] = "test.Heater"
        region: jig.Region
        power: float

    study = block(0.05)
    study.conditions.append(Heater(AROUND, 1e6))
    for run in (lambda: study.evaluate(gradients=False), lambda: jig.validate(study, size=3.0)):
        with pytest.raises(jig.ModelError, match="names HeatConduction, which does not read it"):
            run()

