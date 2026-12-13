"""Steady heat conduction and thermal stress on the voxel grid: closed-form
references, gradients, symmetry, load cases, inclusions and refusals."""

import dataclasses

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.backends import JaxBackend

needs_jax = pytest.mark.skipif(not JaxBackend.is_available(), reason="JAX not installed")

E, NU, ALPHA, K = 70_000.0, 0.3, 23e-6, 167.0
MAT = jig.Material("test alloy", E, NU, 2700.0, 200.0, thermal=jig.Thermal(K, ALPHA))
L, B, D = 40.0, 8.0, 8.0
EVERYWHERE = jig.Region("everywhere", G.box_between((-9, -9, -9), (99, 99, 99)))


def box(name, lo, hi):
    return jig.Region(name, G.box_between(lo, hi))


def bar(h, o, conditions, monitor, supports=(), **kw):
    """A 40 x 8 x 8 mm bar along x, its sides ``o`` off the grid planes and
    clear of the domain, whose boundary would cost them half their fill."""
    return jig.Study(
        G.box_between((0, o, o), (L, o + B, o + D)), kw.pop("material", MAT),
        jig.Domain((0, -2, -2), (L, B + 2, D + 2), h), list(supports), [],
        jig.Minimize(jig.Mass()), monitor=list(monitor), conditions=list(conditions), **kw)


def end(x, o, name):
    """The nodes of the bar's end face at ``x``."""
    e = 1e-3
    return box(name, (x - 0.1, o - e, o - e), (x + 0.1, o + B + e, o + D + e))


# -- conduction ------------------------------------------------------------------------

@pytest.mark.parametrize("o", [0.0, 0.45], ids=["aligned", "cut"])
def test_bar_carries_heat_like_fouriers_law(o):
    """10 W through the bar into a film: the cold face sits q / (h A) above
    ambient, exactly, and the hot face q L / (k A) above that, within 1.5%."""
    cold, hot = end(0, o, "cold"), end(L, o, "hot")
    study = bar(1.0, o, [jig.HeatSource(hot, 10.0), jig.Convection(cold, 5000.0, B * D, 15.0)],
                [jig.MeanTemperature(cold), jig.MeanTemperature(hot), jig.MaxTemperature()])
    ev = study.evaluate(gradients=False)
    t_cold, t_hot = ev.responses["mean_temperature[cold]"], ev.responses["mean_temperature[hot]"]
    assert t_cold == pytest.approx(15.0 + 10.0 / (5000.0 * B * D * 1e-6), rel=1e-9)
    assert t_hot - t_cold == pytest.approx(1000 * 10.0 * L / (K * B * D), rel=0.015)
    assert t_hot <= ev.peaks["max_temperature"] < 1.15 * t_hot
    assert "von_mises" not in ev.fields and set(ev.states) == {"temperature"}


def test_orthotropic_conductivity_follows_the_material_axes():
    """Between two held faces the mid-plane flux is k_x grad T: with a film
    in series the split of the temperature drop gives k_x."""
    k = (2.0, 0.7, 0.3)
    mat = jig.OrthotropicMaterial("ortho", E=(4000.0, 2500.0, 1500.0), nu=(0.35, 0.3, 0.4),
                                  G=(1200.0, 250.0, 600.0), density=1250.0, strength=(40.0, 25.0, 15.0),
                                  shear_strength=(20.0, 10.0, 12.0), thermal=jig.Thermal(k, (1e-5, 2e-5, 3e-5)))
    for raster, build, kx in [("x", "z", k[0]), ("y", "z", k[1]), ("y", "x", k[2])]:
        cold, hot = end(0, 0, "cold"), end(L, 0, "hot")
        study = bar(2.0, 0.0, [jig.FixedTemperature(hot, 100.0), jig.Convection(cold, 50.0, B * D, 0.0)],
                    [jig.MeanTemperature(cold)], material=mat.oriented(raster, build))
        t = study.evaluate(gradients=False).responses["mean_temperature[cold]"]
        film, wall = 1 / 50.0e-6, L / (kx * 1e-3)            # mm^2 K / W
        assert t == pytest.approx(100.0 * film / (film + wall), rel=0.015)
    alpha = mat.oriented("y", "x").thermal_properties()[1]
    np.testing.assert_allclose(alpha, [3e-5, 1e-5, 2e-5, 0, 0, 0])


def test_composite_wall_puts_an_inclusion_in_series():
    """The middle 10 mm is another metal: resistances add.  A sub-cell that
    both metals share conducts as their mean, which shortens the resistive
    one by about half a sub-cell at each face: 4.8% low at 1 mm, halving
    with the grid."""
    steel = jig.Material("steel", 200_000.0, 0.3, 7850.0, 400.0, thermal=jig.Thermal(16.0, 12e-6))
    cold, hot = end(0, 0, "cold"), end(L, 0, "hot")
    plug = jig.Inclusion("plug", G.box_between((10, 0, 0), (20, B, D)), steel)
    body = G.Difference(G.box_between((0, 0, 0), (L, B, D)), G.box_between((10, -5, -5), (20, 20, 20)))
    errors = []
    for h in (1.0, 0.5):
        study = bar(h, 0.0, [jig.HeatSource(hot, 1.0), jig.FixedTemperature(cold, 0.0)],
                    [jig.MeanTemperature(hot)], inclusions=[plug])
        t = dataclasses.replace(study, geometry=body).evaluate(gradients=False).responses
        errors.append(t["mean_temperature[hot]"] / (1000 * (30 / K + 10 / 16.0) / (B * D)) - 1)
    assert abs(errors[0]) < 0.06 and abs(errors[1]) < 0.6 * abs(errors[0]), errors


# -- thermal stress -----------------------------------------------------------------------

def axial_supports(o, hold_far_end):
    """The near end held along x, and just enough to stop the rigid motions."""
    at = lambda name, p, dofs: jig.Fixed(jig.Region(name, G.Sphere(p, 0.9)), dofs)
    c = (o + B / 2, o + D / 2)
    out = [jig.Fixed(end(0, o, "near"), "x"), at("p1", (0.0, *c), "yz"), at("p2", (0.0, o + B, c[1]), "z")]
    return out + ([jig.Fixed(end(L, o, "far"), "x")] if hold_far_end else [])


MIDDLE = G.box_between((14, -9, -9), (26, 99, 99))


@pytest.mark.parametrize("o", [0.0, 0.45], ids=["aligned", "cut"])
def test_uniform_heating_free_and_held(o):
    """100 K hotter everywhere: a free bar grows by alpha dT L with no
    stress, one held between walls carries E alpha dT."""
    heat = [jig.FixedTemperature(EVERYWHERE, 120.0)]
    far = end(L, o, "far")
    free = bar(1.0, o, heat, [jig.MaxVonMises(within=MIDDLE), jig.Displacement(far, (1, 0, 0), name="growth")],
               axial_supports(o, False)).evaluate(gradients=False)
    sigma = E * ALPHA * 100.0
    assert free.responses["growth"] == pytest.approx(ALPHA * 100.0 * L, rel=1e-3)
    assert free.peaks["max_von_mises"] < 1e-4 * sigma
    held = bar(1.0, o, heat, [jig.MaxVonMises(within=MIDDLE), jig.ReactionForce(far, (1, 0, 0), name="push")],
               axial_supports(o, True)).evaluate(gradients=False)
    assert held.peaks["max_von_mises"] == pytest.approx(sigma, rel=0.01)
    assert held.responses["push"] == pytest.approx(sigma * B * D, rel=0.015)


def test_stress_free_temperature_is_configurable():
    held = bar(2.0, 0.0, [jig.FixedTemperature(EVERYWHERE, 120.0)], [jig.MaxVonMises(within=MIDDLE)],
               axial_supports(0.0, True), physics=[jig.Elasticity(stress_free_temperature=120.0)])
    assert held.evaluate(gradients=False).peaks["max_von_mises"] < 1e-6


@pytest.mark.parametrize("o", [0.0, 0.45], ids=["aligned", "cut"])
def test_gradient_through_the_depth_bends_a_free_bar(o):
    """T linear through the depth: curvature alpha dT / d, so the free end
    drops by alpha dT L^2 / (2 d) relative to the near end.  The temperature
    is held on grid layers inside the bar, ``d`` apart."""
    z0, z1 = np.ceil(o), np.floor(o + D)
    hot = box("top", (-9, -9, z1 - 1e-3), (99, 99, 99))
    cold = box("bottom", (-9, -9, -9), (99, 99, z0 + 1e-3))
    if o:      # only layers z0 and z1: the cut cells outside them follow
        hot = box("top", (-9, -9, z1 - 1e-3), (99, 99, z1 + 1e-3))
        cold = box("bottom", (-9, -9, z0 - 1e-3), (99, 99, z0 + 1e-3))
    far = end(L, o, "far")
    ev = bar(1.0, o, [jig.FixedTemperature(cold, -30.0), jig.FixedTemperature(hot, 70.0)],
             [jig.Displacement(far, (0, 0, -1), name="drop")], axial_supports(o, False)
             ).evaluate(gradients=False)
    assert ev.responses["drop"] == pytest.approx(ALPHA * 100.0 * L ** 2 / (2 * (z1 - z0)), rel=0.05)


def test_held_bar_with_a_gradient_converges_to_E_alpha_dT_over_2():
    errors = []
    for h in (2.0, 1.0):
        hot, cold = box("top", (-9, -9, D - 1e-3), (99, 99, 99)), box("bottom", (-9, -9, -9), (99, 99, 1e-3))
        ev = bar(h, 0.0, [jig.FixedTemperature(cold, -30.0), jig.FixedTemperature(hot, 70.0)],
                 [jig.MaxVonMises(within=MIDDLE)], axial_supports(0.0, True)).evaluate(gradients=False)
        errors.append(ev.peaks["max_von_mises"] / (E * ALPHA * 50.0) - 1)
    assert abs(errors[1]) < 0.06 and abs(errors[1]) < abs(errors[0]) < 0.10, errors


# -- gradients -------------------------------------------------------------------------------

def bracket(symmetry=None, cases=False, inclusion=False, h=2.5):
    """A heated, loaded block with a hole: every response that can read a
    temperature, on a design that nothing lines up with."""
    t = jig.Param("t", 9.37, bounds=(6, 14))
    r = jig.Param("r", 3.11, bounds=(1, 5))
    body = G.Difference(G.Box((20.0, 10.0, 10.0), (40.0, 16.0, t)),
                        G.Cylinder((20.0, 10.0, 10.0), r, 60.0, axis="y"))
    wall = box("wall", (-1, -1, -1), (0.1, 21, 21))
    upper = box("upper", (-1, -1, 11), (0.1, 21, 21))      # half the wall: a share statics does not fix
    tip = box("tip", (39.9, 3, 6), (41, 17, 14))
    a, b = ("a", "b") if cases else ("", "")
    loads = [jig.Force(tip, (0, 0, -100.0), case=a)]
    conditions = [jig.HeatSource(tip, 20.0, case=a), jig.FixedTemperature(wall, 35.0),
                  jig.Convection(box("top", (15, 3, 12), (25, 17, 15)), 800.0, 100.0, 22.0)]
    if cases:
        loads.append(jig.Force(tip, (50.0, 0, 0), case=b))
        conditions.append(jig.HeatSource(tip, -4.0, case=b))
    monitor = [jig.MeanTemperature(tip, case=a, name="mean"), jig.MaxTemperature(), jig.Compliance(),
               jig.Displacement(tip, (0, 0, -1), case=a, name="drop"), jig.MaxVonMises(ignore_near_bcs=3.0),
               jig.MaxFailureIndex(), jig.ReactionForce(upper, (1, 0, 0), case=a, name="pull")]
    inclusions = []
    if inclusion:
        brass = jig.Material("brass", 97_000.0, 0.31, 8500.0, 124.0, thermal=jig.Thermal(115.0, 20.5e-6))
        inclusions = [jig.Inclusion("insert", G.Cylinder((8.0, 10.0, 10.0), 2.6, 6.0, axis="z"), brass)]
    return jig.Study(body, MAT, jig.Domain((0, 0, 0), (40, 20, 20), h, symmetry=symmetry),
                     [jig.Fixed(wall)], loads, jig.Minimize(jig.Mass()), monitor=monitor,
                     conditions=conditions, inclusions=inclusions)


VARIANTS = [{}, {"symmetry": "y"}, {"cases": True}, {"inclusion": True}]
IDS = ["plain", "symmetry", "cases", "inclusion"]


@pytest.mark.parametrize("kw", VARIANTS, ids=IDS)
def test_parameter_gradients_match_finite_differences(kw):
    an = bracket(**kw).analysis("numpy")
    x = {p.name: p.value + 0.0137 * (p.bounds[1] - p.bounds[0]) for p in an.study.design_params()}
    ev = an.run(x)
    for j, p in enumerate(an.study.design_params()):
        eps = 1e-5 * (p.bounds[1] - p.bounds[0])
        hi = an.run({**x, p.name: x[p.name] + eps}, gradients=False).responses
        lo = an.run({**x, p.name: x[p.name] - eps}, gradients=False).responses
        for label, g in ev.gradients.items():
            fd = (hi[label] - lo[label]) / (2 * eps)
            assert g[j] == pytest.approx(fd, rel=1e-3, abs=1e-6 * abs(ev.responses[label])), (label, p.name)


@pytest.mark.parametrize("kw", VARIANTS, ids=IDS)
def test_density_gradients_match_finite_differences(kw):
    an = bracket(**kw).analysis("numpy")
    rng = np.random.default_rng(3)
    rho = rng.uniform(0.3, 0.9, an.discretization.grid.n_elements)
    v = rng.standard_normal(rho.size)
    ev = an.run_density(rho)
    eps = 1e-5
    hi = an.run_density(rho + eps * v, gradients=False).responses
    lo = an.run_density(rho - eps * v, gradients=False).responses
    for label, g in ev.gradients.items():
        assert g @ v == pytest.approx((hi[label] - lo[label]) / (2 * eps), rel=1e-4,
                                      abs=1e-7 * abs(ev.responses[label])), label


@needs_jax
@pytest.mark.parametrize("kw", VARIANTS, ids=IDS)
def test_jax_matches_numpy(kw):
    """Elasticity runs natively in JAX, conduction and its responses on the
    host: values, peaks, fields and gradients agree on every path."""
    study = bracket(**kw)
    a, b = study.analysis("numpy"), study.analysis("jax")
    d = a.discretization
    rho = 0.5 + 0.3 * np.sin(0.37 * d.centers[:, 0] + 0.2 * d.centers[:, 1])
    phi = study.geometry.evaluate(d.sub_points)
    for run in (lambda an: an.run(), lambda an: an.run_density(rho), lambda an: an.run_sdf(phi, study.geometry)):
        ea, eb = run(a), run(b)
        assert set(ea.fields) == set(eb.fields) == {"rho", "von_mises", "failure_index", "temperature"}
        for label in ea.responses:
            assert eb.responses[label] == pytest.approx(ea.responses[label], rel=1e-7), label
            np.testing.assert_allclose(eb.gradients[label], ea.gradients[label], rtol=1e-5,
                                       atol=1e-7 * np.abs(ea.gradients[label]).max(), err_msg=label)
        for label in ea.peaks:
            assert eb.peaks[label] == pytest.approx(ea.peaks[label], rel=1e-7), label
        for name in ea.fields:
            np.testing.assert_allclose(eb.fields[name], ea.fields[name], err_msg=name,
                                       atol=1e-7 * np.abs(ea.fields[name]).max())
        for name in ea.states:
            np.testing.assert_allclose(eb.states[name], ea.states[name], atol=1e-7 * np.abs(ea.states[name]).max())


@needs_jax
def test_iterative_jax_solver_takes_the_thermal_load():
    study = bracket()
    a, b = study.evaluate(backend="numpy"), study.evaluate(backend="jax-cg")
    for label in a.responses:
        assert b.responses[label] == pytest.approx(a.responses[label], rel=1e-5), label
        np.testing.assert_allclose(b.gradients[label], a.gradients[label], rtol=1e-4, err_msg=label)


# -- symmetry, cases, calibration -----------------------------------------------------------------

def test_symmetry_matches_the_full_part():
    half, full = bracket("y").evaluate(gradients=False), bracket().evaluate(gradients=False)
    for label in set(full.responses) - {"max_temperature", "max_von_mises", "max_failure_index"}:
        assert half.responses[label] == pytest.approx(full.responses[label], rel=1e-7), label
    for label, peak in full.peaks.items():
        assert half.peaks[label] == pytest.approx(peak, rel=1e-6), label


def test_one_sided_heat_is_refused_with_symmetry():
    study = bracket("y")
    side = jig.HeatSource(box("side", (10, 16, 5), (15, 18.1, 15)), 1.0)
    study.conditions.append(side)
    with pytest.raises(jig.ModelError, match="mirror-symmetric"):
        study.analysis("numpy")


def test_a_condition_without_a_case_holds_in_every_case():
    """One steady heat flow under two load cases: the same temperatures in
    both, from one solve, and each case as if it were alone."""
    study = bracket(cases=True)
    study.conditions = [jig.HeatSource(c.region, 20.0) if isinstance(c, jig.HeatSource) else c
                        for c in study.conditions[:3]]
    both = study.evaluate(gradients=False)
    np.testing.assert_array_equal(both.states["temperature"][0], both.states["temperature"][1])
    alone = bracket().evaluate(gradients=False)
    assert both.responses["drop"] == pytest.approx(alone.responses["drop"], rel=1e-9)
    assert both.responses["mean"] == pytest.approx(alone.responses["mean"], rel=1e-9)


def test_calibration_makes_the_aggregate_the_peak():
    """``verify`` reports the true peak temperature, not its P-norm."""
    ev = jig.verify(bracket(), {}, 2.5, "numpy")
    assert ev.responses["max_temperature"] == ev.peaks["max_temperature"]
    hottest = ev.states["temperature"].max()
    assert ev.peaks["max_temperature"] == pytest.approx(hottest, rel=0.02)


def test_optimize_meets_a_temperature_limit():
    """A thinner block runs hotter: least mass puts it on the limit."""
    study = bracket()
    start = jig.verify(study, {}, 2.5, "numpy").responses["max_temperature"]
    limit = start + 8.0
    study = dataclasses.replace(study, constraints=[jig.MaxTemperature(name="hot") <= limit], monitor=[])
    result = jig.optimize(study, verbose=False)
    assert result.feasible(0.01)
    assert result.final.responses["mass"] < result.initial.responses["mass"]
    assert result.final.responses["hot"] == pytest.approx(limit, rel=0.01)


def test_a_shape_that_cuts_the_heat_off_fails_its_load_path():
    d = bracket().analysis("numpy").discretization
    rho = np.ones(d.grid.n_elements)
    assert d.unsupported_loads(rho) == 0
    rho[np.abs(d.centers[:, 0] - 30.0) < 2] = 0.0      # between the film and the heated tip
    assert d.unsupported_loads(rho) > 0


# -- the body-fitted check -----------------------------------------------------------------------------

def test_validate_conducts_and_expands_like_the_closed_forms():
    """Heat through the bar into a film, the bar free to grow: Fourier's law
    along the axis and alpha int(T - T0) dx of growth."""
    cold, hot = end(0, 0.0, "cold"), end(L, 0.0, "hot")
    study = bar(1.0, 0.0, [jig.HeatSource(hot, 10.0), jig.Convection(cold, 5000.0, B * D, 15.0)],
                [jig.MeanTemperature(cold), jig.MeanTemperature(hot), jig.MaxTemperature(),
                 jig.Displacement(hot, (1, 0, 0), name="growth"), jig.MaxVonMises(within=MIDDLE)],
                [jig.Fixed(cold, "x"), jig.Fixed(box("y", (-1, -0.01, -0.01), (0.1, 0.01, D + 0.01)), "y"),
                 jig.Fixed(box("z", (-1, -0.01, -0.01), (0.1, B + 0.01, 0.01)), "z")])
    v = jig.validate(study, size=3.0)
    t_cold = 15.0 + 10.0 / (5000.0 * B * D * 1e-6)
    t_hot = t_cold + 1000 * 10.0 * L / (K * B * D)
    assert v.responses["mean_temperature[cold]"] == pytest.approx(t_cold, rel=2e-3)
    assert v.responses["mean_temperature[hot]"] == pytest.approx(t_hot, rel=2e-3)
    assert v.peaks["max_temperature"] == pytest.approx(t_hot, rel=5e-3)
    assert v.responses["growth"] == pytest.approx(ALPHA * L * ((t_cold + t_hot) / 2 - 20.0), rel=0.01)
    # A linear field strains freely; only the held face, which would dish, resists it.
    assert v.responses["max_von_mises"] < 0.01 * E * ALPHA * (t_hot - t_cold)
    assert not v.not_checked
    vertices, _, fields = v.surface_fields()
    assert set(fields) == {"von_mises", "temperature"} and len(fields["temperature"]) == len(vertices)


def test_validate_agrees_with_the_grid_on_a_held_hot_bar():
    """Held at both ends and heated evenly: -E alpha dT away from the ends."""
    conditions = [jig.FixedTemperature(EVERYWHERE, 70.0)]
    study = bar(1.0, 0.0, conditions, [jig.MaxVonMises(within=MIDDLE)], axial_supports(0.0, True))
    v = jig.validate(study, size=3.0)
    assert v.peaks["max_von_mises"] == pytest.approx(E * ALPHA * 50.0, rel=0.01)


def test_a_study_of_heat_alone_needs_no_supports():
    study = bar(2.0, 0.0, [jig.HeatSource(end(L, 0, "hot"), 10.0), jig.FixedTemperature(end(0, 0, "cold"), 20.0)],
                [jig.MaxTemperature()])
    v = jig.validate(study, size=4.0)
    assert set(v.surface_fields()[2]) == {"temperature"} and np.isnan(v.surface()[2]).all()
    assert v.peaks["max_temperature"] == pytest.approx(20 + 1000 * 10.0 * L / (K * B * D), rel=5e-3)


# -- declarations ------------------------------------------------------------------------------------

def test_a_thermal_study_round_trips_through_json():
    study = bracket(inclusion=True)
    study.physics = [jig.Elasticity(stress_free_temperature=25.0), jig.HeatConduction(penal=2.0)]
    again = jig.from_dict(study.to_dict())
    assert again.to_dict() == study.to_dict()
    assert again.evaluate(gradients=False).responses == study.evaluate(gradients=False).responses


def test_refusals():
    study = bracket()
    cold = lambda **kw: dataclasses.replace(study, **kw).analysis("numpy")
    with pytest.raises(jig.ModelError, match="thermal"):
        cold(material=jig.Material("bare", E, NU, 2700.0, 200.0))
    with pytest.raises(jig.ModelError, match="nowhere to send the heat"):
        cold(conditions=study.conditions[:1])
    with pytest.raises(jig.ModelError, match="temperature"):
        cold(conditions=[])                        # responses read a temperature nobody provides
    with pytest.raises(jig.ModelError, match="already held"):
        cold(conditions=study.conditions + [jig.FixedTemperature(EVERYWHERE, 1.0)])
    with pytest.raises(jig.ModelError, match="case=..."):
        bracket(cases=True).__class__(**{**vars(bracket(cases=True)), "monitor": [
            jig.MeanTemperature(EVERYWHERE)]}).analysis("numpy")
    with pytest.raises(jig.ModelError, match="one conductivity"):
        jig.Material("iso", E, NU, 2700.0, 200.0, thermal=jig.Thermal((1.0, 2.0, 3.0)))


# -- strength that falls with temperature ------------------------------------------------------

def softening_bar(strength, **kw):
    """Held at 20 and 220 deg C at its ends and pulled along x."""
    mat = dataclasses.replace(MAT, thermal=jig.Thermal(K, 0.0, strength=strength))
    far = end(L, 0.0, "far")
    return bar(2.0, 0.0, [jig.FixedTemperature(end(0, 0.0, "near"), 20.0), jig.FixedTemperature(far, 220.0)],
               [jig.MaxFailureIndex(within=MIDDLE), jig.MaxVonMises(within=MIDDLE)],
               axial_supports(0.0, False), material=mat, **kw) , far


def test_the_failure_index_is_over_the_strength_left():
    """Even tension, hotter along the bar: the index peaks at the hot end of
    the region read, 26 mm along, where 145 to 150 deg C leave 0.69 to 0.7."""
    study, far = softening_bar(((20.0, 1.0), (100.0, 0.9), (200.0, 0.5)))
    study.loads = [jig.Force(far, (6400.0, 0, 0))]
    ev = study.evaluate(gradients=False, backend="numpy")
    ratio = ev.peaks["max_failure_index"] / (ev.peaks["max_von_mises"] / MAT.yield_strength)
    assert ratio == pytest.approx(1 / (0.9 - 0.4 * 0.5), rel=0.03)
    # The recorded field is over the strength left too, and so is the body-fitted one.
    T = ev.fields["temperature"]
    left = np.interp(T, (20.0, 100.0, 200.0), (1.0, 0.9, 0.5))
    in_part = ev.fields["rho"] > 0.5
    np.testing.assert_allclose((ev.fields["failure_index"] * left * MAT.yield_strength)[in_part],
                               ev.fields["von_mises"][in_part], rtol=0.05)
    assert any("the end of the material's table" in w for w in ev.warnings)      # 220 > 200
    v = jig.validate(study, size=3.0)
    n = {k: v.surface_fields()[2][k] for k in ("failure_index", "temperature", "von_mises")}
    np.testing.assert_allclose(n["failure_index"] * MAT.yield_strength * np.interp(
        n["temperature"], (20.0, 100.0, 200.0), (1.0, 0.9, 0.5)), n["von_mises"], rtol=1e-9)
    assert v.responses["max_failure_index"] == pytest.approx(ev.peaks["max_failure_index"], rel=0.05)
    cold, far = softening_bar(None)
    cold.loads = [jig.Force(far, (6400.0, 0, 0))]
    ev = cold.evaluate(gradients=False, backend="numpy")
    assert any("one strength at every temperature" in w for w in ev.warnings)
    with pytest.raises(jig.ModelError, match="increasing temperatures"):
        jig.Thermal(1.0, strength=((100.0, 1.0), (50.0, 0.5)))


@pytest.mark.parametrize("backend", ["numpy", pytest.param("jax", marks=needs_jax)])
@pytest.mark.parametrize("ortho", [False, True])
def test_gradients_with_falling_strength(backend, ortho):
    from test_surface import check_gradients
    b = jig.Param("b", 8.0, bounds=(6.0, 9.5))
    study, far = softening_bar(((20.0, 1.0), (300.0, 0.3)))
    study.geometry = G.Difference(G.Box((L / 2, 4, 4), (L, b, 8.0)), G.Cylinder((20, 4, 4), b * 0.2, 99))
    study.loads = [jig.Force(far, (6400.0, 0, 0))]
    study.conditions.append(jig.HeatSource(box("middle", (19, 0, 0), (21, 8, 8)), 30.0))
    if ortho:
        study.material = jig.OrthotropicMaterial(
            "ortho", E=(4000.0, 2500.0, 1500.0), nu=(0.35, 0.3, 0.4), G=(1200.0, 250.0, 600.0), density=1250.0,
            strength=(40.0, 25.0, 15.0), shear_strength=(20.0, 10.0, 12.0), compressive_strength=(50., 40., 30.),
            thermal=jig.Thermal((20.0, 7.0, 3.0), (1e-5, 2e-5, 3e-5), strength=((20.0, 1.0), (900.0, 0.3))))
    check_gradients(study.analysis(backend), rel=3e-3)
    an = study.analysis(backend)
    rng = np.random.default_rng(1)
    rho = rng.uniform(0.3, 0.9, an.discretization.grid.n_elements)
    v = rng.standard_normal(rho.size)
    g = an.run_density(rho).gradients["max_failure_index"]
    hi, lo = (an.run_density(rho + s * 1e-5 * v, gradients=False).responses["max_failure_index"] for s in (1, -1))
    assert g @ v == pytest.approx((hi - lo) / 2e-5, rel=1e-4)
