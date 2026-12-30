"""Regions, ``within`` shapes and inclusions are fixed on the grid when an
analysis is prepared, so a Param that moves cannot place them: jig refuses
instead of leaving them behind.

Before this check a 10 x 10 mm aluminium arm of length L (20 mm, bounds 15
to 38), with 200 N on a tip region built from L, read a deflection of
0.0112 mm at L = 35, the load still at 20; with the region at 35 it reads
0.0538 mm (2.5 mm grid)."""

import dataclasses

import pytest

import jig
from jig import geometry as G

AL, STEEL = jig.materials.AL6061_T6, jig.Material("steel", E=200e3, nu=0.3, density=7850,
                                                  yield_strength=250)
BACKENDS = ["numpy", pytest.param("jax", marks=pytest.mark.skipif(
    not jig.JaxBackend.is_available(), reason="jax not installed"))]
PLACES = ["support", "load", "displacement", "reaction", "within", "inclusion"]
NAMED = {"support": "support region 'root'", "load": "load region 'tip'",
         "displacement": "response 'sag'", "reaction": "response 'pull'",
         "within": "response 'stress'", "inclusion": "inclusion 'pin'"}


def bounded(name="L"):
    return jig.Param(name, 20.0, bounds=(15.0, 38.0))


def arm(length=20.0, **at) -> jig.Study:
    """A 10 x 10 mm arm of ``length`` along x.  ``at`` gives the x (mm) that
    places each shape of ``PLACES``; by default a plain number."""
    x = {"support": 0.0, "load": 20.0, "displacement": 20.0, "reaction": 0.0,
         "within": 20.0, "inclusion": 20.0, **at}

    def face(name, x):
        return jig.Region(name, G.box_between((x - 0.5, 0, 0), (x + 0.5, 10, 10)))

    return jig.Study(
        geometry=G.box_between((0, 0, 0), (length, 10, 10)), material=AL,
        domain=jig.Domain((0, 0, 0), (40, 10, 10), voxel=5.0),
        supports=[jig.Fixed(face("root", x["support"]))],
        loads=[jig.Force(face("tip", x["load"]), (0, 0, -100))],
        objective=jig.Minimize(jig.Mass()),
        constraints=[jig.Displacement(face("end", x["displacement"]), name="sag") <= 1.0],
        monitor=[jig.ReactionForce(face("held", x["reaction"]), name="pull"),
                 jig.MaxVonMises(name="stress",
                                 within=G.box_between((0, 0, 0), (x["within"], 10, 10)))],
        inclusions=[jig.Inclusion("pin", G.box_between((10, 0, 0), (x["inclusion"], 5, 5)), STEEL)])


# A support or reaction stands at x = 0, the other shapes at x = L.
def placed(place, p):
    return p - 20.0 if place in ("support", "reaction") else p


# -- bounded Params ---------------------------------------------------------------

@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("place", PLACES)
def test_a_design_variable_cannot_place_what_is_fixed_on_the_grid(backend, place):
    L = bounded()
    with pytest.raises(jig.ModelError, match=f"Param 'L'.*{NAMED[place]}.*unbounded Param"):
        arm(L, **{place: placed(place, L)}).analysis(backend)


def test_the_objective_is_checked_too():
    L, study = bounded(), arm()
    study.objective = jig.Maximize(jig.Displacement(arm(load=L).loads[0].region, name="far"))
    with pytest.raises(jig.ModelError, match="Param 'L'.*response 'far'"):
        study.analysis()


def test_a_bounded_param_only_in_a_region_is_refused():
    """It is no design variable (``design_params`` reads the geometry), so
    nothing would ever have moved it."""
    study = arm(load=bounded("reach"))
    assert not study.design_params()
    with pytest.raises(jig.ModelError, match="Param 'reach'.*load region 'tip'"):
        study.analysis()
    with pytest.raises(jig.ModelError, match="Param 'reach'.*load region 'tip'"):
        jig.optimize(study, verbose=False)     # not "no design parameters"


def test_all_offenders_are_named_at_once():
    L, a = bounded(), bounded("a")
    with pytest.raises(jig.ModelError) as e:
        arm(L, load=L, displacement=L, inclusion=a).analysis()
    for text in ("Param 'L'", "load region 'tip'", "response 'sag'", "Param 'a'", "inclusion 'pin'"):
        assert text in str(e.value)


def test_params_are_matched_by_name():
    """An unbounded Param does not hide that the geometry's of that name moves."""
    with pytest.raises(jig.ModelError, match="Param 'L'.*load region 'tip'"):
        arm(bounded(), load=jig.Param("L", 20.0)).analysis()
    with pytest.raises(jig.ModelError, match="two values.*'L'.*load region 'tip'"):
        arm(jig.Param("L", 20.0), load=jig.Param("L", 25.0)).analysis()


def test_optimize_refuses_before_the_first_iteration():
    L, events = bounded(), []
    with pytest.raises(jig.ModelError, match="Param 'L'.*load region 'tip'"):
        jig.optimize(arm(L, load=L), verbose=False, on_event=events.append)
    assert not [e for e in events if e.type in ("run.started", "evaluation")]


# -- unbounded Params -------------------------------------------------------------

def unbounded_arm(length=20.0):
    """Every shape placed by one unbounded Param that the geometry shares."""
    p = jig.Param("L", length)
    return arm(p, **{k: placed(k, p) for k in PLACES})


@pytest.mark.parametrize("backend", BACKENDS)
def test_an_unbounded_param_equals_the_plain_number(backend):
    a, b = (s.evaluate(gradients=False, backend=backend) for s in (unbounded_arm(), arm()))
    assert a.responses == b.responses and a.peaks == b.peaks


@pytest.mark.parametrize("backend", BACKENDS)
def test_moving_a_regions_param_through_values_is_refused(backend):
    an = unbounded_arm().analysis(backend)
    with pytest.raises(jig.ModelError, match="'L' to 35.*load region 'tip'.*20"):
        an.run({"L": 35.0}, gradients=False)
    same = an.run({"L": 20}, gradients=False)        # the same value, as an int
    assert same.responses == an.run(gradients=False).responses


def test_evaluate_and_verify_refuse_to_move_a_region():
    study = unbounded_arm()
    with pytest.raises(jig.ModelError, match="'L' to 35"):
        study.evaluate({"L": 35.0})
    with pytest.raises(jig.ModelError, match="'L' to 35"):
        jig.verify(study, {"L": 35.0}, 5.0)
    assert jig.verify(study, study.initial_values(), 5.0).responses["sag"] > 0


def test_a_param_used_only_in_a_region_cannot_be_moved_either():
    with pytest.raises(jig.ModelError, match="'reach' to 15.*load region 'tip'"):
        arm(load=jig.Param("reach", 20.0)).evaluate({"reach": 15.0})


def test_optimize_runs_with_an_unbounded_param_in_a_region():
    """``optimize`` and its check pass every geometry Param's value."""
    p, t = jig.Param("L", 20.0), jig.Param("t", 8.0, bounds=(6.0, 10.0))
    study = arm(p, load=p, displacement=p)
    study.geometry = G.box_between((0, 0, 0), (p, 10, t))
    res = jig.optimize(study, rounds=1, maxiter=2, check_voxel=5.0, check_rounds=0, verbose=False)
    assert res.values["L"] == 20.0 and res.checks


# -- conditions of other physics, and the body-fitted check --------------------------

def heated(sink_at=0.0, **study):
    """A 20 x 10 x 10 mm bar, 1 W in at the right end, the left end's sink a
    region built from ``sink_at``."""
    ends = [jig.Region(n, G.box_between((x, -1, -1), (x + 0.1, 11, 11)))
            for n, x in (("sink", sink_at), ("source", 19.95))]
    length = study.pop("length", 20.0)
    return jig.Study(geometry=G.box_between((0, 0, 0), (length, 10, 10)),
                     material=dataclasses.replace(AL, thermal=jig.Thermal(conductivity=167.0,
                                                                          expansion=23.6e-6)),
                     domain=jig.Domain((0, 0, 0), (20, 10, 10), voxel=2.5), supports=[], loads=[],
                     conditions=[jig.FixedTemperature(ends[0], 20.0), jig.HeatSource(ends[1], 1.0)],
                     objective=jig.Minimize(jig.Mass()), monitor=[jig.MaxTemperature()], **study)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_design_variable_in_a_condition_is_refused(backend):
    """Heat sources, sinks, films and pressures are placed once, as loads are."""
    x = jig.Param("x", 0.0, (0.0, 5.0))
    with pytest.raises(jig.ModelError, match="Param 'x'.*FixedTemperature 'sink'"):
        heated(x).evaluate(backend=backend)
    same = heated(jig.Param("x", 0.0)).evaluate(backend=backend)
    assert same.responses == heated().evaluate(backend=backend).responses


def test_the_body_fitted_check_refuses_to_move_a_region():
    s = heated(jig.Param("x", 0.0))
    with pytest.raises(jig.ModelError, match="'x' to 5"):
        jig.validate(s, {"x": 5.0}, size=5.0)
    with pytest.raises(jig.ModelError, match="Param 'x'"):
        jig.validate(heated(jig.Param("x", 0.0, (0.0, 5.0))), {}, size=5.0)
