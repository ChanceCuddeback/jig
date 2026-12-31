"""Limits of any sign, and zero: what the optimizers hold a constraint to,
how a check re-aims it, and how violations are reported (theory §10.1, §12.2)."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.expr import from_dict
from jig.limits import (VANISHING, normalized, normalized_gradient, over_limit, over_note,
                        over_target, reference, retarget)
from jig.sweep import judge
from jig.view import RunView

AL = jig.materials.AL6061_T6


# -- models ---------------------------------------------------------------------------

def beam(constraint, thickness=8.0, voxel=2.0):
    """A 40 mm cantilever, 10 mm wide, as light as its tip deflection allows."""
    t = jig.Param("t", thickness, (4.0, 12.0))
    tip = jig.Region("tip", G.Box((40, 0, 0), (0.1, 10, 4)))
    return jig.Study(
        name="beam", geometry=G.Box((20, 0, 0), (40, 10, t)), material=AL,
        domain=jig.Domain((0, -6, -8), (42, 6, 8), voxel=voxel),
        supports=[jig.Fixed(jig.Region("wall", G.Box((0, 0, 0), (0.1, 20, 20))))],
        loads=[jig.Force(tip, (0, 0, -100))],
        objective=jig.Minimize(jig.Mass()), constraints=[constraint(tip)])


def bolted_block(preload, width=17.0):
    """A block pulled off the wall by 1000 N against its bolt's preload.  The
    wider it is, the stiffer, and the less it presses on the wall."""
    w = jig.Param("w", width, (16.0, 28.0))
    b = jig.BoltHole("b", at=(0, 0, 0), axis="-x", size="M6", depth=8.0, preload=preload,
                     stiffness=jig.Fastener("M6").axial_stiffness(8.0))
    far = jig.Region("far", G.Difference(G.Box((12, 0, 0), (0.1, 14, 14)),
                                         G.Cylinder((12, 0, 0), 6.0, 1.0, "x")))
    return jig.Study(
        name="block", geometry=G.Difference(G.Box((6, 0, 0), (12, w, w)), b.void()), material=AL,
        domain=jig.Domain((-2, -16, -16), (14, 16, 16), voxel=2.0),
        supports=b.supports(), loads=[jig.Force(far, (1000, 0, 0))],
        objective=jig.Minimize(jig.Compliance()), constraints=[b.clamp() >= 0])


def part(constraints, objective, force=(0, 0, -100), **bolt):
    """The 40 x 10 x 10 mm cantilever of test_generative.py.  ``constraints``
    takes the bolt and the loaded region."""
    b = jig.BoltHole("bolt", at=(0, 5, 5), axis="-x", size="M3", boss=2.0, depth=4.0,
                     head_access=False, **bolt)
    pad = jig.LoadPad("tip", at=(37, 5, 10), normal="+z", size=(6, 6), force=force, thickness=2.5)
    return jig.Part(name="small", domain=jig.Domain((0, 0, 0), (40, 10, 10), voxel=2.5),
                    material=AL, interfaces=[b, pad], objective=jig.Minimize(objective),
                    constraints=constraints(b, pad.loads()[0].region))


def down(limit):
    return lambda tip: jig.Displacement(tip, (0, 0, -1), name="d") <= limit


def up(limit):
    return lambda tip: jig.Displacement(tip, (0, 0, 1), name="d") >= -limit


# -- the drivers ------------------------------------------------------------------------

def test_optimize_gives_the_same_design_for_both_spellings_of_a_limit():
    """Sag <= 0.1 mm and (upward motion) >= -0.1 mm are one constraint."""
    a, b = (jig.optimize(beam(c(0.10)), rounds=1, maxiter=12, verbose=False) for c in (down, up))
    assert a.final.responses["d"] == pytest.approx(0.10, rel=0.01)       # active, not at a bound
    assert b.values["t"] == pytest.approx(a.values["t"], rel=1e-6)
    assert b.final.responses["d"] == pytest.approx(-a.final.responses["d"], rel=1e-6)
    assert a.feasible() and b.feasible()


def test_optimize_retargets_both_spellings_alike():
    a, b = (jig.optimize(beam(c(0.10), voxel=4.0), rounds=1, maxiter=8, check_voxel=2.0, check_rounds=1,
                         check_tol=1e-4, verbose=False) for c in (down, up))
    assert len(a.checks) == len(b.checks) == 2, "test needs a check that re-aims the target"
    assert a.checks[1]["targets"][0] != 0.10
    assert b.checks[1]["targets"][0] == pytest.approx(-a.checks[1]["targets"][0], rel=1e-6)
    assert b.values["t"] == pytest.approx(a.values["t"], rel=1e-6)


def test_generate_and_refine_give_the_same_design_for_both_spellings_of_a_limit():
    a, b = (jig.generate(part(lambda _, tip, c=c: [c(0.15)(tip)], jig.Volume()), maxiter=12,
                         beta_every=6, verbose=False, validate=False) for c in (down, up))
    assert a.history[-1]["volume"] < 0.8 * a.history[0]["volume"]
    assert a.final.responses["d"] > 1.2 * a.history[0]["d"]               # it did trade stiffness
    np.testing.assert_allclose(b.rho, a.rho, atol=1e-6)
    assert b.final.responses["d"] == pytest.approx(-a.final.responses["d"], rel=1e-6)

    a, b = (jig.refine(r, iters=3, voxel=2.5, verbose=False) for r in (a, b))
    assert b.final.responses["volume"] == pytest.approx(a.final.responses["volume"], rel=1e-6)
    assert b.final.responses["d"] == pytest.approx(-a.final.responses["d"], rel=1e-6)


def test_optimize_holds_a_clamp_force_above_zero():
    """What BoltHole's docstring suggests: clamp() >= 0.  Alone, least
    compliance widens the block until the joint opens."""
    study = bolted_block(preload=910.0)
    free = bolted_block(preload=910.0, width=27.9).analysis().run(gradients=False)
    assert free.responses["clamp[b]"] < -1.0, "test needs a joint that opens when stiff"
    res = jig.optimize(study, rounds=1, maxiter=15, verbose=False)
    assert res.values["w"] > 17.5
    assert res.final.responses["clamp[b]"] == pytest.approx(0.0, abs=0.02)
    assert res.feasible()
    assert "clamp[b] = " in res.report() and ">= 0" in res.report()


def test_generate_holds_a_clamp_force_above_zero():
    def run(cons):
        k = jig.Fastener("M3").axial_stiffness(4.0)
        return jig.generate(part(cons, jig.Compliance(), force=(1000, 0, 0), stiffness=k,
                                 preload=910.0), maxiter=25, beta_every=10, verbose=False, validate=False)
    # Without the limit the joint opens (watched through a limit it never meets).
    free = run(lambda b, _: [jig.Volume() <= 2000.0, b.clamp() >= -500.0])
    held = run(lambda b, _: [jig.Volume() <= 2000.0, b.clamp() >= 0])
    assert free.final.responses["clamp[bolt]"] < -20.0
    assert held.final.responses["clamp[bolt]"] > -2.0                     # of 1000 N
    assert ">= 0" in held.report()


# -- the normalization ----------------------------------------------------------------------

@pytest.mark.parametrize("sense, sign", [("<=", 1.0), (">=", -1.0)])
def test_positive_targets_keep_their_exact_arithmetic(sense, sign):
    """value / target - 1 to the last bit: optimizers amplify round-off."""
    rng = np.random.default_rng(0)
    for v, t in rng.uniform(0.1, 1000.0, (200, 2)):
        grad = rng.normal(size=3)
        assert normalized(sense, v, t, abs(t)) == sign * (v / t - 1.0)
        np.testing.assert_array_equal(normalized_gradient(sense, grad, t, abs(t)), sign * grad / t)


@pytest.mark.parametrize("sense", ["<=", ">="])
@pytest.mark.parametrize("target, ref", [(120.0, 100.0), (-120.0, 100.0), (0.0, 5000.0),
                                         (1e-9, 100.0), (-1e-9, 100.0)])
def test_normalized_is_positive_when_violated_and_matches_its_gradient(sense, target, ref):
    past = 1.0 if sense == "<=" else -1.0
    assert normalized(sense, target + past * 10.0, target, ref) > 0
    assert normalized(sense, target - past * 10.0, target, ref) < 0
    fd = (normalized(sense, target + 1.0, target, ref) - normalized(sense, target - 1.0, target, ref)) / 2
    assert normalized_gradient(sense, 1.0, target, ref) == pytest.approx(fd, rel=1e-6)
    assert abs(fd) <= 1.0 / min(ref, max(abs(target), VANISHING * ref))   # never a huge slope


def test_reference_is_the_limit_else_the_first_value_else_one():
    assert reference(-0.1, 5.0) == 0.1
    assert reference(0.0, -5000.0) == 5000.0
    assert reference(0.0, 0.0) == reference(0.0, 1e-13) == reference(0.0) == 1.0   # round-off


# -- re-aiming -------------------------------------------------------------------------

def aim(sense, limit, model, checked, target=None, tol=0.02, **kw):
    c = jig.Constraint(jig.Volume(), sense, limit)
    targets = [limit if target is None else target]
    moved = retarget([c], {"volume": model}, {"volume": checked}, targets, tol, **kw)
    return targets[0], moved


@pytest.mark.parametrize("sense, limit, model, checked, expected", [
    # Positive, by the ratio, with the arithmetic it has always had.
    ("<=", 133.0, 131.0, 150.0, 131.0 * (133.0 / 150.0)),
    ("<=", 133.0, 131.0, 100.0, 131.0 * np.sqrt(133.0 / 100.0)),
    (">=", 500.0, 510.0, 450.0, 510.0 * (500.0 / 450.0)),
    (">=", 500.0, 510.0, 700.0, 510.0 * np.sqrt(500.0 / 700.0)),
    # All negative: the mirror image of the other sense.
    (">=", -133.0, -131.0, -150.0, -131.0 * (133.0 / 150.0)),
    (">=", -133.0, -131.0, -100.0, -131.0 * np.sqrt(133.0 / 100.0)),
    ("<=", -500.0, -510.0, -450.0, -510.0 * (500.0 / 450.0)),
    ("<=", -500.0, -510.0, -700.0, -510.0 * np.sqrt(500.0 / 700.0)),
    # Signs differ, or a zero: by the difference, half of it for slack.
    (">=", 500.0, 510.0, -100.0, 1110.0),
    ("<=", -500.0, -510.0, 100.0, -1110.0),
    ("<=", 100.0, -5.0, 120.0, -25.0),
    (">=", 0.0, 10.0, -30.0, 40.0),
    ("<=", 0.0, -10.0, 30.0, -40.0),
    (">=", 0.0, 0.0, -30.0, 30.0),
    (">=", 0.0, 10.0, 30.0, -5.0),
    ("<=", 0.0, -10.0, -30.0, 5.0),
    (">=", 500.0, 0.0, 100.0, 400.0),
    ("<=", 100.0, 90.0, 0.0, 140.0),
])
def test_retarget(sense, limit, model, checked, expected):
    target, moved = aim(sense, limit, model, checked, scales=[100.0])
    assert target == expected and moved == [0]


@pytest.mark.parametrize("sense, limit, model, checked, target", [
    ("<=", 100.0, 99.0, 101.0, None),       # within check_tol
    ("<=", 100.0, 99.0, 95.0, None),        # under 10% slack
    ("<=", 100.0, 70.0, 50.0, None),        # slack, but the model is not near its target
    (">=", 100.0, 130.0, 150.0, None),
    ("<=", -100.0, -130.0, -150.0, None),
    (">=", -100.0, -70.0, -50.0, None),
    (">=", 0.0, 60.0, 80.0, None),          # 60 from a zero target, on a scale of 100
    ("<=", 0.0, -60.0, -80.0, None),
    (">=", 0.0, 0.5, 5.0, None),            # near, with 5% of the scale to spare
    (">=", 0.0, 0.5, -0.01, None),          # violated within the absolute tolerance
])
def test_retarget_leaves_the_rest_alone(sense, limit, model, checked, target):
    assert aim(sense, limit, model, checked, target, scales=[100.0]) == (limit, [])


def test_a_violated_target_is_never_loosened():
    """Whatever the signs, the new target is past the model's value, on the
    side the check asks for."""
    values = (-700.0, -100.0, -1e-3, 0.0, 1e-3, 100.0, 510.0)
    n = 0
    for sense in ("<=", ">="):
        for limit in (-500.0, -1.0, 0.0, 1.0, 500.0):
            for model in values:
                for checked in values:
                    if over_limit(jig.Constraint(jig.Volume(), sense, limit), checked) <= 0.02:
                        continue
                    target, moved = aim(sense, limit, model, checked)
                    assert moved == [0] and math.isfinite(target)
                    assert target < model if sense == "<=" else target > model, (limit, model, checked)
                    n += 1
    assert n > 100


# -- reports ------------------------------------------------------------------------------

@pytest.mark.parametrize("sense, limit, value, over", [
    ("<=", 100.0, 103.0, 0.03), (">=", 100.0, 103.0, -0.03),
    ("<=", -100.0, -97.0, 0.03), (">=", -100.0, -97.0, -0.03),
    ("<=", 0.0, 0.5, 0.5), (">=", 0.0, 0.5, -0.5), (">=", 0.0, -30.0, 30.0),
])
def test_violation_is_a_fraction_of_the_limit_or_absolute_at_zero(sense, limit, value, over):
    c = jig.Constraint(jig.Volume(), sense, limit)
    assert over_limit(c, value) == pytest.approx(over, rel=1e-12)
    study = beam(down(1.0))
    study.constraints = [c]
    ev = SimpleNamespace(responses={"volume": value, "mass": 1.0}, peaks={})
    out = judge(study, SimpleNamespace(final=ev))
    assert out["violations"] == {"volume": over_limit(c, value)}
    assert out["feasible"] == (over <= 0.02)


@pytest.mark.parametrize("limit, target, value, over", [
    (100.0, 80.0, 84.0, 0.05), (-100.0, -80.0, -76.0, 0.05),
    (100.0, 1e-9, 5.0, 0.05),                # of the limit: the target is no scale
    (0.0, 0.0, 5.0, 5.0), (0.0, -30.0, -25.0, 5.0),     # a zero limit's stay absolute
])
def test_an_internal_target_is_judged_in_its_limits_measure(limit, target, value, over):
    assert over_target(jig.Volume() <= limit, value, target) == pytest.approx(over)
    assert over_target(jig.Volume() >= -limit, -value, -target) == pytest.approx(over)


def test_the_note_on_a_tolerated_violation_names_what_it_is_measured_in():
    assert over_note(jig.Volume() <= 100.0, 0.013, 0.02) == "1.3% over, within the 2% tolerance"
    assert over_note(jig.Volume() >= 0.0, 0.013, 0.02) == \
        "0.013 mm^3 over, within the 0.02 mm^3 tolerance"


@pytest.mark.parametrize("sense, limit, first, value, drawn", [
    ("<=", 0.1, 0.05, 0.2, 2.0),
    (">=", -0.1, -0.05, -0.2, 2.0),          # drawn as the same limit in its other spelling
    (">=", 0.0, 50.0, 25.0, 1.5),            # zero: the limit line is still at 1
    (">=", 0.0, 50.0, -25.0, 0.5),
    ("<=", 0.0, 0.0, 0.25, 1.25),
])
def test_viewer_draws_checks_and_evaluations_on_one_scale(sense, limit, first, value, drawn):
    v = RunView(off_screen=True)

    def feed(event, **data):
        v.feed(SimpleNamespace(type=event, data=data, arrays={}))
    feed("run.started", kind="generate", objective={"label": "mass", "sense": "min", "unit": "kg"},
         constraints=[{"label": "d", "sense": sense, "limit": limit, "unit": "mm"}])
    for i, d in enumerate((first, value)):
        feed("evaluation", index=i, responses={"mass": 2.0, "d": d})
    feed("check", round=0, iterations=2, shape={"mass": 2.0, "d": value})
    feed("check", round=1, iterations=2, shape={"mass": 2.0, "d": None})
    assert v.series["d"][1] == pytest.approx(drawn) and v.series["mass"] == [1.0, 1.0]
    xs, ys = v.check_points["d"]
    assert xs == [1, 1] and ys[0] == v.series["d"][1] and math.isnan(ys[1])


# -- two limits on one response ---------------------------------------------------

def cantilever_between(lo, hi):
    """A cantilever with its sag held between two limits, on one response."""
    t = jig.Param("t", 8.0, (4.0, 14.0))
    root = jig.Region("root", G.box_between((-1, -1, -1), (0.1, 11, 16)))
    tip = jig.Region("tip", G.box_between((39, -1, -1), (41, 11, 1)))
    sag = jig.Displacement(tip, (0, 0, -1), name="sag")
    return jig.Study(geometry=G.box_between((0, 0, 0), (40, 10, t)), material=jig.materials.AL6061_T6,
                     domain=jig.Domain((0, 0, 0), (40, 10, 15), 2.5), supports=[jig.Fixed(root)],
                     loads=[jig.Force(tip, (0, 0, -200.0))], objective=jig.Minimize(jig.Mass()),
                     constraints=[sag <= hi, sag >= lo])


def test_two_limits_on_one_response_survive_json():
    """verify, sweeps and checks rebuild the study from JSON, where the one
    response becomes two equal ones."""
    s = cantilever_between(0.05, 0.10)
    again = from_dict(s.to_dict())
    assert [r.label for r in again.responses()] == [r.label for r in s.responses()]
    assert jig.verify(s, {}, voxel=2.5).responses["sag"] == pytest.approx(
        s.evaluate().responses["sag"], rel=1e-9)


def test_different_responses_with_one_label_are_still_refused():
    s = cantilever_between(0.05, 0.10)
    s.constraints[1].response = jig.Displacement(s.loads[0].region, (0, 1, 0), name="sag")
    with pytest.raises(jig.ModelError, match="both labelled 'sag'"):
        s.responses()


def test_optimize_checks_a_two_sided_limit():
    """The optimum sits on the limit, so without a correction the check's error
    reaches past it; one correction makes room for the error."""
    r = jig.optimize(cantilever_between(0.05, 0.10), verbose=False, check_voxel=2.5, check_rounds=0)
    assert r.checked["sag"] == pytest.approx(0.10, rel=0.02)
    assert not r.feasible() and "[UNSURE] sag = " in r.report()
    r = jig.optimize(cantilever_between(0.05, 0.10), verbose=False, check_voxel=2.5, check_rounds=1)
    assert r.feasible() and r.checked["sag"] == pytest.approx(0.10 - r.errors["sag"], rel=0.02)


@pytest.mark.parametrize("value, feasible, worst", [
    (0.143, False, 0.43), (0.08, True, -0.2), (0.03, False, 0.4)])
def test_a_sweep_judges_both_limits_of_a_response(value, feasible, worst):
    """The violation kept per response is the worse of its two."""
    s = cantilever_between(0.05, 0.10)
    ev = SimpleNamespace(responses={"mass": 1.0, "sag": value}, peaks={})
    for constraints in (s.constraints, s.constraints[::-1]):
        s.constraints = constraints
        row = judge(s, SimpleNamespace(final=ev))
        assert row["feasible"] is feasible
        assert row["violations"]["sag"] == pytest.approx(worst)


def test_generate_splits_two_stress_limits_on_one_response():
    from test_sweep import cantilever
    part = cantilever()
    vm = jig.MaxVonMises(ignore_near_bcs=2.5)
    part.constraints += [vm <= 200.0, vm >= 0.01]
    r = jig.generate(part, maxiter=2, stress_regions=2, verbose=False, validate=False)
    assert np.isfinite(list(r.history[-1].values())).all()


def test_viewer_draws_each_limit_of_a_response():
    v = RunView(off_screen=True)

    def feed(event, **data):
        v.feed(SimpleNamespace(type=event, data=data, arrays={}))
    feed("run.started", kind="generate", objective={"label": "mass", "sense": "min", "unit": "kg"},
         constraints=[{"label": "d", "sense": "<=", "limit": 0.10, "unit": "mm"},
                      {"label": "d", "sense": ">=", "limit": 0.05, "unit": "mm"}])
    feed("evaluation", index=0, responses={"mass": 2.0, "d": 0.08})
    feed("check", round=0, iterations=1, shape={"mass": 2.0, "d": 0.06})
    assert v.series == {"d <= 0.1": [pytest.approx(0.8)], "d >= 0.05": [pytest.approx(1.6)], "mass": [1.0]}
    assert v.check_points == {"d <= 0.1": ([0], [pytest.approx(0.6)]),
                              "d >= 0.05": ([0], [pytest.approx(1.2)])}
