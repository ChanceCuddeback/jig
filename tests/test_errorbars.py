"""The error of a voxel check (theory manual §12.2) and what a limit makes of it."""

import sys

import pytest

import jig
from jig import geometry as G
from jig.errorbars import STRESS_FLOOR_MOST, check_twice, first_targets, stress_floor, verdict, worst_case
from test_events import stress_part

SAG = jig.Displacement(jig.Region("tip", G.Sphere((0, 0, 0), 1)), (0, 0, -1), name="sag")


def test_the_value_moves_towards_its_limit():
    assert worst_case([SAG <= 1.0], {"sag": 0.9, "mass": 2.0}, {"sag": 0.05}) == {"sag": 0.9 + 0.05, "mass": 2.0}
    assert worst_case([SAG >= 0.5], {"sag": 0.9}, {"sag": 0.05})["sag"] == pytest.approx(0.85)
    both = [SAG <= 1.0, SAG >= 0.5]
    assert worst_case(both, {"sag": 0.95}, {"sag": 0.1})["sag"] == pytest.approx(1.05)
    assert worst_case(both, {"sag": 0.55}, {"sag": 0.1})["sag"] == pytest.approx(0.45)
    assert worst_case(both, {"sag": 0.55}, {}) == {"sag": 0.55}


@pytest.mark.parametrize("value, error, tag", [
    (0.9, 0.05, "OK "), (0.9, None, "OK "), (0.9, 0.2, "UNSURE"), (1.01, 0.0, "OK*"), (1.01, 0.05, "UNSURE"),
    (1.1, 0.0, "VIOLATED"), (1.1, 0.5, "VIOLATED")])
def test_verdict(value, error, tag):
    assert verdict(SAG <= 1.0, value, error, 0.02)[0] == tag


def test_a_stress_never_reads_exact():
    """Two grids can agree by luck, so its error has a floor, which falls
    with the voxels across a member."""
    assert stress_floor(2.5, 5.0) == STRESS_FLOOR_MOST
    assert stress_floor(1.0, 12.0) == pytest.approx(stress_floor(2.0, 12.0) / 4)


def test_the_error_is_a_third_of_the_difference_of_two_grids():
    part = stress_part()
    study = part.to_study(G.box_between((0, 0, 0), (100, 100, 100)))     # the full domain
    ev, errors, note = check_twice(study, {}, 1.25)
    coarse = jig.verify(study, {}, 2.5)
    assert note is None and set(errors) == set(ev.responses)
    for k in errors:
        assert errors[k] == pytest.approx(abs(ev.responses[k] - coarse.responses[k]) / 3, abs=1e-12)
    floor = check_twice(study, {}, 1.25, member=2.5)[1]["s"]
    assert floor == pytest.approx(max(errors["s"], 0.25 * ev.responses["s"]))


def test_a_grid_too_coarse_for_the_part_leaves_the_error_untold(monkeypatch):
    optimize = sys.modules["jig.optimize"]      # jig.optimize is the function
    real = optimize.verify

    def refuse(study, values, voxel, backend="auto", **kw):
        if voxel > 2.5:
            raise jig.ModelError("region 'x' selects no nodes")
        return real(study, values, voxel, backend, **kw)
    monkeypatch.setattr(optimize, "verify", refuse)
    study = stress_part().to_study(G.box_between((0, 0, 0), (100, 100, 100)))
    ev, errors, note = check_twice(study, {}, 2.5)
    assert errors == {} and "selects no nodes" in note
    assert set(check_twice(study, {}, 2.5, member=10.0)[1]) == {"s"}


def test_a_stage_aims_inside_its_limits_by_the_error_of_the_check_before_it():
    mass, stress, give = jig.Mass(), jig.MaxVonMises(), jig.Compliance()
    limits = [stress <= 30.0, give <= 1.0, mass >= 2.0]
    a, b, c = (x.response.label for x in limits)
    row = {"check": {a: 20.0, b: 0.5, c: 4.0}, "error": {a: 5.0, b: 0.0, c: 0.4}}
    aims = first_targets(limits, row)
    assert aims == pytest.approx([30 / 1.25, 1.0, 2 / 0.9])
    # A design on those, with the same relative error, is on its limits.
    assert aims[0] * 1.25 == pytest.approx(30) and aims[2] * 0.9 == pytest.approx(2)
    assert first_targets(limits, row | {"error": {a: 40.0}})[0] == pytest.approx(20)     # at most a third
    assert first_targets(limits, None) == [30.0, 1.0, 2.0]
