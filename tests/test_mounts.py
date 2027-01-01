"""Required and optional mounts (theory manual §9.1)."""

import dataclasses

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.joints import MountShare, mount_forces
from jig.topology import judge_check


def arm(spare_required=True, share=0.25, symmetry=None):
    """A 40 x 50 x 15 mm arm on two bolts, loaded in line with the first."""
    bolts = [jig.BoltHole(n, at=(0, y, 7.5), axis="-x", size="M3", boss=2.0, depth=5.0, head_access=False,
                          required=q) for n, y, q in (("main", 7.5, True), ("spare", 42.5, spare_required))]
    pad = jig.LoadPad("tip", at=(37, 7.5, 15), normal="+z", size=(6, 6), force=(0, 0, -100), thickness=2.5)
    return jig.Part(jig.Domain((0, 0, 0), (40, 50, 15), 2.5, symmetry=symmetry), jig.materials.AL6061_T6, [*bolts, pad],
                    jig.Minimize(jig.Mass()), [jig.Displacement(pad.region, (0, 0, -1), name="sag") <= 0.05],
                    mount_share=share)


def test_an_even_group_takes_force_and_moment_by_statics():
    """F / n, and a couple over the lever arm between two rows."""
    at = np.array([(0, y, z) for y in (0.0, 30.0) for z in (0.0, 60.0)])
    f = mount_forces(at, [("", (0, 0, -400.0), (0, 0, 0), (120.0, 15.0, 30.0))])[""]
    assert f == pytest.approx(np.hypot(100.0, 400.0 * 120.0 / (4 * 30.0)))
    pulled = mount_forces(at, [("a", (0, 0, 0), (0, 6000.0, 0), (0, 0, 0)), ("b", (400.0, 0, 0), (0, 0, 0), (9, 15, 30))])
    assert pulled["a"] == pytest.approx(6000.0 / (4 * 30.0)) and pulled["b"] == pytest.approx(100.0)
    line = mount_forces(at[:2], [("", (0, 0, 0), (0, 0, 500.0), (0, 0, 0))])[""]         # about their own line
    assert line == pytest.approx(0.0, abs=1e-9)


def test_the_share_is_that_of_the_case_that_uses_it_most():
    r = MountShare(jig.Region("r", G.Sphere((0, 0, 0), 1)), {"a": 100.0, "b": 50.0})
    assert [q.case for q in r.reactions()] == ["a"] * 3 + ["b"] * 3
    R = np.array([30.0, 0, 40, 0, 50, 0])                       # half of a's, all of b's
    v, d = r.combine(R)
    assert 0.9 < v <= 1.0
    for i in range(6):
        e = np.eye(6)[i] * 1e-4
        assert d[i] == pytest.approx((r.combine(R + e)[0] - r.combine(R - e)[0]) / 2e-4, abs=1e-8)
    assert r.combine(np.zeros(6))[0] == pytest.approx(0.0, abs=1e-8)


def test_only_mounts_that_can_share_are_asked():
    assert [c.response.label for c in arm().mount_constraints()] == ["share[main]", "share[spare]"]
    assert [c.response.label for c in arm(False).mount_constraints()] == ["share[main]"]
    assert arm(share=0.0).mount_constraints() == []
    one = arm()
    one.interfaces.pop(1)
    assert one.mount_constraints() == []
    with pytest.raises(jig.ModelError, match="mount_share"):
        arm(share=1.5)
    again = jig.from_dict(arm(False).to_dict())
    assert again.interfaces[1].required is False and again.mount_share == 0.25


def test_a_boss_that_nothing_reaches_has_no_share_and_fails():
    part = arm()
    part = dataclasses.replace(part, constraints=[*part.constraints, *part.mount_constraints()])
    shape = G.Union([*part.solids(), G.box_between((0, 0, 0), (40, 15, 15))])
    ev = jig.verify(part.to_study(shape), {}, 1.25, buckling=True)
    assert ev.responses["share[spare]"] == pytest.approx(0.0, abs=1e-3) and ev.responses["share[main]"] == pytest.approx(1.0, rel=1e-3)
    row = judge_check(part.constraints[1:], ev, 0.02, None, 1.0, part.interfaces)
    assert row["apart"] == ["spare"] and not row["feasible"]


def test_its_gradient_matches_finite_differences():
    part = arm()
    an = dataclasses.replace(part.to_study(), monitor=[c.response for c in part.mount_constraints()]).analysis("numpy")
    rng = np.random.default_rng(1)
    rho = 0.3 + 0.5 * rng.random(an.discretization.grid.n_elements)
    g = an.run_density(rho).gradients["share[spare]"]
    d = rng.standard_normal(rho.size)
    a, b = (an.run_density(rho + s * d, gradients=False).responses["share[spare]"] for s in (1e-5, -1e-5))
    assert g @ d == pytest.approx((a - b) / 2e-5, rel=1e-4)


RUN = dict(maxiter=30, beta_every=6, check_voxel=1.25, check_rounds=2, refine_iters=10, shape_stage=False,
           validate=False, verbose=False)


def test_a_required_mount_is_reached_and_an_optional_one_left_out():
    seen = []
    both = jig.generate(arm(), **RUN)
    assert "apart" not in both.checks[both.chosen_round] and both.checked["share[spare]"] > 0.24
    assert "share[spare]" in both.report() and both.dropped == []
    lean = jig.generate(arm(False), on_event=seen.append, **RUN)
    assert lean.dropped == ["spare"] and [i.name for i in lean.part.interfaces] == ["main", "tip"]
    assert lean.to_dict()["dropped"] == ["spare"]
    assert any(e.type == "note" and "spare" in e.data["text"] for e in seen)
    assert [e.type for e in seen].count("run.started") == 1


@pytest.mark.slow
def test_the_body_fitted_check_reads_the_same_share():
    """Of the mount that carries the load, and none of a loose one.  (One that
    carries 6 N of 100 reads up to 13 N more there: a random mesh's sideways
    reactions, which cancel between the mounts.)"""
    pytest.importorskip("pytetwild", reason="the body-fitted check needs pytetwild")
    part = arm()
    shape = G.Union([*part.solids(), G.box_between((0, 0, 0), (40, 15, 15))])
    study = dataclasses.replace(part.to_study(shape), monitor=[c.response for c in part.mount_constraints()])
    tets, ev = jig.validate(study, {}, 3.0), jig.verify(study, {}, 1.25)
    assert tets.responses["share[main]"] == pytest.approx(ev.responses["share[main]"], rel=0.03)
    assert tets.responses["share[spare]"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("symmetry", [None, "y"])
def test_a_neck_under_a_voxel_leaves_the_check_unsure(symmetry):
    """It is measured between the interfaces, along the widest way, and the
    check's row, verdict and report say so."""
    pad = jig.LoadPad("pad", at=(60, 20, 20), normal="+x", size=(16, 16), force=(0, 0, -50), thickness=5.0)
    bolts = [jig.BoltHole(n, at=(0, y, 20), axis="-x", size="M5", head_access=False) for n, y in (("l", 8), ("r", 32))]
    part = jig.Part(name="necked", domain=jig.Domain((0, 0, 0), (60, 40, 40), voxel=5.0, symmetry=symmetry),
                    material=jig.materials.PLA_FFF, interfaces=[*bolts, pad],
                    objective=jig.Minimize(jig.Mass()), constraints=[jig.MaxFailureIndex() <= 50.0])
    block = lambda lo, hi: G.box_between(lo, hi)  # noqa: E731
    halves = [block((0, 0, 8), (25, 40, 32)), block((35, 0, 8), (60, 40, 32))]
    for wide, unsure in ((1.6, True), (8.0, False)):
        r = wide / 2
        neck = block((20, 20 - r, 20 - r), (40, 20 + r, 20 + r))
        shape = G.Difference(G.Union([*halves, neck]), G.Union(part.voids()))
        ev = jig.verify(part.to_study(shape), {}, voxel=2.5)
        row = judge_check(part.constraints, ev, 0.02, interfaces=part.interfaces)
        assert ("necks" in row) == unsure and row["feasible"] != unsure
        if unsure:
            # Of a half model the other bolt is not seen, so both ends of the neck are named.
            assert set(row["necks"]) == ({"pad"} if symmetry is None else {"pad", "r"}) and row["necks"]["pad"] == pytest.approx(wide, abs=0.9)
