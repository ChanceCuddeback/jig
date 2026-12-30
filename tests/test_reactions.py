"""ReactionForce and ReactionMoment: what a part puts on its supports.

Gradients are checked on statically indeterminate models (two supports
sharing a load), where the split moves with the stiffness.  With one
support the reaction is fixed by statics and its gradient is zero, which
would pass any check."""

import dataclasses
import json

import numpy as np
import pytest

import jig
from jig import geometry as G

from bracket import build_study  # noqa: E402


L, W, H = 40.0, 8.0, 10.0
LEFT = jig.Region("left", G.Box((0, W / 2, H / 2), (0.1, W + 1, H + 1)))
RIGHT = jig.Region("right", G.Box((L, W / 2, H / 2), (0.1, W + 1, H + 1)))
PAD = jig.Region("pad", G.Box((14, W / 2, H), (4, W + 1, 0.1)))
LOAD = (30.0, 0.0, -100.0)


def beam(supports=("left",), symmetry=None, monitor=(), loads=None):
    """A 40 x 8 x 10 mm beam, each half its own thickness (t1, t2), the
    load on its top face 14 mm from the left end."""
    t1 = jig.Param("t1", 6.0, bounds=(3, 10))
    t2 = jig.Param("t2", 8.0, bounds=(3, 10))
    shape = G.union(G.Box((L / 4, W / 2, H - t1 / 2), (L / 2 + 1, W, t1)),
                    G.Box((3 * L / 4, W / 2, H - t2 / 2), (L / 2 + 1, W, t2)))
    regions = {"left": LEFT, "right": RIGHT}
    return jig.Study(
        geometry=shape, material=jig.materials.AL6061_T6,
        domain=jig.Domain((0, 0, 0), (L, W, H), voxel=1.0, symmetry=symmetry),
        supports=[jig.Fixed(regions[s]) for s in supports],
        loads=loads or [jig.Force(PAD, LOAD)],
        objective=jig.Minimize(jig.Compliance()), monitor=list(monitor))


def reactions(region):
    """Every force and moment component the supports in ``region`` take,
    moments about the centre of the left wall."""
    c = (0.0, W / 2, H / 2)
    out = [jig.ReactionForce(region, e, name=f"F{a}[{region.name}]") for a, e in zip("xyz", np.eye(3))]
    out += [jig.ReactionMoment(region, e, about=c, name=f"M{a}[{region.name}]")
            for a, e in zip("xyz", np.eye(3))]
    return out


@pytest.mark.parametrize("symmetry", [None, "y"])
def test_one_support_takes_the_whole_load_and_its_moment(symmetry):
    """Statics: the clamp takes the load, and the load's moment about the
    wall centre.  The pad's centroid is at (14, 4, 10)."""
    ev = beam(symmetry=symmetry, monitor=reactions(LEFT)).analysis().run(gradients=False)
    r = ev.responses
    expected_M = np.cross(np.array([14.0, 0.0, 5.0]), LOAD)        # arm from (0, 4, 5)
    assert [r[f"F{a}[left]"] for a in "xyz"] == pytest.approx(LOAD, abs=1e-6)
    assert [r[f"M{a}[left]"] for a in "xyz"] == pytest.approx(expected_M, abs=1e-5)


@pytest.mark.parametrize("symmetry", [None, "y"])
def test_two_supports_share_the_load(symmetry):
    st = beam(("left", "right"), symmetry, reactions(LEFT) + reactions(RIGHT))
    r = st.analysis().run(gradients=False).responses
    for a, f in zip("xyz", LOAD):
        assert r[f"F{a}[left]"] + r[f"F{a}[right]"] == pytest.approx(f, abs=1e-6)
    # The nearer clamp takes more of the downward load (Fz < 0: down).
    assert -r["Fz[left]"] > -r["Fz[right]"] > 0


def test_symmetric_model_reads_the_whole_part():
    full = beam(("left", "right"), None, reactions(LEFT)).analysis().run(gradients=False).responses
    half = beam(("left", "right"), "y", reactions(LEFT)).analysis().run(gradients=False).responses
    for k, v in full.items():
        assert half[k] == pytest.approx(v, rel=1e-6, abs=1e-6), k


@pytest.mark.parametrize("symmetry", [None, "y"])
def test_reaction_gradients_match_finite_differences(symmetry):
    st = beam(("left", "right"), symmetry, reactions(LEFT) + [jig.ReactionForce(RIGHT, (0, 0, -1))])
    an = st.analysis("numpy")
    x0 = {"t1": 6.0137, "t2": 7.9863}
    ev = an.run(x0)
    h = 1e-3
    for i, p in enumerate(("t1", "t2")):
        rp = an.run({**x0, p: x0[p] + h}, False).responses
        rm = an.run({**x0, p: x0[p] - h}, False).responses
        for lab in ev.gradients:
            fd = (rp[lab] - rm[lab]) / (2 * h)
            assert ev.gradients[lab][i] == pytest.approx(fd, rel=1e-4, abs=1e-6), (lab, p)
    assert abs(ev.gradients["reaction_force[right]"]).max() > 1.0   # not a vacuous check


def test_density_gradient_matches_finite_differences():
    st = beam(("left", "right"), None, [jig.ReactionForce(LEFT, (0, 0, -1), name="Fz"),
                                        jig.ReactionMoment(LEFT, (0, 1, 0), about=(0, 4, 5), name="My")])
    an = st.analysis("numpy")
    rho = np.random.default_rng(5).uniform(0.2, 1.0, an.discretization.grid.n_elements)
    ev = an.run_density(rho)
    for lab in ("Fz", "My"):
        g = ev.gradients[lab]
        for e in np.argsort(-np.abs(g))[:3]:           # where it matters most
            rp, rm = rho.copy(), rho.copy()
            rp[e] += 1e-6
            rm[e] -= 1e-6
            fd = (an.run_density(rp, False).responses[lab] - an.run_density(rm, False).responses[lab]) / 2e-6
            assert g[e] == pytest.approx(fd, rel=1e-4), (lab, e)


@pytest.fixture(scope="module")
def bracket():
    """The bracket study with the reactions at both of its bolt rows."""
    st = build_study(voxel=8.0)
    low, high = (s.region for s in st.supports)
    extra = [jig.ReactionForce(low, (1, 0, 0)), jig.ReactionForce(high, (1, 0, 0)),
             jig.ReactionMoment(low, (0, 1, 0), about=(0, 20, 40))]
    return dataclasses.replace(st, monitor=[*st.monitor, *extra])


def test_bracket_reaction_gradients_match_finite_differences(bracket):
    an = bracket.analysis("numpy")
    vals = {p.name: p.value + 0.0137 * (p.bounds[1] - p.bounds[0]) for p in bracket.design_params()}
    ev = an.run(vals)
    labels = [r.label for r in bracket.monitor if isinstance(r, jig.Reaction)]
    for i, p in enumerate(bracket.design_params()):
        h = 1e-4 * (p.bounds[1] - p.bounds[0])
        rp = an.run({**ev.values, p.name: ev.values[p.name] + h}, False).responses
        rm = an.run({**ev.values, p.name: ev.values[p.name] - h}, False).responses
        for lab in labels:
            fd = (rp[lab] - rm[lab]) / (2 * h)
            assert ev.gradients[lab][i] == pytest.approx(fd, rel=2e-3, abs=1e-6 * abs(ev.responses[lab])), \
                (lab, p.name)


def test_region_without_supports_is_refused():
    with pytest.raises(jig.ModelError, match="holds no supported nodes"):
        beam(monitor=[jig.ReactionForce(PAD, (0, 0, 1))]).analysis().run(gradients=False)


def test_several_load_cases_need_a_case():
    loads = [jig.Force(PAD, LOAD, "a"), jig.Force(PAD, (0, 0, 50.0), "b")]
    with pytest.raises(jig.ModelError, match="one ReactionForce per case"):
        beam(monitor=[jig.ReactionForce(LEFT, (0, 0, 1))], loads=loads).analysis()
    r = beam(monitor=[jig.ReactionForce(LEFT, (0, 0, -1), case="b")], loads=loads).analysis().run(
        gradients=False).responses
    assert r["reaction_force[left][b]"] == pytest.approx(-50.0, abs=1e-6)


def test_direction_must_be_a_vector():
    with pytest.raises(jig.ModelError, match="nonzero 3-vector"):
        jig.ReactionForce(LEFT, (0, 0, 0))


def test_study_with_reactions_round_trips_through_json():
    st = beam(monitor=reactions(LEFT))
    back = jig.from_dict(json.loads(st.to_json()))
    assert back.content_hash() == st.content_hash()
    assert type(back.monitor[3]) is jig.ReactionMoment and back.monitor[3].about == (0.0, 4.0, 5.0)
