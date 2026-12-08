"""Spring supports: regions tied to the ground by springs of a given total
stiffness, and the reactions on them.

References: a part on soft springs only translates by F / k; a cantilever
propped at its tip by a spring of stiffness k shares a tip load P with it
as P k / (k + k_tip), k_tip the bare cantilever's tip stiffness (springs in
parallel).  Both read k_tip and the motion off the same grid, so they test
the springs, not the beam's discretization."""

import dataclasses
import json

import numpy as np
import pytest

import jig
from jig import geometry as G

needs_jax = pytest.mark.skipif(not jig.JaxBackend.is_available(), reason="jax not installed")
AL = jig.materials.AL6061_T6


def region(name, centre, size):
    return jig.Region(name, G.Box(centre, size))


# -- closed forms --------------------------------------------------------------------

def test_part_on_soft_springs_moves_by_force_over_stiffness():
    """A 10 mm aluminium cube on springs (100 N/mm each way) under its base,
    pushed down by 50 N on its top: it sinks by F / k on the springs plus
    its own squash, F L / (E A), about 1.5e-4 of that."""
    base, top = region("base", (5, 5, 0), (10, 10, 0.1)), region("top", (5, 5, 10), (10, 10, 0.1))
    st = jig.Study(geometry=G.box_between((0, 0, 0), (10, 10, 10)), material=AL,
                   domain=jig.Domain((-1, -1, -1), (11, 11, 11), voxel=1.0),
                   supports=[jig.Spring(base, 100.0)], loads=[jig.Force(top, (0, 0, -50))],
                   objective=jig.Minimize(jig.Compliance()),
                   monitor=[jig.Displacement(top, (0, 0, -1), name="sink"),
                            jig.ReactionForce(base, (0, 0, -1), name="springs")])
    r = st.analysis().run(gradients=False).responses
    assert r["sink"] == pytest.approx(50 / 100 + 50 * 10 / (AL.E * 100), rel=1e-5)
    assert r["springs"] == pytest.approx(50.0, rel=1e-9)        # equilibrium: they carry it all


def propped_beam(k=None, symmetry=None, t=None):
    """A 40 x 6 x 6 mm aluminium cantilever held at x = 0, 200 N down on its
    tip face; with ``k``, a spring of that stiffness (N/mm, along z) under
    the tip face too.  ``t``: a thickness parameter, for gradients."""
    th = t if t is not None else 6.0
    beam = G.box_between((0, 0, 0), (40, 6, th))
    tip = region("tip", (40, 3, 3), (0.1, 6, 6))
    wall = region("wall", (0, 3, 3), (0.1, 6, 6))
    springs = [jig.Spring(tip, (0, 0, k))] if k else []
    return jig.Study(geometry=beam, material=AL,
                     domain=jig.Domain((0, 0, -1), (41, 6, 8), voxel=1.0, symmetry=symmetry),
                     supports=[jig.Fixed(wall), *springs], loads=[jig.Force(tip, (0, 0, -200))],
                     objective=jig.Minimize(jig.Compliance()),
                     monitor=[jig.Displacement(tip, (0, 0, -1), name="tip"),
                              jig.ReactionForce(wall, (0, 0, -1), name="wall"),
                              *([jig.ReactionForce(tip, (0, 0, -1), name="spring")] if k else [])])


def test_tip_spring_shares_the_load_in_parallel_with_the_beam():
    bare = propped_beam().analysis().run(gradients=False).responses
    k_tip = 200.0 / bare["tip"]
    for k in (0.3 * k_tip, 3 * k_tip):
        r = propped_beam(k).analysis().run(gradients=False).responses
        assert r["spring"] == pytest.approx(200 * k / (k + k_tip), rel=1e-6), k / k_tip
        assert r["spring"] + r["wall"] == pytest.approx(200.0, rel=1e-9)
        assert r["tip"] == pytest.approx(r["spring"] / k, rel=1e-9)   # mean motion of its nodes


def test_symmetric_model_matches_the_full_one():
    full = propped_beam(500.0).analysis().run(gradients=False).responses
    half = propped_beam(500.0, symmetry="y").analysis().run(gradients=False).responses
    for key in ("compliance", "tip", "wall", "spring"):
        assert half[key] == pytest.approx(full[key], rel=1e-9), key


def test_springs_alone_can_hold_a_part():
    """No Fixed at all: springs along every axis stop every rigid motion."""
    st = dataclasses.replace(propped_beam(), supports=[
        jig.Spring(region("wall", (0, 3, 3), (0.1, 6, 6)), 1e4),
        jig.Spring(region("tip", (40, 3, 3), (0.1, 6, 6)), 1e4)])
    assert st.analysis().run(gradients=False).responses["compliance"] > 0


# -- gradients and backends ----------------------------------------------------------

def gradient_beam():
    t = jig.Param("t", 6.0, bounds=(5, 7))
    return propped_beam(1500.0, t=t)


def test_shape_gradients_match_finite_differences():
    st = gradient_beam()
    an = st.analysis("numpy")
    (p,) = st.design_params()
    x0 = p.value + 0.0137 * (p.bounds[1] - p.bounds[0])
    ev = an.run({"t": x0})
    h = 1e-4 * (p.bounds[1] - p.bounds[0])
    rp = an.run({"t": x0 + h}, False).responses
    rm = an.run({"t": x0 - h}, False).responses
    for lab, g in ev.gradients.items():
        fd = (rp[lab] - rm[lab]) / (2 * h)
        assert g[0] == pytest.approx(fd, rel=2e-3, abs=1e-9 * abs(ev.responses[lab])), lab
    assert abs(ev.gradients["spring"][0]) > 1.0     # the spring's share moves with t


def test_density_gradients_match_finite_differences():
    st = gradient_beam()
    an = st.analysis("numpy")
    rho = np.random.default_rng(3).uniform(0.3, 1.0, an.discretization.grid.n_elements)
    ev = an.run_density(rho)
    for lab in ("compliance", "tip", "spring"):
        g = ev.gradients[lab]
        for e in np.argsort(-np.abs(g))[:3]:
            rp, rm = rho.copy(), rho.copy()
            rp[e] += 1e-6
            rm[e] -= 1e-6
            fd = (an.run_density(rp, False).responses[lab] - an.run_density(rm, False).responses[lab]) / 2e-6
            assert g[e] == pytest.approx(fd, rel=1e-4), (lab, e)


@needs_jax
@pytest.mark.parametrize("solver", ["direct", "cg"])
def test_jax_matches_numpy(solver):
    st = gradient_beam()
    a, b = st.analysis("numpy"), st.analysis(jig.JaxBackend(solver=solver))
    rho = np.random.default_rng(4).uniform(0.3, 1.0, a.discretization.grid.n_elements)
    rtol = 1e-8 if solver == "direct" else 1e-5
    for ea, eb in [(a.run(), b.run()), (a.run_density(rho), b.run_density(rho))]:
        for k, v in ea.responses.items():
            assert eb.responses[k] == pytest.approx(v, rel=rtol), k
            np.testing.assert_allclose(eb.gradients[k], ea.gradients[k], rtol=100 * rtol,
                                       atol=1e-9 * np.abs(ea.gradients[k]).max())


# -- declarations --------------------------------------------------------------------

def test_reaction_offset_is_added_as_is():
    st = propped_beam(500.0)
    st = dataclasses.replace(st, monitor=[*st.monitor, jig.ReactionForce(
        st.supports[1].region, (0, 0, -1), name="spring_plus", offset=1000.0)])
    r = st.analysis().run(gradients=False).responses
    assert r["spring_plus"] == pytest.approx(r["spring"] + 1000.0, rel=1e-12)


@pytest.mark.parametrize("k", [-1.0, 0.0, (1.0, 2.0)])
def test_refuses_bad_stiffness(k):
    with pytest.raises(jig.ModelError, match="total N/mm"):
        jig.Spring(region("r", (0, 0, 0), (1, 1, 1)), k)


def test_springs_along_one_axis_leave_the_part_free():
    st = dataclasses.replace(propped_beam(), supports=[
        jig.Spring(region("wall", (0, 3, 3), (0.1, 6, 6)), (0, 0, 1e4)),
        jig.Spring(region("tip", (40, 3, 3), (0.1, 6, 6)), (0, 0, 1e4))])
    with pytest.raises(jig.ModelError, match="free to"):
        st.analysis()


def test_one_sided_spring_with_symmetry_is_refused():
    st = dataclasses.replace(propped_beam(symmetry="y"), supports=[
        jig.Fixed(region("wall", (0, 3, 3), (0.1, 6, 6))),
        jig.Spring(region("half_tip", (40, 4.5, 3), (0.1, 3, 6)), 100.0)])
    with pytest.raises(jig.ModelError, match="springs"):
        st.analysis()


def test_study_with_springs_round_trips_through_json():
    st = propped_beam(500.0)
    back = jig.from_dict(json.loads(st.to_json()))
    assert back.content_hash() == st.content_hash()
    assert back.supports[1].stiffness == (0.0, 0.0, 500.0)
