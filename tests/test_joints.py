"""Bolted-joint checks (theory manual §9.1): slip, crushing under the head,
opening and the bolt itself, against statics worked by hand.

The parts are blocks bolted to a wall at x = 0 by M6 socket-head bolts,
the boss 8 mm deep, analysed at 1 mm (2 mm for the density model)."""

import json
import math

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.joints import least_preload, ring_speed

PLA, WET = jig.materials.PLA_FFF, jig.materials.NYLON_FFF_WET
M6 = jig.Fastener("M6")
K_B = M6.axial_stiffness(8.0)
HEAD = math.pi / 4 * (10.0 ** 2 - 6.6 ** 2)              # M6 socket head on its clearance hole
A_S = M6.stress_area


def bolt(name="b", at=(0, 10, 10), **kw):
    args = dict(at=at, axis="-x", size="M6", depth=8.0, stiffness=K_B, preload=1_000.0)
    return jig.BoltHole(name, **{**args, **kw})


def limits(constraints):
    return {c.response.label: (c.sense, c.limit) for c in constraints}


def study(bolts, checks, loads, height=20.0, thickness=12.0, material=PLA, voxel=1.0, symmetry=None):
    """A block over ``bolts``, loaded on its far face x = 12 round the bolts'
    axes, with the checks as constraints."""
    top = 12.0
    far = jig.Region("far", G.Difference(G.Box((top, 10, height / 2), (0.1, 20, height)),
                                         G.union(*[G.Cylinder((top, *b.at[1:]), 7.0, 1.0, "x") for b in bolts])
                                         if len(bolts) > 1 else G.Cylinder((top, *bolts[0].at[1:]), 7.0, 1.0, "x")))
    if not isinstance(loads, dict):
        loads = {"": loads}
    shape = G.Box((thickness / 2, 10, height / 2), (thickness, 20, height))
    return jig.Study(
        geometry=G.Difference(shape, G.union(*[b.void() for b in bolts]) if len(bolts) > 1 else bolts[0].void()),
        material=material, domain=jig.Domain((-voxel, -voxel, -voxel), (12 + voxel, 20 + voxel, height + voxel),
                                             voxel=voxel, symmetry=symmetry),
        supports=[s for b in bolts for s in b.supports()],
        loads=[jig.Force(far, f, case) for case, f in loads.items()],
        objective=jig.Minimize(jig.Compliance()), constraints=list(checks))


def run(*a, **kw):
    return study(*a, **kw).analysis().run(gradients=False).responses


# -- the group's friction, on numbers alone ----------------------------------------------

def need(V, M=None, U=None, at=((0.0, 0.0),), ring=3.3, share=None, friction=0.2):
    n = len(at)
    return least_preload(np.asarray(V, float).reshape(n, 2), np.zeros(n) if M is None else np.asarray(M, float),
                         np.zeros(n) if U is None else np.asarray(U, float), np.asarray(at, float),
                         np.full(n, ring), np.ones(n) if share is None else np.asarray(share, float), friction)


def test_ring_speed_is_the_mean_speed_round_the_bore():
    t = np.linspace(0, 2 * np.pi, 200_001)[:-1]
    for a, b in [(3.0, 1.0), (1.0, 3.0), (2.0, 2.0), (0.0, 2.0), (2.0, 0.0), (0.0, 0.0)]:
        mean = np.hypot(a + b * np.cos(t), b * np.sin(t)).mean()
        assert ring_speed(np.array([a]), np.array([b]))[0][0] == pytest.approx(mean, abs=1e-8)


def test_one_bolt_by_hand():
    """In shear V it needs V / mu, plus what the load takes off the face."""
    assert need([30.0, -40.0])[0] == pytest.approx(50.0 / 0.2, rel=1e-9)
    assert need([30.0, -40.0], U=[100.0])[0] == pytest.approx(350.0, rel=1e-9)
    assert need([30.0, -40.0], U=[-100.0])[0] == pytest.approx(150.0, rel=1e-9)   # pressed on: less
    # Turned about its own axis: friction acts on the bore's edge, r = 3.3 mm.
    assert need([0.0, 0.0], M=[66.0])[0] == pytest.approx(66.0 / (0.2 * 3.3), rel=1e-9)


@pytest.mark.parametrize("U", [0.0, 100.0, -100.0])
def test_no_shear_is_finite_and_only_asks_the_joint_to_stay_shut(U):
    value, dV, dM, dU = need([0.0, 0.0], U=[U])
    assert value == U and not dV.any() and not dM.any() and dU == [1.0]


def test_a_group_shares_a_shear_its_bolts_take_unevenly():
    """All 100 N on one bolt of four: the group slips when the four together
    do, at 100 / (4 mu), not when that bolt alone would."""
    square = [(-20, -20), (20, -20), (20, 20), (-20, 20)]
    one = np.zeros((4, 2))
    one[:, 0] = 25.0
    assert need(one, at=square)[0] == pytest.approx(125.0, rel=1e-6)
    alone = max(need([100.0, 0.0])[0], 0.0)
    assert alone == pytest.approx(500.0, rel=1e-9)
    uneven = one * 0.0
    uneven[0, 0] = 100.0                          # at a corner: a force and a couple
    assert 125.0 < need(uneven, at=square)[0] < alone


def test_a_group_in_torsion_by_hand():
    """A couple M on four bolts at radius R (rings of no size): M / (4 mu R)."""
    square = [(-20, -20), (20, -20), (20, 20), (-20, 20)]
    got = need(np.zeros((4, 2)), M=[1000.0, 0, 0, 0], at=square, ring=1e-6)[0]
    assert got == pytest.approx(1000.0 / (4 * 0.2 * 20 * math.sqrt(2)), rel=1e-6)


def test_an_eccentric_force_on_two_bolts_by_hand():
    """F square to the line of two bolts at +-a, e off its middle.  Statics
    leaves no choice: F/2 (1 + e/a) on the nearer bolt."""
    F, a, e = 100.0, 30.0, 12.0
    V = [[0.0, F], [0.0, 0.0]]
    M = [F * (e + a), 0.0]                        # the first bolt is at -a
    got = need(V, M=M, at=[(-a, 0.0), (a, 0.0)], ring=1e-6)[0]
    assert got == pytest.approx(F / 2 * (1 + e / a) / 0.2, rel=1e-5)


def test_least_preload_against_brute_force_and_differences():
    """Random joints: no motion of a fine sweep needs more preload, and the
    derivatives match central differences."""
    rng = np.random.default_rng(3)
    w = rng.normal(size=(400_000, 3))
    for n in (1, 2, 4):
        at = rng.uniform(-30, 30, (n, 2))
        V, M, U = rng.normal(size=(n, 2)) * 60, rng.normal(size=n) * 300, rng.normal(size=n) * 80
        share = rng.uniform(0.7, 1.3, n)
        value, dV, dM, dU = need(V, M, U, at, share=share)
        r = at - at.mean(0)
        turn = w[:, 2] / 25.0
        vx, vy = w[:, :1] - turn[:, None] * r[:, 1], w[:, 1:2] + turn[:, None] * r[:, 0]
        q = ring_speed(np.hypot(vx, vy), np.abs(turn)[:, None] * 3.3)[0]
        work = w[:, 0] * V[:, 0].sum() + w[:, 1] * V[:, 1].sum() + turn * (
            M + r[:, 0] * V[:, 1] - r[:, 1] * V[:, 0]).sum()
        swept = ((work + 0.2 * q @ U) / (0.2 * q @ share)).max()
        assert value >= max(swept, (U / share).max()) - 1e-9 * abs(value)
        assert value == pytest.approx(max(swept, (U / share).max()), rel=2e-3)
        for x, d in ((V, dV), (M, dM), (U, dU)):
            for i in np.ndindex(x.shape):
                keep, h = x[i], 1e-3
                x[i] = keep + h
                up = need(V, M, U, at, share=share)[0]
                x[i] = keep - h
                down = need(V, M, U, at, share=share)[0]
                x[i] = keep
                assert d[i] == pytest.approx((up - down) / (2 * h), rel=1e-4, abs=1e-5)


# -- one bolt, by statics ---------------------------------------------------------------

@pytest.mark.parametrize("y, symmetry", [(10.0, None), (10.0, "y")])
def test_block_on_one_bolt_by_statics(y, symmetry):
    """Pulled off the wall by 90 N and down it by 60 N.  The tension rises by
    Phi 90 N and the face loses the rest; shear 60 N."""
    b = bolt()
    checks = b.checks(PLA)
    r = run([b], checks, (90.0, 0.0, -60.0), symmetry=symmetry)
    phi = (r["bolt_stress[b]"] * A_S - 1_000.0) / 90.0
    assert 0 < phi < 0.5
    off = (1 - phi) * 90.0
    assert r["bearing[b]"] == pytest.approx((1_000.0 + phi * 90.0) / HEAD, rel=1e-9)
    assert r["clamp_left[b]"] == pytest.approx(500.0 - off, rel=1e-6)
    assert r["preload_needed[b]"] == pytest.approx(60.0 / 0.2 + off, rel=1e-4)


def test_limits_and_defaults():
    got = limits(bolt().checks(PLA))
    assert got == {"bearing[b]": ("<=", pytest.approx(82.9 / 1.5)),
                   "bolt_stress[b]": ("<=", pytest.approx(580.0 / 1.5)),
                   "clamp_left[b]": (">=", pytest.approx(500.0 * (1 - 1 / 1.5))),
                   "preload_needed[b]": ("<=", pytest.approx(500.0 / 1.5))}
    got = limits(bolt().checks(PLA, safety=2.0, preload_left=0.8, grade="A2-70"))
    assert got["preload_needed[b]"][1] == pytest.approx(400.0)
    assert got["bolt_stress[b]"][1] == pytest.approx(225.0)


def test_safety_is_a_factor_on_the_load():
    """At the load that just meets the slip limit, 1.5 times it slips: the
    limit without a safety factor."""
    b = bolt()
    load = np.array([90.0, 0.0, -60.0])
    r = run([b], b.checks(PLA), tuple(load))
    k = limits(b.checks(PLA))["preload_needed[b]"][1] / r["preload_needed[b]"]
    r = run([b], b.checks(PLA, safety=1.0), tuple(1.5 * k * load))
    assert r["preload_needed[b]"] == pytest.approx(500.0, rel=1e-6)


def test_an_open_joint_fails_and_more_load_is_always_worse():
    b = bolt()
    checks = b.checks(PLA)
    needed = [run([b], checks, (pull, 0.0, -10.0))["preload_needed[b]"] for pull in (0.0, 400.0, 1_500.0, 6_000.0)]
    assert np.all(np.diff(needed) > 0) and np.isfinite(needed).all()
    assert needed[2] > 500.0 > 500.0 / 1.5 > needed[0]


def test_washer_and_hex_head_areas():
    assert M6.bearing_area == pytest.approx(HEAD)
    assert jig.Fastener("M6", washer=True).bearing_area == pytest.approx(math.pi / 4 * (12 ** 2 - 6.6 ** 2))
    # A hex head bears on the circle inside its flats (10 mm), not its corners (11.05).
    assert jig.Fastener("M6", head="hex").bearing_area == pytest.approx(HEAD)


# -- crushed plastic, told at once ------------------------------------------------------------

def part(b, material):
    return jig.Part(domain=jig.Domain((0, 0, 0), (40, 20, 20), voxel=2.0), material=material, interfaces=[b],
                    objective=jig.Minimize(jig.Compliance()))


def test_preload_that_crushes_pla_is_refused_when_the_part_is_declared():
    """5 kN on an M6 head is 113 MPa; PLA takes 82.9."""
    assert 5_000.0 / HEAD == pytest.approx(112.8, abs=0.1)
    with pytest.raises(jig.ModelError, match=r"113 MPa.*82\.9 MPa.*washer"):
        part(bolt(preload=5_000.0), PLA)
    part(bolt(preload=5_000.0), jig.materials.AL6061_T6)
    part(bolt(preload=5_000.0, fastener=jig.Fastener("M6", washer=True), size=None), PLA)   # 63 MPa


def test_wet_nylon_is_judged_along_the_bolt():
    """Wet nylon has no compressive strength on its sheet, so the tensile one
    counts: 13.7 MPa across the layers, 34.3 along them."""
    b = bolt(preload=700.0)                                          # 15.8 MPa
    flat, upright = WET, WET.oriented(raster="y", build="x")         # bolt along x
    part(b, flat)
    with pytest.raises(jig.ModelError, match=r"15\.8 MPa.*13\.7 MPa"):
        part(b, upright)
    assert limits(b.checks(flat))["bearing[b]"][1] == pytest.approx(34.3 / 1.5)
    with pytest.raises(jig.ModelError, match="at most 404 N"):       # 13.7 / 1.5 on 44.3 mm^2
        b.checks(upright)


def test_wet_nylon_block_by_hand():
    """300 N is about what wet nylon's layers allow an M6 head: 6.8 MPa of
    13.7 / 1.5 = 9.1.  Half of it holds 150 x 0.2 / 1.5 = 20 N of shear."""
    b, wet = bolt(preload=300.0), WET.oriented(raster="y", build="x")
    checks = b.checks(wet)
    got = limits(checks)
    assert got["bearing[b]"][1] == pytest.approx(13.7 / 1.5) and got["preload_needed[b]"][1] == pytest.approx(100.0)
    for shear, holds in ((19.0, True), (21.0, False)):
        r = run([b], checks, (0.0, 0.0, -shear), material=wet)
        assert r["bearing[b]"] == pytest.approx(300.0 / HEAD, rel=1e-2)
        assert r["preload_needed[b]"] == pytest.approx(shear / 0.2, rel=1e-2)
        assert (r["preload_needed[b]"] <= 100.0) == holds


def test_checks_refuse_a_preload_no_design_can_pass():
    with pytest.raises(jig.ModelError, match="67.7 MPa.*82.9 MPa / safety 1.5.*no shape"):
        bolt(preload=3_000.0).checks(PLA)
    with pytest.raises(jig.ModelError, match="proof"):
        bolt(preload=9_000.0).checks(jig.materials.TI6AL4V_AM)


@pytest.mark.parametrize("kw, match", [
    (dict(preload=0.0), "needs its preload"), (dict(stiffness=0.0), "needs its stiffness")])
def test_checks_say_what_the_bolt_lacks(kw, match):
    with pytest.raises(jig.ModelError, match=match):
        bolt(**kw).checks(PLA)


@pytest.mark.parametrize("kw", [dict(friction=0.0), dict(safety=0.5), dict(preload_left=0.0),
                                dict(preload_left=1.1), dict(grade="4.6")])
def test_checks_refuse_nonsense(kw):
    with pytest.raises(jig.ModelError):
        bolt().checks(PLA, **kw)


# -- four bolts, by statics ---------------------------------------------------------------------

def four(**kw):
    return [bolt(f"b{i}", at=(0, y, z), **kw) for i, (y, z) in enumerate([(-6, 10), (26, 10), (-6, 50), (26, 50)])]


def plate(checks, bolts, force, point, symmetry=None, voxel=2.0):
    """A 12 mm plate, y from -16 to 36, z from 0 to 60, on four bolts, with a
    load at ``point`` carried by its front face."""
    front = jig.Region("front", G.Box((12, 10, 30), (0.1, 16, 24)))
    return jig.Study(
        geometry=G.Difference(G.box_between((0, -16, 0), (12, 36, 60)), G.union(*[b.void() for b in bolts])),
        material=PLA, domain=jig.Domain((0, -16, 0), (12, 36, 60), voxel=voxel, symmetry=symmetry),
        supports=[s for b in bolts for s in b.supports()], loads=[jig.RemoteLoad(front, point, force)],
        objective=jig.Minimize(jig.Compliance()), constraints=list(checks))


def test_four_bolt_bracket_by_statics():
    """100 N down, 30 mm off the wall, on the plate's middle: the group
    shares the shear, and the bolts' pulls balance the moment."""
    bolts = four()
    joint = jig.Joint(bolts)
    one_by_one = [c for b in bolts for c in b.checks(PLA) if "preload_needed" in c.response.label]
    st = plate([*joint.checks(PLA), *one_by_one], bolts, (0, 0, -100.0), (30.0, 10.0, 30.0))
    r = st.analysis().run(gradients=False).responses
    off = np.array([500.0 - r[f"clamp_left[b{i}]"] for i in range(4)])          # what the load takes off
    up = np.array([r[f"bolt_stress[b{i}]"] * A_S - 1_000.0 for i in range(4)])  # what it adds to the bolt
    assert (off + up).sum() == pytest.approx(0.0, abs=1e-6)                     # no net pull
    assert off[2] > 0 > off[0] and off[2] == pytest.approx(off[3], rel=1e-3)
    # Friction alone needs 100 / (4 x 0.2) = 125 N a bolt, less nothing: the net pull is
    # what the bolts take.  A joint cannot ask less than its worst face needs to stay shut.
    group = r["preload_needed[joint]"]
    assert group == pytest.approx(max(125.0 + off.sum() / 4, off.max()), rel=1e-3)
    assert group <= max(r[f"preload_needed[b{i}]"] for i in range(4)) + 1e-6    # one by one is stricter


def test_half_model_reads_the_whole_joint():
    bolts = four()
    checks = jig.Joint(bolts).checks(PLA)
    full, half = [plate(checks, bolts, (20.0, 0, -100.0), (30.0, 10.0, 30.0), s).analysis().run(gradients=False)
                  .responses for s in (None, "y")]
    for k, v in full.items():
        assert half[k] == pytest.approx(v, rel=1e-6, abs=1e-6), k


def test_joint_needs_bolts_that_share_a_face():
    with pytest.raises(jig.ModelError, match="axis"):
        jig.Joint([bolt(), bolt("c", axis="-z")])
    with pytest.raises(jig.ModelError, match="name"):
        jig.Joint([bolt(), bolt()])
    with pytest.raises(jig.ModelError, match="at least one"):
        jig.Joint([])


# -- load cases ----------------------------------------------------------------------------------

def test_load_cases():
    b = bolt()
    checks = b.checks(PLA, case=["up", "down"])
    r = run([b], checks, {"up": (0, 0, 80.0), "down": (0, 0, -40.0)})
    assert r["preload_needed[b][up]"] == pytest.approx(2 * r["preload_needed[b][down]"], rel=1e-6)
    b = bolt(preload={"cold": 1_000.0, "hot": 600.0})            # the bolt's own cases by default
    got = limits(b.checks(PLA))
    assert got["preload_needed[b][hot]"][1] == pytest.approx(200.0) and len(got) == 8


# -- a joint that may slip ------------------------------------------------------------------------

def test_slipped_joint_loads_the_shank_and_the_hole():
    b = bolt()
    checks = b.checks(PLA, slips=True)
    got = limits(checks)
    assert "preload_needed[b]" not in got
    assert got["hole_wall[b]"][1] == pytest.approx(82.9 / 1.5)
    r = run([b], checks, (0.0, 0.0, -600.0))
    assert r["hole_wall[b]"] == pytest.approx(600.0 / (6.0 * 8.0), rel=1e-6)
    T = r["bearing[b]"] * HEAD
    assert r["bolt_stress[b]"] == pytest.approx(math.hypot(T, math.sqrt(3) * 600.0) / A_S, rel=1e-6)


# -- gradients ----------------------------------------------------------------------------------------

def two_bolts(symmetry, voxel):
    """Two bolts, the block over the upper one thinner, so that the split of
    the load between them depends on both thicknesses."""
    t1, t2 = jig.Param("t1", 10.0, bounds=(9, 12)), jig.Param("t2", 11.0, bounds=(9, 12))
    bolts = [bolt("lo", at=(0, 10, 10)), bolt("hi", at=(0, 10, 34))]
    checks = jig.Joint(bolts, slips=True).checks(PLA) + jig.Joint(bolts, name="group").checks(PLA)[-1:] \
        + bolts[1].checks(PLA)[-1:]
    front = jig.Region("front", G.Box((4, 10, 44), (8, 16, 0.1)))
    shape = G.union(G.Box((t1 / 2, 10, 11), (t1, 20, 22.5)), G.Box((t2 / 2, 10, 33), (t2, 20, 22)))
    side = 0.0 if symmetry else 25.0
    return jig.Study(
        geometry=G.Difference(shape, G.union(*[b.void() for b in bolts])), material=PLA,
        domain=jig.Domain((0, 0, 0), (12, 20, 44), voxel=voxel, symmetry=symmetry),
        supports=[s for b in bolts for s in b.supports()], loads=[jig.Force(front, (60.0, side, -80.0))],
        objective=jig.Minimize(jig.Compliance()), constraints=checks)


@pytest.mark.parametrize("symmetry", [None, "y"])
def test_shape_gradients_match_finite_differences(symmetry):
    an = two_bolts(symmetry, 2.0).analysis()
    x0 = {"t1": 10.0411, "t2": 11.0411}
    ev, h = an.run(x0), 1e-3
    for i, p in enumerate(x0):
        up, down = (an.run({**x0, p: x0[p] + s * h}, False).responses for s in (1, -1))
        for lab, g in ev.gradients.items():
            assert g[i] == pytest.approx((up[lab] - down[lab]) / (2 * h), rel=2e-4, abs=1e-6), (lab, p)
    for lab in ("preload_needed[group]", "preload_needed[hi]", "hole_wall[hi]", "bearing[hi]"):
        assert np.abs(ev.gradients[lab]).max() > 1e-4, lab            # not a vacuous check


@pytest.mark.parametrize("symmetry", [None, "y"])
def test_density_gradients_match_finite_differences(symmetry):
    an = two_bolts(symmetry, 2.0).analysis()
    rho = np.random.default_rng(5).uniform(0.3, 1.0, an.discretization.grid.n_elements)
    ev = an.run_density(rho)
    for lab in ("preload_needed[group]", "preload_needed[hi]", "bolt_stress[hi]", "bearing[lo]", "clamp_left[hi]"):
        g = ev.gradients[lab]
        for e in np.argsort(-np.abs(g))[:2]:
            up, down = rho.copy(), rho.copy()
            up[e] += 1e-5
            down[e] -= 1e-5
            fd = (an.run_density(up, False).responses[lab] - an.run_density(down, False).responses[lab]) / 2e-5
            assert g[e] == pytest.approx(fd, rel=2e-4), (lab, e)


# -- the body-fitted check and JSON -------------------------------------------------------------------

def test_body_fitted_check_reads_every_joint_check():
    b = bolt()
    st = study([b], b.checks(PLA, slips=True) + b.checks(PLA)[-1:], (90.0, 0.0, -60.0))
    val = jig.validate(st, size=2.5)
    assert not val.not_checked
    r = val.responses
    off = 500.0 - r["clamp_left[b]"]
    assert r["preload_needed[b]"] == pytest.approx(60.0 / 0.2 + off, rel=0.02)
    assert r["hole_wall[b]"] == pytest.approx(60.0 / 48.0, rel=1e-3)
    assert r["bearing[b]"] * HEAD - 1_000.0 + off == pytest.approx(90.0, rel=1e-3)      # equilibrium


def test_round_trips_through_json():
    bolts = four()
    st = plate(jig.Joint(bolts).checks(PLA) + bolts[0].checks(PLA, slips=True)[-1:], bolts, (0, 0, -100.0),
               (30.0, 10.0, 30.0))
    back = jig.from_dict(json.loads(st.to_json()))
    assert back.to_dict() == st.to_dict()
    a, b = (s.analysis().run(gradients=False).responses for s in (st, back))
    assert a == b
    joint = jig.Joint(bolts, friction=0.15)
    assert jig.from_dict(json.loads(joint.to_json())).to_dict() == joint.to_dict()
