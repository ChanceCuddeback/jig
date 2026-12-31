"""Contact between elastic bodies (theory manual §3.11), on the voxel grid and
the body-fitted mesh: against a rigid obstacle's limit, beam theory, finite
differences and CalculiX."""

import json

import numpy as np
import pytest

import jig
from jig import geometry as G

B = G.box_between
E, NU = 3000.0, 0.3


def plastic(modulus=E):
    return jig.Material("plastic", modulus, NU, 1000.0, 50.0)


@pytest.fixture
def mesher():
    pytest.importorskip("pytetwild", reason="the body-fitted check needs pytetwild")


def plate(modulus=E, thick=6.0):
    """A plate behind x = 0, held at its back."""
    back = jig.Region("back", B((-thick - 0.1, -20, -20), (-thick + 0.1, 40, 60)))
    return jig.Body("plate", B((-thick, 0, -6), (0, 12, 42)), plastic(modulus), supports=[jig.Fixed(back)],
                    lo=(-thick, 0, -6), hi=(0, 12, 42))


def bolted_arm(against, voxel=3.0, symmetry=None, monitor=(), mu=0.3, load=20.0):
    """An arm that one bolt pulls on a wall, as in ``test_contact.py``."""
    t, r = jig.Param("t", 5.3, bounds=(3, 8)), jig.Param("r", 3.1, bounds=(1, 5))
    part = G.union(B((0, 0, 0), (t, 12, 36)), G.Capsule((2, 6, 30), (26, 6, 30), r), blend=2.0)
    seat = jig.Region("seat", B((2.9, 2.9, 14.9), (3.1, 9.1, 18.1)))
    tip = jig.Region("tip", B((23.9, 2.9, 26.9), (24.1, 9.1, 33.1)))
    return jig.Study(part, plastic(), jig.Domain((0, 0, 0), (30, 12, 36), voxel, symmetry=symmetry),
                     [jig.Spring(seat, (2e4, 0, 0), preload=(-300.0, 0, 0))], [jig.Force(tip, (0, 0, -load))],
                     jig.Minimize(jig.Mass()), contacts=[jig.Contact("wall", against, friction=mu)],
                     monitor=[jig.ContactForce("wall"), jig.ContactPressure("wall"),
                              jig.ReactionForce(seat, (1, 0, 0), name="bolt"),
                              jig.Displacement(tip, (0, 0, -1), name="sag"), jig.Compliance(), *monitor])


def readings(body):
    face = jig.Region("face", B((-0.1, 3, 12), (0.1, 9, 20)))
    return [body.response(jig.MaxVonMises(ignore_near_bcs=1)),
            body.response(jig.Displacement(face, (1, 0, 0), name="push")),
            body.response(jig.ReactionForce(body.supports[0].region, (1, 0, 0), name="back"))]


AT = {"t": 5.317, "r": 3.137}


# -- on the voxel grid --------------------------------------------------------------------------

def test_a_body_that_hardly_gives_is_a_rigid_obstacle():
    rigid = bolted_arm(B((-20, -20, -20), (0, 40, 60))).evaluate(AT, backend="numpy")
    stiff = bolted_arm(plate(1e9)).evaluate(AT, backend="numpy")
    for k, v in rigid.responses.items():
        assert stiff.responses[k] == pytest.approx(v, rel=1e-5), k
        np.testing.assert_allclose(stiff.gradients[k], rigid.gradients[k], rtol=1e-4, atol=1e-9)


def test_what_presses_one_body_presses_the_other_and_half_is_the_whole():
    full, half = (bolted_arm(b, symmetry=s, voxel=2.0, monitor=readings(b)).evaluate(AT, backend="numpy")
                  for s, b in ((None, plate()), ("y", plate())))
    r = full.responses
    assert r["bolt"] == pytest.approx(r["contact_force[wall]"], rel=1e-6)
    assert r["plate.back"] == pytest.approx(-r["contact_force[wall]"], rel=1e-6)
    assert r["plate.push"] < 0
    for k in ("contact_force[wall]", "sag", "compliance", "plate.push", "plate.back"):
        assert half.responses[k] == pytest.approx(r[k], rel=1e-6)
        np.testing.assert_allclose(half.gradients[k], full.gradients[k], rtol=1e-5)
    assert full.peaks["plate.max_von_mises"] > r["contact_force[wall]"] / (12 * 48)      # its mean pressure


@pytest.mark.parametrize("mu, load", [(0.3, 20.0), (0.15, 30.0)])
def test_shape_gradients_reach_through_the_other_body(mu, load):
    body = plate()
    an, h = bolted_arm(body, mu=mu, load=load, monitor=readings(body)).analysis("numpy"), 1e-4
    e = an.run(AT)
    for i, n in enumerate(e.design):
        up, down = (an.run({**AT, n: AT[n] + s * h}, gradients=False).responses for s in (1, -1))
        for k, g in e.gradients.items():
            fd = (up[k] - down[k]) / (2 * h)
            assert g[i] == pytest.approx(fd, rel=3e-3, abs=2e-3 * abs(e.responses[k])), (k, n)


def test_density_gradients_reach_through_the_other_body():
    body = plate()
    an, rng = bolted_arm(body, monitor=readings(body)).analysis("numpy"), np.random.default_rng(0)
    solid = an.run(AT, gradients=False).fields["rho"]
    rho = 0.8 * solid + 0.15 + 0.05 * rng.random(solid.size)
    e, d, h = an.run_density(rho), rng.standard_normal(solid.size) * (rho < 0.95), 2e-4
    up, down = (an.run_density(rho + s * h * d, gradients=False).responses for s in (1, -1))
    for k, g in e.gradients.items():
        assert g @ d == pytest.approx((up[k] - down[k]) / (2 * h), rel=5e-3, abs=1e-6), k


def yoke(voxel=2.0, load=100.0):
    """A block that hangs its load on the middle of a beam held at both ends,
    which nothing else holds: the beam reaches past the block's domain."""
    ends = [jig.Region(n, B((x - 0.1, -1, -1), (x + 0.1, 13, 13))) for n, x in (("left", -30.0), ("right", 42.0))]
    beam = jig.Body("beam", B((-30, 2, 0), (42, 10, 8)), plastic(), supports=[jig.Fixed(e) for e in ends],
                    lo=(-30, 0, 0), hi=(42, 12, 8))
    under = jig.Region("under", B((3.9, -1, 7.9), (8.1, 13, 8.1)))
    mid = jig.Region("mid", B((5.9, 1, -0.1), (6.1, 11, 8.1)))
    top = jig.Region("top", B((-1, -1, 15.9), (13, 13, 17)))
    return jig.Study(B((4, 0, 8), (8, 12, 16)), plastic(), jig.Domain((0, 0, 8), (12, 12, 16), voxel), [],
                     [jig.Force(top, (0, 0, -load))], jig.Minimize(jig.Mass()),
                     contacts=[jig.Contact("saddle", beam, friction=0.3)],
                     monitor=[jig.ContactForce("saddle"), jig.Displacement(under, (0, 0, -1), name="under"),
                              beam.response(jig.Displacement(mid, (0, 0, -1), name="middle"))])


def test_a_block_on_a_beam_bends_it_by_beam_theory():
    """Clamped ends, L = 72 mm, 8 x 8 mm, F over 4 mm of the middle: bending
    and shear.  Neither body could stand without the other's contact."""
    L, b, F = 72.0, 8.0, 100.0
    exact = F * L ** 3 / (192 * E * b ** 4 / 12) + F * L / (4 * (5 / 6) * E / (2 * (1 + NU)) * b ** 2)
    r = yoke().evaluate({}, gradients=False, backend="numpy").responses
    assert r["contact_force[saddle]"] == pytest.approx(F, rel=1e-6)
    assert r["beam.middle"] == pytest.approx(exact, rel=0.05)
    assert r["beam.middle"] < r["under"] < r["beam.middle"] + 0.02


# -- on the body-fitted mesh ----------------------------------------------------------------------

@pytest.mark.parametrize("modulus, load, closed, slips", [(E, (150, 0, 100), 1.0, 0.32), (E, (60, 0, 500), 0.64, 0.30),
                                                         (1000.0, (60, 20, 600), 0.57, 0.30)])
def test_two_elastic_blocks_match_calculix(modulus, load, closed, slips, tmp_path):
    """Meshes that do not match, pressed together and then pulled at one end
    until part of the joint slides and part of it lifts."""
    from jig import calculix
    from jig.body_fitted import MeshModel, TetElasticity, boundary_faces
    from jig.physics.contact import STICK
    from jig.physics.elasticity import Elasticity
    from jig.physics.tet import box_tets, tet10_from_tet4
    (L, b, H), lo, hi = (30.0, 8.0, 12.0), (-6.0, -3.0, -9.0), (36.0, 11.0, 0.0)
    upper, lower = (tet10_from_tet4(*box_tets(*x)) for x in (((0, 0, 0), (L, b, H), (10, 3, 4)), (lo, hi, (14, 5, 3))))
    top = jig.Region("top", B((-1, -1, H - 0.01), (L + 1, b + 1, H + 1)))
    edge = jig.Region("edge", B((-0.01, -1, H - 0.01), (0.01, b + 1, H + 0.01)))
    end = jig.Region("end", B((L - 0.01, -1, -1), (L + 1, b + 1, H + 1)))
    foot = jig.Region("foot", B((-20, -20, -10), (60, 60, -8.99)))
    base = jig.Body("base", B(lo, hi), plastic(modulus), supports=[jig.Fixed(foot)], lo=lo, hi=hi)
    s = jig.Study(B((0, 0, 0), (L, b, H)), plastic(), jig.Domain((0, 0, 0), (L, b, H), 3.0),
                  [jig.Spring(top, (0, 0, 1e-6), (0, 0, -1500)), jig.Fixed(edge, "xy")], [jig.Force(end, load)],
                  jig.Minimize(jig.Mass()), contacts=[jig.Contact("joint", base, friction=0.3)])
    mm = MeshModel(s, {}, upper, boundary_faces(upper)[0], 3.0, shape=s.geometry)
    sub = base.study(s)
    mm.mates["base"] = MeshModel(sub, {}, lower, boundary_faces(lower)[0], 3.0, shape=sub.geometry)
    ours = TetElasticity(Elasticity(), mm)
    ours.solve({})
    found, k, rest = ours.found[0], ours.points.kn[0], np.zeros(3 * lower.n_nodes)
    assert ((found.gap <= 0).mean(), found.slips.mean()) == pytest.approx((closed, slips), abs=0.04)
    press, pull = (np.concatenate([f[0], rest]) for f in (ours.preload, ours.F))
    theirs = calculix.solve_contact(upper.nodes, upper.tets, ours.mats[0], 0.0, k, 0.3, STICK * k, [press, press + pull],
                                    tmp_path, under=(lower.nodes, lower.tets, ours.mates[0].mats[0], ours.mates[0].fixed),
                                    held=ours.fixed)[-1]
    assert np.abs(ours.together[0] - theirs).max() < 3e-3 * np.abs(theirs).max()


@pytest.mark.usefixtures("mesher")
def test_the_two_models_read_the_same_bodies():
    a, b = yoke().evaluate({}, gradients=False, backend="numpy").responses, jig.validate(yoke(), {}, 2.5)
    assert b.responses["contact_force[saddle]"] == pytest.approx(100.0, rel=1e-6)
    for k in ("under", "beam.middle"):
        assert a[k] == pytest.approx(b.responses[k], rel=0.05), k
    body = plate()
    s = bolted_arm(body, voxel=1.5, monitor=readings(body))
    a, b = s.evaluate(AT, backend="numpy").responses, jig.validate(s, AT, 2.0)
    # Over 14 meshes: bolt 0.3 to 2.2%; sag 4 to 11%, most of it the grid's (at 1 mm it is 4.5% closer);
    # push, a dent of 4 um, -6 to 17%.
    for k, tol in (("bolt", 0.04), ("plate.back", 0.04), ("sag", 0.17), ("plate.push", 0.25)):
        assert a[k] == pytest.approx(b.responses[k], rel=tol), k
    assert b.buckling[""] > 5 and b.unaveraged["plate.max_von_mises"] > 0


# -- declarations ----------------------------------------------------------------------------------

def test_bodies_are_declared_saved_and_refused():
    body = plate()
    s = bolted_arm(body, monitor=readings(body))
    back = jig.from_dict(json.loads(json.dumps(s.to_dict())))
    assert [b.name for b in back.bodies] == ["plate"] and back.content_hash() == s.content_hash()
    assert [r.label for r in s.monitor[-3:]] == ["plate.max_von_mises", "plate.push", "plate.back"]
    assert back.evaluate(AT, gradients=False, backend="numpy").responses["plate.push"] == pytest.approx(
        s.evaluate(AT, gradients=False, backend="numpy").responses["plate.push"], rel=1e-9)
    s.contacts.append(jig.Contact("again", plate(1000.0)))
    with pytest.raises(jig.ModelError, match="two different bodies"):
        s.bodies
    with pytest.raises(jig.ModelError, match="touch itself"):
        jig.Contact("self", body, of=body)
    assert body.volume(s.domain) == pytest.approx(6 * 12 * 48)
    lost = bolted_arm(plate(), monitor=[jig.BodyResponse("plank", jig.Compliance())])
    with pytest.raises(jig.ModelError, match="no body 'plank'"):
        lost.evaluate(AT, backend="numpy")


def test_a_body_that_nothing_holds_is_refused():
    loose = plate()
    loose.supports = []
    with pytest.raises(jig.ModelError, match="nothing holds the part"):
        bolted_arm(loose).evaluate(AT, backend="numpy")


def test_a_body_may_rest_on_a_rigid_floor():
    """Two blocks on a floor: ``of`` says whose surface the lower contact is."""
    lower = jig.Body("lower", B((0, 0, -6), (12, 12, 0)), plastic(), lo=(0, 0, -6), hi=(12, 12, 0))
    top = jig.Region("top", B((-1, -1, 5.9), (13, 13, 7)))
    s = jig.Study(B((0, 0, 0), (12, 12, 6)), plastic(), jig.Domain((0, 0, 0), (12, 12, 6), 2.0), [],
                  [jig.Force(top, (0, 0, -144.0))], jig.Minimize(jig.Mass()),
                  contacts=[jig.Contact("joint", lower, friction=0.2),
                            jig.Contact("floor", B((-9, -9, -20), (30, 30, -6)), friction=0.2, of=lower)],
                  monitor=[jig.ContactForce("joint"), jig.ContactForce("floor"), jig.Displacement(top, name="down")])
    r = s.evaluate({}, gradients=False, backend="numpy").responses
    assert r["contact_force[joint]"] == pytest.approx(144.0, rel=1e-6)
    assert r["contact_force[floor]"] == pytest.approx(144.0, rel=1e-6)
    assert r["down"] == pytest.approx(12 / E + 3 * 2.0 / (10 * E), rel=0.12)   # 1 MPa through 12 mm, and what the contacts give


# -- bolted to each other ----------------------------------------------------------------------------

def lap(pull=0.0, preload=400.0, lift=0.0, voxel=2.0, symmetry="y", modulus=E):
    """A strap, 6 mm thick, bolted on the end of another that is held at its far end."""
    wide = dict(fastener=jig.Fastener("M4", washer=True), stiffness=4e4, preload=preload, contact=True)
    under = jig.Body("under", None, plastic(modulus), lo=(-30, 0, -6), hi=(14, 16, 0))
    bolt = jig.BoltHole("b", at=(6, 8, 0), axis="-z", depth=6.0, through=under, nut=6.0, **wide)
    under.shape = G.Difference(B((-30, 0, -6), (14, 16, 0)), bolt.shank())
    held = jig.Region("held", B((-30.1, -1, -9), (-29.9, 20, 9)))
    under.supports = [jig.Fixed(held)]
    end = jig.Region("end", B((41.9, -1, -1), (42.1, 20, 6.1)))
    s = jig.Study(G.Difference(B((-2, 0, 0), (42, 16, 6)), G.Cylinder((6, 8, 3), bolt.clearance / 2, 20.0, "z")), plastic(),
                  jig.Domain((-2, 0, 0), (42, 16, 8), voxel, symmetry=symmetry), bolt.supports(),
                  [jig.Force(end, (pull, 0, lift))], jig.Minimize(jig.Mass()),
                  contacts=[jig.Contact("lap", under, friction=0.3)],
                  monitor=[jig.ContactForce("lap"), bolt.tension(), jig.Displacement(end, (0, 0, 1), name="rise"),
                           jig.Displacement(end, (1, 0, 0), name="along"),
                           under.response(jig.ReactionForce(held, (1, 0, 0), name="root")),
                           under.response(jig.ReactionForce(held, (0, 0, 1), name="up")),
                           under.response(jig.ReactionForce(bolt.nut_region, (0, 0, 1), name="nut"))])
    return s, bolt


def test_a_tightened_joint_squeezes_itself_and_loads_nothing_else():
    s, _ = lap()
    r = s.evaluate({}, gradients=False, backend="numpy").responses
    assert r["tension[b]"] == pytest.approx(400.0, rel=1e-6)
    assert r["contact_force[lap]"] == pytest.approx(400.0, rel=1e-6)
    assert r["under.nut"] == pytest.approx(-400.0, rel=1e-6)
    assert abs(r["under.root"]) < 1e-6 and abs(r["under.up"]) < 1e-6


def test_friction_carries_a_lap_joint_until_it_slides_off():
    s, _ = lap(pull=100.0)                                 # 0.3 x 400 N = 120 N
    r = s.evaluate({}, gradients=False, backend="numpy").responses
    assert r["under.root"] == pytest.approx(100.0, rel=1e-6)
    with pytest.raises(jig.ModelError, match="nothing holds the part"):
        lap(pull=130.0)[0].evaluate({}, gradients=False, backend="numpy")


def test_half_a_bolted_joint_is_the_whole():
    full, half = (lap(pull=40.0, lift=4.0, symmetry=a)[0].evaluate({}, backend="numpy") for a in (None, "y"))
    for k, v in full.responses.items():
        assert half.responses[k] == pytest.approx(v, rel=1e-6), k


def test_gradients_reach_through_a_bolt_between_bodies():
    s, _ = lap(pull=40.0, lift=4.0)
    t = jig.Param("thick", 6.0, bounds=(4, 8))
    s.geometry = G.Difference(B((-2, 0, 0), (42, 16, t)), s.geometry.cut)
    an, h = s.analysis("numpy"), 1e-4
    e = an.run({"thick": 6.23})
    up, down = (an.run({"thick": 6.23 + a * h}, gradients=False).responses for a in (1, -1))
    for k, g in e.gradients.items():
        fd = (up[k] - down[k]) / (2 * h)
        assert g[0] == pytest.approx(fd, rel=3e-3, abs=1e-3 * abs(e.responses[k]) + 1e-8), k


@pytest.mark.usefixtures("mesher")
def test_a_bolt_through_two_bodies_on_the_body_fitted_mesh():
    s, _ = lap(pull=5.0, lift=4.0)
    a, v = s.evaluate({}, gradients=False, backend="numpy").responses, jig.validate(s, {}, 2.0)
    b = v.responses
    assert b["tension[b]"] - 4.0 == pytest.approx(b["contact_force[lap]"], rel=1e-3)
    assert b["under.root"] == pytest.approx(5.0, rel=1e-6) and b["under.up"] == pytest.approx(4.0, rel=1e-4)
    assert a["tension[b]"] == pytest.approx(b["tension[b]"], rel=0.03)
    assert a["rise"] == pytest.approx(b["rise"], rel=0.05)
    assert v.buckling[""] > 5


def test_a_bolt_through_a_body_is_refused_where_it_makes_no_sense():
    s, bolt = lap()
    with pytest.raises(jig.ModelError, match="needs contact=True and nut="):
        jig.BoltHole("c", at=(0, 0, 0), axis="-z", through=bolt.through)
    with pytest.raises(jig.ModelError, match="go together"):
        jig.Spring(bolt.seat_region, 1.0, anchor_on=bolt.through)
    s.contacts = [jig.Contact("lap", B((-40, -9, -9), (40, 40, 0)), friction=0.3)]
    s.monitor = []
    with pytest.raises(jig.ModelError, match="no contact of the study names"):
        s.evaluate({}, backend="numpy")
    soft = jig.materials.NYLON_FFF_WET.oriented(raster="x", build="z")
    hard = jig.materials.PLA_FFF.oriented(raster="x", build="z")
    limits = []
    for m in (hard, soft):
        bolt.through.material = m
        limits.append(jig.Joint([bolt]).checks(hard)[0].limit)
    assert limits[1] < limits[0]                           # the nut crushes the softer body first


def test_a_part_is_generated_bolted_to_an_elastic_body():
    """Through ``Part``, ``BoltHole`` and ``generate``, with a limit on the
    other body; the pull on a stiff body doubles in a lever, as on fixed ground."""
    under = jig.Region("foot", B((-1, -1, -9), (61, 21, -5.9)))
    base = jig.Body("base", None, plastic(1e6), supports=[jig.Fixed(under, "xy"), jig.Fixed(
        jig.Region("rim", B((-1, -1, -9), (1, 21, 1))), "z"), jig.Fixed(jig.Region("rim2", B((59, -1, -9), (61, 21, 1))), "z")],
        lo=(0, 0, -6), hi=(60, 20, 0))
    bolt = jig.BoltHole("b", at=(30, 10, 0), axis="-z", depth=10.0, stiffness=2e4, preload=200.0, contact=True,
                        through=base, nut=6.0, fastener=jig.Fastener("M6", washer=True))
    base.shape = G.Difference(B((0, 0, -6), (60, 20, 0)), bolt.shank())
    pad = jig.LoadPad("end", at=(60, 10, 5), normal="+x", size=(20, 10), force=(0, 0, 100.0))
    stress = base.response(jig.MaxVonMises(ignore_near_bcs=4))
    part = jig.Part(jig.Domain((0, 0, 0), (60, 20, 10), 2.5), plastic(2e5), [bolt, pad], jig.Minimize(jig.Compliance()),
                    constraints=[jig.Volume() <= 8000.0, stress <= 100.0], contacts=[jig.Contact("joint", base, friction=0.2)],
                    monitor=[bolt.tension(), jig.ContactForce("joint")])
    solid = part.to_study(G.Difference(B((0, 0, 0), (60, 20, 10)), bolt.void()))
    an = solid.analysis("numpy")
    mask, at = (an.discretization.mates["base"].stress_mask(4.0), an.discretization.mates["base"].centers)
    under_nut = np.hypot(at[:, 0] - 30, at[:, 1] - 10) < 6
    assert not mask[under_nut & (at[:, 2] < -3)].any() and mask[at[:, 0] == 16.25].any()
    r = an.run({}, gradients=False).responses
    assert r["tension[b]"] - 100.0 == pytest.approx(r["contact_force[joint]"], rel=1e-6)
    pad.force = (0.0, 0.0, 200.0)
    r = part.to_study(solid.geometry).evaluate(gradients=False, backend="numpy").responses
    assert r["tension[b]"] == pytest.approx(400.0, rel=0.05)
    pad.force = (0.0, 0.0, 100.0)
    res = jig.generate(part, maxiter=4, beta_every=2, validate=False, verbose=False)
    last = res.final.responses
    assert last["volume"] < 9000.0 and stress.response.label == "max_von_mises" and last[stress.label] > 0
    assert last[stress.label] == pytest.approx(res.final.peaks[stress.label], rel=0.5)
