"""Contact against rigid shapes (theory manual §3.10), on the body-fitted
mesh and the voxel grid: lift-off, friction, interference, Hertz, prying and
a tightened bolt, against closed forms and CalculiX."""

import json

import numpy as np
import pytest
import scipy.sparse as sp

import jig
from jig import geometry as G

B = G.box_between
E, NU = 3000.0, 0.3
PLASTIC = jig.Material("plastic", E, NU, 1000.0, 50.0)
STEEL = jig.Material("steel", 200_000.0, NU, 7800.0, 500.0)
needs_mesher = pytest.mark.usefixtures("mesher")


@pytest.fixture
def mesher():
    pytest.importorskip("pytetwild", reason="the body-fitted check needs pytetwild")


def floor(**k):
    return jig.Contact("floor", B((-50, -50, -20), (80, 80, 0)), **k)


def study(shape, lo, hi, loads, contacts, supports=(), monitor=(), material=PLASTIC):
    names = [r for c in contacts for r in (jig.ContactForce(c.name), jig.ContactPressure(c.name))]
    return jig.Study(shape, material, jig.Domain(lo, hi, 2.0), list(supports), loads, jig.Minimize(jig.Mass()),
                     contacts=contacts, monitor=[*names, *monitor])


# -- on the body-fitted mesh --------------------------------------------------------------------

@needs_mesher
@pytest.mark.parametrize("e", [0.0, 3.0, 7.5, 10.0])
def test_a_block_on_a_soft_bed_lifts_off_past_a_sixth_of_its_length(e):
    """F at eccentricity e on a stiff block, length L: the pressure is linear
    and all of the base touches up to e = L/6, then only 3 (L/2 - e) of it."""
    L, b, H, F = 30.0, 10.0, 16.0, 3000.0
    top = jig.Region("top", B((-1, -1, H - 0.1), (L + 1, b + 1, H + 1)))
    s = study(B((0, 0, 0), (L, b, H)), (0, 0, -2), (L, b, H), [jig.RemoteLoad(top, (L / 2 + e, b / 2, H), (0, 0, -F))],
              [floor(friction=0.2, stiffness=20.0)], material=STEEL)
    v = jig.validate(s, {}, 4.0)
    exact = F / (L * b) * (1 + 6 * e / L) if e <= L / 6 else 2 * F / (3 * b * (L / 2 - e))
    assert v.responses["contact_force[floor]"] == pytest.approx(F, rel=1e-6)
    assert v.responses["contact_pressure[floor]"] == pytest.approx(exact, rel=0.03)


@pytest.mark.parametrize("load, closed, slips", [((150, 0, 100), 1.0, 0.45), ((60, 0, 500), 0.57, 0.29),
                                                 ((60, 20, 600), 0.43, 0.29)])
def test_pressing_then_loading_matches_calculix(load, closed, slips, tmp_path):
    """The same mesh, penalty and friction, pressed on the floor and then
    pulled at one end until part of it slides and part of it lifts."""
    from jig import calculix
    from jig.body_fitted import MeshModel, TetElasticity, boundary_faces
    from jig.physics.contact import PENALTY, STICK
    from jig.physics.elasticity import Elasticity
    from jig.physics.tet import box_tets, tet10_from_tet4
    L, b, H, h = 30.0, 8.0, 12.0, 3.0
    mesh = tet10_from_tet4(*box_tets((0, 0, 0), (L, b, H), (10, 3, 4)))
    top = jig.Region("top", B((-1, -1, H - 0.01), (L + 1, b + 1, H + 1)))
    end = jig.Region("end", B((L - 0.01, -1, -1), (L + 1, b + 1, H + 1)))
    s = study(B((0, 0, 0), (L, b, H)), (0, 0, 0), (L, b, H), [jig.Force(end, load)], [floor(friction=0.3)],
              supports=[jig.Spring(top, (0, 0, 1e-6), (0, 0, -1500))])
    ours = TetElasticity(Elasticity(), MeshModel(s, {}, mesh, boundary_faces(mesh)[0], h, shape=s.geometry))
    u = ours.solve({})["displacement"][0]
    found, press, k = ours.found[0], ours.preload[0], PENALTY * E / h
    assert ((found.gap <= 0).mean(), found.slips.mean()) == pytest.approx((closed, slips), abs=0.02)
    theirs = calculix.solve_contact(mesh.nodes, mesh.tets, ours.mats[0], 0.0, k, 0.3, STICK * k,
                                    [press, press + ours.F[0]], tmp_path)[-1]
    assert np.abs(u - theirs).max() < 2e-3 * np.abs(u).max()


CUBE_TOP = jig.Region("top", B((-1, -1, 9.9), (11, 11, 11)))


def pushed_cube(side, down=1000.0, mu=0.3):
    return study(B((0, 0, 0), (10, 10, 10)), (-2, -2, -2), (12, 12, 12), [jig.Force(CUBE_TOP, (side, 0, -down))],
                 [floor(friction=mu)], monitor=[jig.Displacement(CUBE_TOP, (0, 0, -1), name="down")])


@needs_mesher
def test_friction_holds_up_to_mu_n_and_no_further():
    """A cube that nothing but the floor holds."""
    v = jig.validate(pushed_cube(297.0), {}, 3.0)
    assert v.responses["contact_force[floor]"] == pytest.approx(1000.0, rel=1e-6)
    assert v.responses["down"] == pytest.approx(1000.0 * 10 / (E * 100), rel=0.1)
    with pytest.raises(jig.ModelError, match="nothing holds the part"):
        jig.validate(pushed_cube(303.0), {}, 3.0)                    # past 0.3 x 1000 N
    with pytest.raises(jig.ModelError, match="nothing holds the part"):
        jig.validate(pushed_cube(0.0, down=-10.0), {}, 3.0)          # lifted
    with pytest.raises(jig.ModelError, match="free to"):
        jig.validate(pushed_cube(0.0, mu=0.0), {}, 3.0)              # nothing resists sliding at all


@needs_mesher
def test_a_cylinder_on_a_plane_is_hertz():
    """Line contact, plane strain: R = 20 mm, 100 N/mm, half width 0.88 mm."""
    R, W, per = 20.0, 2.0, 100.0
    cap = G.Intersection(G.Cylinder((0, W / 2, R), R, 3 * W, "y"), B((-6, 0, -1), (6, W, 6)))
    top = jig.Region("top", B((-20, -1, 5.95), (20, W + 1, 9)))
    ends = jig.Region("ends", G.union(B((-20, -1, -1), (20, 0.01, 20)), B((-20, W - 0.01, -1), (20, W + 1, 20))))
    s = study(cap, (-6, 0, 0), (6, W, 6), [jig.Force(top, (0, 0, -per * W))], [floor()],
              supports=[jig.Fixed(top, "x"), jig.Fixed(ends, "y")])
    v = jig.validate(s, {}, 0.6)
    a = np.sqrt(4 * per * R * (1 - NU ** 2) / (np.pi * E))
    assert v.responses["contact_force[floor]"] == pytest.approx(per * W, rel=1e-6)
    assert v.responses["contact_pressure[floor]"] == pytest.approx(2 * per / (np.pi * a), rel=0.25)   # one point, random mesh


@needs_mesher
def test_a_pin_too_big_for_its_hole_is_a_press_fit():
    """Lame: a rigid pin 0.02 mm over size in a ring of 5 and 10 mm, plane strain."""
    a, c, W, d = 5.0, 10.0, 3.0, 0.02
    ring = G.Difference(G.Cylinder((0, W / 2, 0), c, W, "y"), G.Cylinder((0, W / 2, 0), a, 3 * W, "y"))
    ends = jig.Region("ends", G.union(B((-20, -1, -20), (20, 0.01, 20)), B((-20, W - 0.01, -20), (20, W + 1, 20))))
    pin = jig.Contact("pin", G.Cylinder((0, 0, 0), a + d, 20, "y"))
    s = study(ring, (-10, 0, -10), (10, W, 10), [], [pin], supports=[
        jig.Fixed(ends, "y"), jig.Fixed(jig.Region("r", B((9.5, -1, -0.3), (11, 9, 0.3))), "z"),
        jig.Fixed(jig.Region("l", B((-11, -1, -0.3), (-9.5, 9, 0.3))), "z"),
        jig.Fixed(jig.Region("t", B((-0.3, -1, 9.5), (0.3, 9, 11))), "x")])
    v = jig.validate(s, {}, 1.6)
    Es, ns = E / (1 - NU ** 2), NU / (1 - NU)
    p = d * Es / (a * ((c * c + a * a) / (c * c - a * a) + ns))
    assert v.responses["contact_force[pin]"] / (2 * np.pi * a * W) == pytest.approx(p, rel=0.03)


@needs_mesher
@pytest.mark.parametrize("pull", [500.0, 2500.0])
def test_a_tightened_bolt_follows_its_joint_diagram(pull):
    """A block pressed on the floor by a bolt of stiffness kb and pulled up by
    F.  While it touches, the bolt takes kb / (kb + kp) of F, with kp the
    block's; past the preload's worth it carries all of F."""
    P, kb = 1000.0, 20_000.0
    top = jig.Region("top", B((-1, -1, 9.9), (11, 11, 11)))
    s = study(B((0, 0, 0), (10, 10, 10)), (0, 0, -2), (10, 10, 10), [jig.Force(top, (0, 0, pull))], [floor(friction=0.3)],
              supports=[jig.Spring(top, (1.0, 1.0, kb), preload=(0, 0, -P))],
              monitor=[jig.ReactionForce(top, (0, 0, 1), name="bolt")])
    v = jig.validate(s, {}, 3.0)
    kp = 1.0 / (10.0 / (E * 100) + 3.0 / (10.0 * E * 100))          # the block and the contact's own give
    opens = P * (kb + kp) / kp
    bolt = P + pull * kb / (kb + kp) if pull < opens else pull
    assert v.responses["bolt"] == pytest.approx(bolt, rel=0.01)
    assert v.responses["contact_force[floor]"] == pytest.approx(max(bolt - pull, 0.0), abs=0.01 * P)


@needs_mesher
def test_a_column_that_only_leans_on_a_wall_buckles_as_if_it_were_not_there():
    """Contacts that do not touch brace nothing: Euler's fixed-free load,
    beside a wall 0.05 mm off; pressed on the wall, it is stiffer."""
    b, w, L = 4.0, 12.0, 60.0                         # wide, so that it cannot go sideways instead
    end, base = jig.Region("end", B((-1, -1, L - 0.1), (9, 19, L + 1))), jig.Region("base", B((-1, -1, -1), (9, 19, 0.1)))
    def factor(gap, push):
        s = study(B((0, 0, 0), (b, w, L)), (0, 0, 0), (b, w, L), [jig.Force(end, (push, 0, -10.0))],
                  [jig.Contact("wall", B((-30, -30, L / 2), (-gap, 30, 2 * L)))], supports=[jig.Fixed(base)])
        return jig.validate(s, {}, 2.0).buckling[""]
    euler = np.pi ** 2 * E * w * b ** 3 / 12 / (4 * L ** 2) / 10.0
    assert factor(0.05, 0.02) == pytest.approx(euler, rel=0.05)
    assert factor(0.0, -5.0) > 3 * euler


@needs_mesher
def test_a_part_about_to_slide_is_not_said_to_buckle():
    """Every point slides, but still resists across its slide."""
    assert jig.validate(pushed_cube(299.0), {}, 3.0).buckling[""] > 5


# -- declarations ----------------------------------------------------------------------------------

def test_contacts_are_declared_saved_and_refused():
    s = pushed_cube(10.0)
    back = jig.from_dict(json.loads(json.dumps(s.to_dict())))
    assert back.contacts[0].friction == 0.3 and back.nonlinear and back.content_hash() == s.content_hash()
    assert not jig.Study(s.geometry, PLASTIC, s.domain, [], [], s.objective).nonlinear
    for bad in ({"friction": -0.1}, {"reach": 0.0}, {"stiffness": -1.0}):
        with pytest.raises(jig.ModelError, match=next(iter(bad))):
            floor(**bad)
    with pytest.raises(jig.ModelError, match="preload"):
        jig.Spring(CUBE_TOP, (0, 0, 100.0), preload=(5.0, 0, 0))


@needs_mesher
def test_a_contact_that_nothing_can_reach_is_refused():
    s = pushed_cube(0.0)
    s.contacts = [jig.Contact("far", B((-9, -9, -30), (20, 20, -10)))]
    with pytest.raises(jig.ModelError, match="'far'.*no surface of the part lies within"):
        jig.validate(s, {}, 3.0)


# -- on the voxel grid, with gradients -------------------------------------------------------------

def bolted_arm(mu=0.3, preload=300.0, load=20.0, symmetry=None, voxel=3.0):
    """An arm on a plate that one bolt holds to a wall."""
    t, r = jig.Param("t", 5.3, bounds=(3, 8)), jig.Param("r", 3.1, bounds=(1, 5))
    part = G.union(B((0, 0, 0), (t, 12, 36)), G.Capsule((2, 6, 30), (26, 6, 30), r), blend=2.0)
    seat = jig.Region("seat", B((2.9, 2.9, 14.9), (3.1, 9.1, 18.1)))
    tip = jig.Region("tip", B((23.9, 2.9, 26.9), (24.1, 9.1, 33.1)))
    held = [] if mu else [jig.Fixed(jig.Region("foot", B((-0.1, -1, -1), (0.1, 13, 0.1))), "yz")]
    return jig.Study(part, PLASTIC, jig.Domain((0, 0, 0), (30, 12, 36), voxel, symmetry=symmetry),
                     [jig.Spring(seat, (2e4, 0, 0), preload=(-preload, 0, 0)), *held],
                     [jig.Force(tip, (0, 0, -load))], jig.Minimize(jig.Mass()),
                     contacts=[jig.Contact("wall", B((-20, -20, -20), (0, 40, 60)), friction=mu)],
                     monitor=[jig.ContactForce("wall"), jig.ReactionForce(seat, (1, 0, 0), name="bolt"),
                              jig.Displacement(tip, (0, 0, -1), name="sag"), jig.Compliance(),
                              jig.MaxVonMises(ignore_near_bcs=3)])


AT = {"t": 5.317, "r": 3.137}


@pytest.mark.parametrize("mu, preload, load", [(0.3, 300.0, 20.0), (0.4, 60.0, 8.0), (0.15, 300.0, 30.0)])
def test_shape_gradients_go_through_contact_friction_and_the_tightening(mu, preload, load):
    """Some of the wall lets go and some of it slips; the last case is near
    sliding off."""
    an = bolted_arm(mu, preload, load).analysis("numpy")
    e, h = an.run(AT), 1e-4
    found = an.elastic.touching.paths["shape"][0].found
    assert 0 < (found.gap <= 0).sum() < len(found.gap) and found.slips.any()
    assert e.responses["contact_force[wall]"] == pytest.approx(e.responses["bolt"], rel=1e-6)
    for i, n in enumerate(e.design):
        up, down = (an.run({**AT, n: AT[n] + s * h}, gradients=False).responses for s in (1, -1))
        for k, g in e.gradients.items():
            fd = (up[k] - down[k]) / (2 * h)
            assert g[i] == pytest.approx(fd, rel=2e-3, abs=2e-3 * abs(e.responses[k])), (k, n)


def test_density_gradients_and_a_warm_start_agree():
    an = bolted_arm().analysis("numpy")
    rng = np.random.default_rng(0)
    solid = an.run(AT, gradients=False).fields["rho"]
    rho = 0.8 * solid + 0.15 + 0.05 * rng.random(solid.size)
    e, d, h = an.run_density(rho), rng.standard_normal(solid.size) * (rho < 0.95), 2e-4
    up, down = (an.run_density(rho + s * h * d, gradients=False).responses for s in (1, -1))
    for k, g in e.gradients.items():
        assert g @ d == pytest.approx((up[k] - down[k]) / (2 * h), rel=5e-3, abs=1e-6), k
    fresh = bolted_arm().analysis("numpy").run_density(rho, gradients=False).responses
    again = an.run_density(rho, gradients=False).responses
    assert again == pytest.approx(fresh, rel=1e-6)


def test_the_half_model_is_the_full_one():
    full, half = (bolted_arm(symmetry=s, voxel=2.0).evaluate(AT, backend="numpy") for s in (None, "y"))
    for k in ("contact_force[wall]", "bolt", "sag", "compliance"):
        assert half.responses[k] == pytest.approx(full.responses[k], rel=1e-6)
        np.testing.assert_allclose(half.gradients[k], full.gradients[k], rtol=1e-5)
    one_sided = bolted_arm(symmetry="y")
    one_sided.contacts = [jig.Contact("wall", B((-20, -20, -20), (0, 6, 60)), friction=0.3)]
    with pytest.raises(jig.ModelError, match="mirror-symmetric"):
        one_sided.evaluate(AT, backend="numpy")


@needs_mesher
def test_the_two_models_read_the_same_joint():
    s = bolted_arm(voxel=1.5)
    a, b = s.evaluate(AT, gradients=False, backend="numpy").responses, jig.validate(s, AT, 2.0).responses
    assert a["bolt"] == pytest.approx(b["bolt"], rel=0.01)
    assert a["sag"] == pytest.approx(b["sag"], rel=0.17)          # the grid reads it low, by 4 to 11%


# -- bolts that pull a part on what it touches ---------------------------------------------------------

WALL = jig.Contact("wall", B((-50, -50, -20), (100, 80, 0)), friction=0.2)


def strap(pull, preload=200.0, material=STEEL, **k):
    """A strap 60 mm long on a wall, one bolt at its middle, pulled off at one end."""
    bolt = jig.BoltHole("b", at=(30, 10, 0), axis="-z", depth=10.0, stiffness=2e4, preload=preload, contact=True,
                        fastener=jig.Fastener("M6", washer=True))
    pad = jig.LoadPad("end", at=(60, 10, 5), normal="+x", size=(20, 10), force=pull)
    return jig.Part(jig.Domain((0, 0, 0), (60, 20, 10), 2.5), material, [bolt, pad], jig.Minimize(jig.Mass()),
                    **{"contacts": [WALL], "monitor": [bolt.tension(), jig.ContactForce("wall")], **k}), bolt


@needs_mesher
def test_a_bolt_carries_the_prying_of_a_lever():
    """Pulled at its end, a stiff strap turns about its far edge: past the
    preload, the bolt at the middle carries twice the pull, and the edge
    pushes back with the pull itself."""
    part, bolt = strap((0, 0, 300.0))
    shape = G.Difference(B((0, 0, 0), (60, 20, 10)), bolt.void())
    for r in (jig.validate(part.to_study(shape), {}, 3.0).responses,     # any mesh: the pull is centred
              part.to_study(shape).evaluate({}, gradients=False, backend="numpy").responses):
        assert r["tension[b]"] == pytest.approx(600.0, rel=0.03)
        assert r["contact_force[wall]"] == pytest.approx(r["tension[b]"] - 300.0, rel=1e-3)


def test_each_load_case_has_its_own_preload():
    """A crept bolt beside a new one, as one study."""
    part, bolt = strap({"new": (0, 0, 50.0), "crept": (0, 0, 50.0)}, {"new": 900.0, "crept": 300.0}, PLASTIC)
    part.monitor = [bolt.tension("new"), bolt.tension("crept")]
    shape = G.Difference(B((0, 0, 0), (60, 20, 10)), bolt.void())
    r = part.to_study(shape).evaluate({}, gradients=False, backend="numpy").responses
    assert r["tension[b][new]"] == pytest.approx(900.0, rel=0.03)
    assert r["tension[b][crept]"] == pytest.approx(300.0, rel=0.1)


def test_what_contact_bolts_refuse_and_their_checks():
    _, bolt = strap((0, 0, 10.0))
    plain = jig.BoltHole("c", at=(10, 10, 0), axis="-z", stiffness=2e4, preload=200.0)
    m = jig.materials.PLA_FFF.oriented(raster="x", build="z")
    assert [c.response.label for c in jig.Joint([bolt]).checks(m)] == ["bearing[b]", "bolt_stress[b]"]
    assert len(bolt.supports()) == 1 and bolt.supports()[0].preload == (0.0, 0.0, -200.0)
    with pytest.raises(jig.ModelError, match="only the bolt holds the part"):
        jig.BoltHole("d", at=(0, 0, 0), axis="-z", contact=True)
    with pytest.raises(jig.ModelError, match="clamp"):
        bolt.clamp()
    with pytest.raises(jig.ModelError, match="all of its bolts"):
        jig.Joint([bolt, plain])
    with pytest.raises(jig.ModelError, match="slips"):
        jig.Joint([bolt], slips=True)


def test_stress_responses_leave_out_what_the_bolt_squeezes():
    """The sleeve from the washer to the wall is the bearing check's."""
    part, bolt = strap((0, 0, 10.0), material=PLASTIC)
    disc = part.to_study().analysis("numpy").discretization
    left_out = disc.stress_mask(3.0) == 0
    r = np.hypot(*(disc.centers[:, :2] - (30, 10)).T)
    assert left_out[r < bolt.outer_radius].all() and not left_out[(r > 12) & (disc.centers[:, 0] < 55)].any()


# -- a part that no bolt holds -------------------------------------------------------------------------

def test_a_hook_is_generated_round_the_bar_it_hangs_on():
    """No support at all: a round bar inside the design space holds the part
    by contact, and the material that carries the load grows over it."""
    bar = G.Cylinder((20, 6, 44), 6.0, 40.0, "y")
    pad = jig.LoadPad("load", at=(20, 6, 0), normal="-z", size=(12, 12), force=(0, 0, -100.0))
    over = jig.LoadPad("over", at=(20, 6, 60), normal="+z", size=(8, 12), thickness=4.0)
    part = jig.Part(jig.Domain((0, 0, 0), (40, 12, 60), 2.0, symmetry="y"), PLASTIC, [pad, over],
                    jig.Minimize(jig.Compliance()), constraints=[jig.Volume() <= 9000.0],
                    contacts=[jig.Contact("bar", bar, friction=0.3)], monitor=[jig.ContactForce("bar")],
                    process=jig.Process(min_feature=5.0))
    assert len(part.voids()) == 1
    r = jig.generate(part, maxiter=30, beta_every=5, validate=False, verbose=False)
    x = np.array([[20.0, 6.0, 44.0], [20.0, 6.0, 53.0]])
    inside, above = r.shape.evaluate(x)
    assert inside > 0 > above


@pytest.mark.parametrize("ties", [False, True])
def test_the_condensed_equations_are_the_full_ones(ties):
    """A chain of springs that touches at some of its nodes: ``block`` gives
    the same (P + E)^-1 b as a dense solve, for one right-hand side or many,
    and says so where it cannot."""
    from jig.physics.contact import ContactProblem, Points, Ties
    n, rng = 12, np.random.default_rng(0)
    K = np.kron(np.diag(np.r_[2.0 * np.ones(n - 1), 1.0]) - np.eye(n, k=1) - np.eye(n, k=-1), np.eye(3)) * 50.0
    at = [3, 7, 11]
    pts = Points(sp.csr_matrix((np.ones(3), (range(3), at)), (3, n)), np.ones(3), np.tile([0.0, 0, 1], (3, 1)),
                 np.array([-0.1, 0.1, -0.1]), np.full(3, 200.0), np.full(3, 0.3), np.zeros(3, int),
                 np.zeros(3, int), np.zeros((3, 8)))
    pts.blocks = lambda D: D
    bolt = Ties([(30.0, [(np.array([4]), np.ones(1)), (np.array([25]), -np.ones(1))])], 3 * n) if ties else None

    def factor(k, D):
        P = np.linalg.inv(K + np.diag(k) + pts.stiffness(D).toarray())
        return lambda r: r @ P
    nodes = rng.random((n, 3))
    problem = ContactProblem(factor, lambda u: K @ u, pts, np.zeros(3 * n), nodes, np.zeros(0, int), ties=bolt)
    D = pts.stuck() * np.array([1.0, 0.0, 0.5])[:, None, None] + rng.random((3, 3, 3))     # not symmetric
    E = pts.stiffness(D) + problem.change(problem.springs, np.zeros(3 * n)) - problem.base
    full = K + pts.stiffness(D).toarray() + (bolt.K.toarray() if ties else 0.0)
    b = rng.random((5, 3 * n))
    problem.spent = problem.S.size
    assert problem.condensed()
    assert np.allclose(problem.direct(E, b), np.linalg.solve(full, b.T).T, rtol=1e-9)
    assert np.allclose(problem.direct(E.T.tocsr(), b[0]), np.linalg.solve(full.T, b[0]), rtol=1e-9)
    assert np.allclose(problem.step(E, b[0], np.zeros(3 * n)), np.linalg.solve(full, b[0]), rtol=1e-9)
    e = np.zeros(3 * n)
    e[problem.S[0]] = 1.0                          # E takes out all that P^-1 has there: singular
    gone = sp.csr_matrix(-np.outer(e, e) / problem._P(e)[problem.S[0]])
    assert problem.direct(gone, b[0]) is None


def test_a_bad_start_from_the_last_design_is_given_up_for_a_fresh_one(monkeypatch):
    """A design bolted to an elastic body once failed from the answer of the
    one before, by every method, and was solved at once from the tightened state."""
    from jig.errors import SolverError
    from jig.physics.contact import ContactProblem
    block = B((0, 0, 0), (30, 10, 10))
    top = jig.Region("top", B((-1, -1, 9.9), (31, 11, 11)))
    s = study(block, (0, 0, -2), (30, 10, 10), [jig.Force(top, (20.0, 0, -500.0))], [floor(friction=0.3)])
    an = s.analysis("numpy")
    right = an.run({}, gradients=False).responses["contact_force[floor]"]
    newton, tried = ContactProblem.newton, []

    def astray(self, F, springs, old, u, sure=False):
        tried.append((sure, float(np.abs(u).max())))
        if len(tried) <= 3:
            raise SolverError("astray")
        return newton(self, F, springs, old, u, sure)
    monkeypatch.setattr(ContactProblem, "newton", astray)
    assert an.run({}, gradients=False).responses["contact_force[floor]"] == pytest.approx(right, rel=1e-6)
    assert [t[0] for t in tried] == [False, False, True, True]
