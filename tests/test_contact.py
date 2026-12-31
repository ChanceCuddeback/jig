"""Contact against rigid shapes (theory manual §3.10), on the body-fitted
mesh: lift-off, friction, interference, Hertz, and a tightened bolt, against
closed forms."""

import json

import numpy as np
import pytest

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


CUBE_TOP = jig.Region("top", B((-1, -1, 9.9), (11, 11, 11)))


def pushed_cube(side, down=1000.0, mu=0.3):
    return study(B((0, 0, 0), (10, 10, 10)), (-2, -2, -2), (12, 12, 12), [jig.Force(CUBE_TOP, (side, 0, -down))],
                 [floor(friction=mu)], monitor=[jig.Displacement(CUBE_TOP, (0, 0, -1), name="down")])


@needs_mesher
def test_friction_holds_up_to_mu_n_and_no_further():
    """A cube that nothing but the floor holds."""
    v = jig.validate(pushed_cube(250.0), {}, 3.0)
    assert v.responses["contact_force[floor]"] == pytest.approx(1000.0, rel=1e-6)
    assert v.responses["down"] == pytest.approx(1000.0 * 10 / (E * 100), rel=0.05)
    with pytest.raises(jig.ModelError, match="nothing holds the part"):
        jig.validate(pushed_cube(320.0), {}, 3.0)                    # past 0.3 x 1000 N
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
    assert v.responses["contact_pressure[floor]"] == pytest.approx(2 * per / (np.pi * a), rel=0.08)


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
