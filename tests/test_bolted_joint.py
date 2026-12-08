"""The bolt in a BoltHole: its stiffness, preload, tension and clamp force.

Plate tests: a 12 x 20 x 20 mm aluminium block bolted to a wall at x = 0 by
one M6 socket-head bolt, the boss 8 mm deep, pulled off the wall by a force
on its far face, analysed at 1 mm."""

import json
import math

import numpy as np
import pytest

import jig
from jig import geometry as G

AL = jig.materials.AL6061_T6
FAR = jig.Region("far", G.Difference(G.Box((12, 10, 10), (0.1, 20, 20)),
                                     G.Cylinder((12, 10, 10), 7.0, 1.0, "x")))


def bolt(**kw):
    args = dict(at=(0, 10, 10), axis="-x", size="M6", depth=8.0)
    return jig.BoltHole("b", **{**args, **kw})


def joint(b, pull=0.0):
    """The block on bolt ``b``, pulled off the wall by ``pull`` N."""
    loads = [jig.Force(FAR, (pull, 0, 0))] if pull else []
    monitor = [b.clamp(), *([b.tension()] if b.stiffness else [])]
    return jig.Study(
        geometry=G.Difference(G.box_between((0, 0, 0), (12, 20, 20)), b.void()), material=AL,
        domain=jig.Domain((-1, -1, -1), (13, 21, 21), voxel=1.0),
        supports=b.supports(), loads=loads, objective=jig.Minimize(jig.Compliance()),
        monitor=monitor)


def responses(study):
    return study.analysis().run(gradients=False).responses


# -- the fastener ---------------------------------------------------------------------

def test_fastener_thread_numbers():
    f = jig.Fastener("M6")
    assert f.stress_area == pytest.approx(20.1, abs=0.05)              # ISO 898-1 table
    assert f.proof_load("8.8") == pytest.approx(11_600, rel=0.01)      # ISO 898-1 table
    # VDI 2230 by hand: head 0.4 d and tapped hole 0.33 d at the nominal area,
    # grip and engaged thread 0.5 d at the minor diameter d3 = d - 1.22687 P.
    a_n, a_3 = math.pi / 4 * 36, math.pi / 4 * (6 - 1.22687) ** 2
    k = 210_000 / ((2.4 + 1.98) / a_n + (8 + 3) / a_3)
    assert f.axial_stiffness(8.0) == pytest.approx(k, rel=1e-12)
    assert jig.Fastener("M6", head="hex").axial_stiffness(8.0) < k     # a hex head gives more
    with pytest.raises(jig.ModelError, match="property class"):
        f.proof_load("4.6")


def test_seat_region_is_the_annulus_the_head_bears_on():
    b = bolt()
    sel = b.seat_region.selector.evaluate(np.array([[8, 10, 10 + 2], [8, 10, 10 + 4.5],
                                                    [8, 10, 10 + 5.5], [7, 10, 14]]))
    assert list(sel <= 0) == [False, True, False, False]   # bore 3.3, head 5 (radii)
    assert b.grip == 8.0 and bolt(fastener=jig.Fastener("M6", washer=True)).grip == 9.6


# -- the joint ---------------------------------------------------------------------------

def test_preload_alone_is_carried_by_the_bolt_and_the_face():
    """Tightened and not loaded, the bolt pulls with its preload and the
    face presses with it: the bolt's spring must not take any of it back."""
    k = jig.Fastener("M6").axial_stiffness(8.0)
    r = responses(joint(bolt(stiffness=k, preload=5_000.0)))
    assert r["tension[b]"] == pytest.approx(5_000.0, rel=1e-9)
    assert r["clamp[b]"] == pytest.approx(5_000.0, rel=1e-9)


def test_pull_splits_between_bolt_and_face_as_the_joint_diagram_says():
    """Pulling the block off the wall by F adds Phi F to the bolt's tension
    and takes (1 - Phi) F off the clamp force, 0 < Phi < 1; a stiffer bolt
    takes a larger share.  (Equilibrium: tension - clamp = F.)"""
    k = jig.Fastener("M6").axial_stiffness(8.0)
    phi = []
    for kb in (k, 4 * k):
        r = responses(joint(bolt(stiffness=kb, preload=5_000.0), pull=1_000.0))
        assert r["tension[b]"] - r["clamp[b]"] == pytest.approx(1_000.0, rel=1e-9)
        phi.append((r["tension[b]"] - 5_000.0) / 1_000.0)
    assert 0 < phi[0] < phi[1] < 1


def test_rigid_bolt_hole_is_unchanged():
    """Without stiffness or preload a BoltHole is a clamped face, as before."""
    b = bolt()
    assert [type(s).__name__ for s in b.supports()] == ["Fixed"] and b.loads() == []
    assert responses(joint(b, pull=1_000.0))["clamp[b]"] == pytest.approx(-1_000.0, rel=1e-9)


# -- declarations ----------------------------------------------------------------------

@pytest.mark.parametrize("kw, match", [
    (dict(stiffness=-1.0), "must not be negative"),
    (dict(preload=100.0, fixed=False), "fixed=True"),
    (dict(stiffness=1e5, fastener=jig.Fastener("M6", head="countersunk")), "countersunk"),
])
def test_refuses(kw, match):
    with pytest.raises(jig.ModelError, match=match):
        bolt(**kw)


def test_tension_needs_the_bolts_stiffness():
    with pytest.raises(jig.ModelError, match="stiffness"):
        bolt(preload=100.0).tension()


def test_per_case_preload_and_labels():
    b = bolt(stiffness=1e5, preload={"a": 300.0, "b": 100.0})
    assert b.loads() == []                    # the preload is not a load (see the docstring)
    t, c = b.tension("b"), b.clamp("a")
    assert (t.label, t.offset, c.label, c.offset) == ("tension[b][b]", 100.0, "clamp[b][a]", 300.0)


def test_round_trips_through_json():
    b = bolt(stiffness=2.5e5, preload={"a": 300.0})
    back = jig.from_dict(json.loads(b.to_json()))
    assert back.to_dict() == b.to_dict() and back.stiffness == 2.5e5
