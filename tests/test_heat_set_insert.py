"""HeatSetInsert: a brass insert melted into the part, and its screw.

Plate tests: a 20 x 20 x 8 mm plastic plate, an M3 insert 5 mm across and
6 mm long in the centre of its top face, analysed at 0.75 mm.  The insert's
dimensions are generic, not a vendor's."""

import dataclasses
import json

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.topology import DesignMap

PLASTIC = jig.Material("test plastic", E=3_500.0, nu=0.31, density=1_240.0, yield_strength=50.0)
BOTTOM = jig.Region("bottom", G.Box((10, 10, 0), (21, 21, 0.1)))


def insert(**kw):
    args = dict(at=(10, 10, 8), axis="+z", size="M3", diameter=5.0, length=6.0)
    return jig.HeatSetInsert("ins", **{**args, **kw})


def plate_study(ins, loads=(), supports=(), monitor=(), brass=True):
    """The plate with ``ins`` in it and its pilot hole cut (with ``brass``;
    without, a solid plate with no inclusion)."""
    plate = G.box_between((0, 0, 0), (20, 20, 8))
    return jig.Study(
        geometry=G.Difference(plate, ins.void()) if brass else plate, material=PLASTIC,
        domain=jig.Domain((-1, -1, -1), (21, 21, 9), voxel=0.75),
        supports=[*ins.supports(), *supports], loads=[*ins.loads(), *loads],
        objective=jig.Minimize(jig.Compliance()), monitor=list(monitor),
        inclusions=ins.inclusions() if brass else [])


# -- geometry and declarations ----------------------------------------------------

def test_geometry_round_the_insert():
    ins = insert(wall=2.0, extra=1.0, floor=1.0)
    solid, void, (inc,) = ins.solid(), ins.void(), ins.inclusions()
    pts = np.array([[10, 10, 5],          # in the insert
                    [10, 10, 1.5],        # in the pilot hole, past the insert
                    [10 + 3.5, 10, 5],    # in the wall round it
                    [10, 10, 0.5],        # in the floor
                    [10 + 5, 10, 5]])     # outside the boss

    def inside(shape):
        return list(shape.evaluate(pts) <= 0)
    assert inside(inc.shape) == [True, False, False, False, False]
    assert inside(void) == [True, True, False, False, False]
    assert inside(solid) == [True, True, True, True, False]
    assert inc.material is jig.materials.BRASS_C36000
    screw = ins.screw.selector.evaluate(np.array([[10 + 1.4, 10, 5], [10 + 1.6, 10, 5], [10, 10, 1.5]]))
    assert list(screw <= 0) == [True, False, False]     # the thread's radius, along the insert only
    face = ins.face.selector.evaluate(np.array([[10 + 2.4, 10, 8], [10 + 3, 10, 8], [10 + 4.6, 10, 8]]))
    assert list(face <= 0) == [False, True, False]


@pytest.mark.parametrize("kw, match", [
    (dict(diameter=0.0), "from its datasheet"),
    (dict(size="M6"), "does not fit"),
    (dict(size="#4-40"), "metric thread"),
    (dict(wall=-1), "must not be negative"),
    (dict(force=(0, 0, 10)), "only with fixed=False"),
    (dict(preload=200.0), "does nothing"),
])
def test_refuses(kw, match):
    with pytest.raises(jig.ModelError, match=match):
        insert(**kw)


def test_pull_out_needs_a_fixed_insert():
    with pytest.raises(jig.ModelError, match="must be fixed=True"):
        insert(fixed=False).pull_out()


def test_part_carries_the_insert_into_its_study():
    ins = insert(clamp_face=False)
    part = jig.Part(domain=jig.Domain((-1, -1, -1), (21, 21, 9), voxel=1.0), material=PLASTIC,
                    interfaces=[ins, jig.LoadPad("pad", at=(3, 10, 8), normal="+z", size=(4, 4),
                                                 force=(0, 0, -50))],
                    objective=jig.Minimize(jig.Compliance()))
    st = part.to_study()
    assert [i.name for i in st.inclusions] == ["ins"]
    d = st.analysis().discretization
    dm = DesignMap(part, d.grid, d.centers, 2.0)
    in_insert = ins.inclusions()[0].shape.evaluate(d.centers) <= 0
    assert dm.void[in_insert].all()                 # the pilot hole is frozen void
    assert d.incl_fill_el[in_insert].min() > 0.5    # and the brass is there


def test_round_trips_through_json():
    ins = insert(clamp_face=False, preload={"a": 300.0, "b": 100.0})
    back = jig.from_dict(json.loads(ins.to_json()))
    assert back.to_dict() == ins.to_dict()
    assert back.preload == {"a": 300.0, "b": 100.0} and back.material.E == 97_000.0


# -- statics ------------------------------------------------------------------------

def test_screw_and_face_share_a_pull():
    """The plate's bottom is pulled down by 200 N; the screw and the clamped
    face between them hold exactly that.  The screw takes it as pull-out."""
    ins = insert()
    face = jig.ReactionForce(ins.face, (0, 0, -1), name="face")
    st = plate_study(ins, loads=[jig.Force(BOTTOM, (0, 0, -200))], monitor=[ins.pull_out(), face])
    r = st.analysis().run(gradients=False).responses
    assert r["pull_out[ins]"] + r["face"] == pytest.approx(200.0, abs=1e-6)
    assert r["pull_out[ins]"] > 0


def test_preload_pulls_the_insert_out_by_exactly_its_tension():
    """Screw held, face free: the face's push comes back through the brass
    and out at the screw as pull-out, and nothing twists it."""
    ins = insert(clamp_face=False, preload=300.0)
    st = plate_study(ins, monitor=[ins.pull_out(), ins.torque_out()])
    r = st.analysis().run(gradients=False).responses
    assert r["pull_out[ins]"] == pytest.approx(300.0, rel=1e-9)
    assert abs(r["torque_out[ins]"]) < 1e-6


def test_load_role_spreads_force_and_moment_over_the_screw():
    """fixed=False: the screw puts a side load and a twist into the part,
    which the plate's clamped bottom then holds."""
    ins = insert(fixed=False, force=(40.0, 0.0, 0.0), moment=(0.0, 0.0, 500.0))
    (ld,) = ins.loads()
    assert isinstance(ld, jig.RemoteLoad) and ld.point == ins.at
    st = plate_study(ins, supports=[jig.Fixed(BOTTOM)],
                     monitor=[jig.ReactionForce(BOTTOM, (1, 0, 0), name="Fx"),
                              jig.ReactionMoment(BOTTOM, (0, 0, 1), about=ins.at, name="Mz")])
    r = st.analysis().run(gradients=False).responses
    assert r["Fx"] == pytest.approx(40.0, rel=1e-9)
    assert r["Mz"] == pytest.approx(500.0, rel=1e-6)


def test_free_insert_preload_is_a_balanced_pair():
    """fixed=False with preload: both halves are loads, and they cancel."""
    ins = insert(fixed=False, preload=300.0)
    st = plate_study(ins, supports=[jig.Fixed(BOTTOM)],
                     monitor=[jig.ReactionForce(BOTTOM, (0, 0, 1), name="Fz")])
    assert abs(st.analysis().run(gradients=False).responses["Fz"]) < 1e-6


def test_brass_spreads_the_screws_load_into_the_plastic():
    """The same pull on the plate, held by the same screw: with the brass
    the plastic round the screw is stiffer and moves less."""
    def moved(brass):
        ins = insert()
        st = plate_study(ins, loads=[jig.Force(BOTTOM, (0, 0, -200))], brass=brass,
                         monitor=[jig.Displacement(BOTTOM, (0, 0, -1), name="sag")])
        st = dataclasses.replace(st, supports=[jig.Fixed(ins.screw)])     # screw only
        return st.analysis().run(gradients=False).responses["sag"]
    assert moved(True) < moved(False)
