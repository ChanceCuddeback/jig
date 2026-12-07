"""Fasteners and the bolt holes built from them: head types, washers, tools,
the cone a countersink is cut with, and flat mating faces on generated parts."""

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.expr import EvalContext
from jig.topology import density_to_shape

needs_jax = pytest.mark.skipif(not jig.JaxBackend.is_available(), reason="jax not installed")


def inside(shape, pts) -> list[bool]:
    return list(shape.evaluate(np.asarray(pts, float)) <= 0)


# -- Cone -----------------------------------------------------------------------

def test_cone_radius_runs_linearly_from_r1_to_r2():
    c = G.Cone((0, 0, 0), r1=2.0, r2=6.0, height=4.0, axis="z")   # z = -2: r 2; z = +2: r 6
    for z, r in [(-1.9, 2.1), (0.0, 4.0), (1.9, 5.9)]:
        assert inside(c, [[r - 0.05, 0, z], [r + 0.05, 0, z]]) == [True, False]
    assert inside(c, [[0, 0, 2.1], [0, 0, -2.1]]) == [False, False]   # past the caps
    # Off the slanted side (a 45 degree one here), the value is the distance to it.
    assert c.evaluate(np.array([[4.0 + 1.0, 0, 0]]))[0] == pytest.approx(1.0 / np.sqrt(2.0))


def test_cone_on_another_axis_and_reversed():
    c = G.Cone((10, 0, 0), r1=5.0, r2=1.0, height=4.0, axis="x")  # wide end at x = 8
    assert inside(c, [[8.1, 4.5, 0], [11.9, 4.5, 0], [11.9, 0.5, 0]]) == [True, False, True]


@needs_jax
def test_cone_agrees_on_numpy_and_jax():
    from jig.backends.jax_backend import JaxOps
    import jax.numpy as jnp

    c = G.Cone((1, 2, 3), r1=1.5, r2=4.0, height=5.0, axis="y")
    pts = np.random.default_rng(0).uniform(-6, 8, (200, 3))
    a = c.evaluate(pts)
    b = c.sdf(EvalContext({}, ops=JaxOps()), tuple(jnp.asarray(pts[:, i]) for i in range(3)))
    np.testing.assert_allclose(np.asarray(b), a, atol=1e-6)


# -- Fastener -------------------------------------------------------------------

def test_fastener_reads_its_tables():
    shcs = jig.Fastener("M6")
    assert (shcs.clearance, shcs.head_diameter, shcs.bearing_diameter) == (6.6, 10.0, 10.0)
    assert shcs.access_diameter == 12.0           # the head + 2 mm, as before fasteners
    washer = jig.Fastener("M8", washer=True)
    assert washer.bearing_diameter == 16.0 and washer.head_height == pytest.approx(8.0 + 1.6)
    hexhead = jig.Fastener("M8", head="hex")
    assert hexhead.access_diameter == 19.0 + 2.0  # a socket over the head, not the head
    assert jig.Fastener("M8", head="hex", tool_diameter=24).access_diameter == 26.0
    flat = jig.Fastener("M6", head="countersunk")
    assert flat.countersink_depth == pytest.approx((13.44 - 6.6) / 2)


@pytest.mark.parametrize("kw, match", [
    (dict(size="M7"), "unknown bolt size"),
    (dict(size="M7", head="hex", diameter=7.5), "unknown bolt size"),
    (dict(head="torx"), "unknown head"),
    (dict(head="countersunk", washer=True), "no flat washer"),
    (dict(tool_length=-1), "must not be negative"),
])
def test_fastener_refuses_what_it_cannot_size(kw, match):
    with pytest.raises(jig.ModelError, match=match):
        jig.Fastener(**kw)


def test_odd_size_socket_head_from_its_diameter():
    f = jig.Fastener("M7", diameter=7.6)
    assert f.head_diameter == pytest.approx(1.6 * 7.6)


# -- BoltHole -------------------------------------------------------------------
# Every hole here: centre (0, 20, 12) on the wall x = 0, the part at x > 0,
# boss 8 mm deep, so the seat is the plane x = 8.

def hole(**kw):
    return jig.BoltHole("b", at=(0, 20, 12), axis="-x", **{"depth": 8.0, **kw})


def test_size_is_short_for_a_socket_head_fastener():
    a, b = hole(size="M6"), hole(fastener=jig.Fastener("M6"))
    assert a.fastener.to_dict() == b.fastener.to_dict() and a.size == b.size == "M6"
    pts = np.random.default_rng(1).uniform((-2, 5, -3), (40, 35, 27), (500, 3))
    np.testing.assert_array_equal(a.void().evaluate(pts), b.void().evaluate(pts))
    assert hole().size == "M6"                                  # the default
    assert hole(size="M6", diameter=7.0).clearance == 7.0       # diameter still overrides


def test_size_and_fastener_must_agree():
    with pytest.raises(jig.ModelError, match="disagrees"):
        hole(size="M8", fastener=jig.Fastener("M6"))


def test_boss_grows_to_carry_a_washer():
    plain, washed = hole(size="M8", boss=2.0), hole(fastener=jig.Fastener("M8", washer=True), boss=2.0)
    assert plain.outer_radius == pytest.approx(max(4.5 + 2.0, 6.5 + 1.0))
    assert washed.outer_radius == pytest.approx(8.0 + 1.0)      # washer OD 16 + the seat margin
    assert inside(washed.solid(), [[4, 20 + 8.5, 12]]) == [True]


def test_hex_head_clears_a_socket():
    h = hole(fastener=jig.Fastener("M8", head="hex"))
    r = 21.0 / 2
    # Above the seat: clear out to the socket's radius, not just the head's.
    assert inside(h.void(), [[20, 20 + r - 0.2, 12], [20, 20 + r + 0.2, 12]]) == [True, False]


def test_countersink_is_a_90_degree_cone_from_the_seat():
    f = jig.Fastener("M6", head="countersunk")
    h = hole(fastener=f)
    void = h.void()
    # At the seat (x = 8) the cut is the head's diameter; 2 mm toward the
    # mating face, 2 mm narrower all round; below the countersink, the bore.
    r0 = f.head_diameter / 2
    for dx in (0.0, 2.0):
        r = r0 - dx
        assert inside(void, [[8 - dx, 20 + r - 0.1, 12], [8 - dx, 20 + r + 0.1, 12]]) == [True, False]
    assert inside(void, [[2, 20 + 3.4, 12], [2, 20 + 3.2, 12]]) == [False, True]
    # The head is flush, so the access path above the seat is the head's width + 2 mm.
    assert inside(void, [[30, 20 + r0 + 0.9, 12], [30, 20 + r0 + 1.1, 12]]) == [True, False]
    assert h.outer_radius == pytest.approx(r0 + 1.0)            # boss round the cone's rim


@pytest.mark.parametrize("axis, at", [("+x", (40, 20, 12)), ("-z", (10, 20, 0)), ("+y", (10, 40, 12))])
def test_countersink_points_the_same_way_on_every_axis(axis, at):
    """The cone narrows toward the mating face whatever the axis."""
    f = jig.Fastener("M6", head="countersunk")
    h = jig.BoltHole("b", at=at, axis=axis, depth=8.0, fastener=f)
    _, n = jig.interfaces._axis(axis)
    seat = np.asarray(at, float) - 8.0 * n
    side = np.roll(n, 1)                                        # a direction across the axis
    wide = seat + side * (f.head_diameter / 2 - 0.2)
    narrow = seat + n * 3.0 + side * (f.head_diameter / 2 - 0.2)
    assert inside(h.void(), [wide, narrow]) == [True, False]


def test_countersink_needs_a_deep_enough_boss():
    with pytest.raises(jig.ModelError, match="at least 4.42 mm deep"):
        hole(fastener=jig.Fastener("M6", head="countersunk"), depth=4.0)


def test_tool_length_ends_the_access_path():
    f = jig.Fastener("M6", tool_length=20.0)
    void = hole(fastener=f).void()
    # Seat at x = 8, head 6 mm tall, then 20 mm of tool: clear to x = 34.
    assert inside(void, [[33, 20 + 5.5, 12], [35, 20 + 5.5, 12]]) == [True, False]


def test_bolt_hole_round_trips_through_json():
    part = jig.Part(domain=jig.Domain((0, 0, 0), (40, 40, 40), voxel=4.0),
                    material=jig.materials.AL6061_T6,
                    interfaces=[hole(fastener=jig.Fastener("M5", head="hex", washer=True, tool_length=30))],
                    objective=jig.Minimize(jig.Compliance()))
    back = jig.from_dict(part.to_dict())
    assert back.to_dict() == part.to_dict()
    assert back.interfaces[0].fastener.head == "hex"


# -- flat mating faces ------------------------------------------------------------

def test_generated_shape_stays_inside_the_domain():
    """Cut below a level of 0.5, the field's surface runs past the domain's
    walls into the zero padding; the shape must not."""
    part = jig.Part(domain=jig.Domain((0, 0, 0), (20, 10, 10), voxel=2.0),
                    material=jig.materials.AL6061_T6, interfaces=[],
                    objective=jig.Minimize(jig.Compliance()))
    grid = jig.physics.VoxelGrid.covering((0, 0, 0), (20, 10, 10), 2.0)
    full = np.ones(grid.n_elements)
    shape, level = density_to_shape(part, grid, full, full, radius=3.0, level_bounds=(0.3, 0.3))
    assert level == pytest.approx(0.3)
    # Just outside each wall, at mid-face: outside the shape.  Just inside: in it.
    out = [[-0.2, 5, 5], [20.2, 5, 5], [10, -0.2, 5], [10, 10.2, 5], [10, 5, -0.2], [10, 5, 10.2]]
    assert not any(inside(shape, out))
    assert all(inside(shape, [[0.2, 5, 5], [19.8, 5, 5], [10, 5, 0.2], [10, 5, 9.8]]))
