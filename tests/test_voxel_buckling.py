"""Buckling on the voxel grid (theory manual §11.4) and the pieces a shape
falls into (§12.2)."""

import dataclasses

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.responses import BucklingIndex

B, AL = G.box_between, jig.materials.AL6061_T6


def column(voxel=2.5, symmetry=None, t=10.0, load=1000.0, **kw):
    """100 mm long, 10 wide, ``t`` thick, clamped below, pressed on its top."""
    top, root = jig.Region("top", B((-1, -1, 99.9), (21, 11, 101))), jig.Region("root", B((-1, -1, -1), (21, 11, 0.1)))
    return jig.Study(G.Box((10, 5, 50), (t, 10, 100)), AL, jig.Domain((0, 0, 0), (20, 10, 100), voxel, symmetry=symmetry),
                     [jig.Fixed(root)], [jig.Force(jig.Region("top", B((5, -1, 99.9), (15, 11, 101))), (0, 0, -load))],
                     jig.Minimize(jig.Mass()), **kw)


def euler(t=10.0, load=1000.0):
    return np.pi ** 2 * AL.E * 10 * t ** 3 / 12 / (4 * 100 ** 2) / load


@pytest.mark.parametrize("symmetry, voxel", [(None, 2.5), ("y", 2.5)])
def test_a_clamped_column_is_eulers(symmetry, voxel):
    ev = jig.verify(column(symmetry=symmetry), {}, voxel, buckling=True)
    assert ev.buckling[""] == pytest.approx(euler(), rel=0.05)
    assert "buckling_index" not in ev.responses


def test_a_half_model_sees_the_part_leave_its_plane():
    """Thin across the plane, it buckles that way first: no symmetric mode."""
    s = dataclasses.replace(column(), geometry=G.Box((10, 5, 50), (10, 5, 100)), loads=[
        jig.Force(jig.Region("top", B((5, 2.4, 99.9), (15, 7.6, 101))), (0, 0, -1000.0))])
    whole, half = (jig.verify(dataclasses.replace(s, domain=dataclasses.replace(s.domain, symmetry=a)), {}, 1.25,
                              buckling=True).buckling[""] for a in (None, "y"))
    assert half == pytest.approx(whole, rel=1e-3) and whole == pytest.approx(
        np.pi ** 2 * AL.E * 10 * 5 ** 3 / 12 / (4 * 100 ** 2) / 1000, rel=0.08)


def test_a_part_in_tension_does_not_buckle():
    assert jig.verify(column(load=-1000.0), {}, 2.5, buckling=True).buckling == {"": np.inf}


@pytest.mark.parametrize("symmetry", [None, "y"])
def test_its_gradient_matches_finite_differences(symmetry):
    t = jig.Param("t", 8.3, bounds=(6, 14))
    an = column(symmetry=symmetry, t=t, monitor=[BucklingIndex()]).analysis("numpy")
    d = an.run({"t": 8.3}).gradients["buckling_index"][0]
    a, b = (an.run({"t": 8.3 + e}, gradients=False).responses["buckling_index"] for e in (1e-3, -1e-3))
    assert d == pytest.approx((a - b) / 2e-3, rel=1e-3) and d < 0


def in_pieces(gap, symmetry=None):
    """Two blocks on their own supports, ``gap`` mm apart, the right one loaded."""
    shape = G.Union([B((0, 0, 0), (20, 10, 10)), B((20 + gap, 0, 0), (40, 10, 10))])
    held = [jig.Fixed(jig.Region(n, B(a, b))) for n, a, b in (
        ("left", (-1, -1, -1), (0.1, 11, 11)), ("right", (39.9, -1, -1), (41, 11, 11)))]
    return jig.Study(shape, AL, jig.Domain((0, 0, 0), (40, 10, 10), 2.5, symmetry=symmetry), held,
                     [jig.Force(jig.Region("top", B((30, -1, 9.9), (36, 11, 11))), (0, 0, -10.0))], jig.Minimize(jig.Mass()))


@pytest.mark.parametrize("gap, held", [(0.0, 1), (1.7, 2), (5.0, 2)])
def test_a_gap_thinner_than_an_element_still_parts_it(gap, held):
    p = jig.verify(in_pieces(gap), {}, 2.5).discretization.pieces()
    assert (p.held, p.lost) == (held, 0)
    assert not p.loose


def test_a_piece_that_nothing_holds_is_loose_and_drops_its_load():
    s = in_pieces(1.7)
    s = dataclasses.replace(s, supports=s.supports[:1])
    p = jig.verify(s, {}, 2.5).discretization.pieces()
    assert p.held == 1 and p.lost > 0 and len(p.loose) == 1


def test_a_piece_off_the_symmetry_plane_is_there_twice():
    shape = G.Union([B((0, 0, 0), (40, 20, 2.5)), B((0, 15, 5), (40, 20, 10))])
    s = jig.Study(shape, AL, jig.Domain((0, 0, 0), (40, 20, 10), 2.5, symmetry="y"),
                  [jig.Fixed(jig.Region("wall", B((-1, -1, -1), (0.1, 21, 11))))],
                  [jig.Force(jig.Region("tip", B((39.9, -1, -1), (41, 21, 3))), (0, 0, -1.0))], jig.Minimize(jig.Mass()))
    s = dataclasses.replace(s, geometry=G.Union([B((0, 0, 0), (40, 20, 2.5)), B((0, 0, 5), (40, 5, 10)),
                                                 B((0, 15, 5), (40, 20, 10))]))
    assert jig.verify(s, {}, 2.5).discretization.pieces().held == 3


def test_a_part_whose_boss_nothing_reaches_is_not_feasible():
    """The report names the interfaces (the boss touches the pad), and the voxel check alone finds it."""
    from test_generative import small_part
    part = small_part()
    part.interfaces.append(jig.BoltHole("spare", at=(40, 5, 5), axis="+x", size="M3", boss=1.0, depth=3.0,
                                        head_access=False))
    from jig.topology import judge_check
    shape = G.Union([*part.solids(), B((0, 0, 0), (30, 10, 10))])
    ev = jig.verify(part.to_study(shape), {}, 1.25, buckling=True)
    row = judge_check([], ev, 0.02, None, 1.0, part.interfaces)
    assert row["pieces"] == 2 and set(row["apart"]) == {"tip", "spare"} and not row["feasible"]


def test_the_shape_stage_holds_what_carries_an_interface():
    """Round the interfaces the coefficients may only grow, as the stress
    that would keep them is not read there."""
    from test_generative import small_part
    part = small_part()
    part.objective, part.constraints = jig.Minimize(jig.Mass()), [jig.Compliance() <= 1e6]     # nothing to stop it
    r = jig.generate(part, maxiter=1, verbose=False, validate=False, init=1.0)
    s = jig.refine(r, iters=20, voxel=2.5, min_thickness=0, verbose=False)
    near = np.random.default_rng(0).uniform((0, 0, 0), (40, 10, 10), (4000, 3))
    near = near[np.min([x.evaluate(near) for x in part.solids()], 0) < 1.0]
    lost = (r.shape.evaluate(near) < -0.7) & (s.shape.evaluate(near) > 0.7)
    assert lost.mean() < 0.02 and s.final.responses["mass"] < 0.8 * r.final.responses["mass"]
