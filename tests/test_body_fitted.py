"""The body-fitted check, ``jig.validate``: a study analysed on 10-node
tetrahedra of its own surface (docs/design/body-fitted-check.md).

Exact checks first (a uniform field, equilibrium, reciprocity), then the
closed-form references the voxel model is held to in test_validation.py,
which the tetrahedral model must meet more tightly."""

import dataclasses

import numpy as np
import pytest

import jig
import jig.geometry as G
from test_validation import L, B, D, P, MAT, E, PF, PT, PW, HOLE_D, four_point, plate_with_hole

# A bar along x, off the grid planes.
O, BL, BA = 0.3, 10.0, 4.0
AREA = BA * BA


def cube_surface():
    """A 4 mm cube's closed triangle surface."""
    v = np.array([[x, y, z] for x in (0, 4) for y in (0, 4) for z in (0, 4)], float)
    f = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                  [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]], np.int32)
    return v, f


def test_a_crash_of_ftetwild_is_retried_in_a_new_process(monkeypatch, tmp_path):
    """fTetWild crashes now and then (2 in 130 meshings); it runs in a child
    process, and a crash is retried there.  A Python error is reported,
    not retried."""
    import subprocess
    from jig import tetwild
    real, calls = subprocess.run, []

    def crash_once(*a, **k):
        calls.append(a)
        if len(calls) == 1:
            return subprocess.CompletedProcess(a[0], 0xC0000005, "", "access violation")
        return real(*a, **k)

    monkeypatch.setattr(tetwild.subprocess, "run", crash_once)
    nodes, tets = tetwild.tetrahedralize(*cube_surface(), edge_length_abs=2.0, epsilon=1e-3)
    assert len(calls) == 2 and len(tets) > 0
    np.testing.assert_allclose(nodes.min(0), 0, atol=1e-6)
    np.testing.assert_allclose(nodes.max(0), 4, atol=1e-6)

    monkeypatch.setattr(tetwild.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a[0], 0xC0000005, "", "access violation"))
    with pytest.raises(jig.SolverError, match="crashed 3 times"):
        tetwild.tetrahedralize(*cube_surface(), edge_length_abs=2.0, epsilon=1e-3)

    # The child reports a Python error (here: no input) as exit code 2, which
    # is not retried.  (Bad input, such as faces that are not triangles,
    # crashes fTetWild itself.)
    assert tetwild._main(str(tmp_path)) == tetwild._PYTHON_ERROR
    assert (tmp_path / "error.txt").read_text().startswith("FileNotFoundError")


def face(name, axis, at, pad=0.1):
    lo, hi = [-99.0] * 3, [99.0] * 3
    lo[axis], hi[axis] = at - pad, at + pad
    return jig.Region(name, G.box_between(lo, hi))


def bar(supports, loads, monitor, inclusions=()):
    return jig.Study(
        geometry=G.box_between((O, O, O), (O + BL, O + BA, O + BA)), material=MAT,
        domain=jig.Domain((0, 0, 0), (BL + 1, BA + 1, BA + 1), voxel=0.5),
        supports=supports, loads=loads, objective=jig.Minimize(jig.Mass()),
        monitor=list(monitor), inclusions=list(inclusions))


LEFT, RIGHT = face("left", 0, O), face("right", 0, O + BL)
ROLLERS = [jig.Fixed(face("y0", 1, O), "y"), jig.Fixed(face("z0", 2, O), "z")]


def test_uniform_tension_is_exact():
    """Rollers on three faces and a uniform traction on the fourth: the exact
    solution is a uniform stress, which quadratic tetrahedra with straight
    edges reproduce to round-off.  Its sharp edges and corners are meshed
    exactly (to the 1e-6 mm the nodes are placed to), so extension, stress,
    volume and the reaction all come out exact to 1e-5."""
    F = 800.0
    study = bar([jig.Fixed(LEFT, "x")] + ROLLERS, [jig.Force(RIGHT, (F, 0, 0))],
                [jig.Displacement(RIGHT, (1, 0, 0), name="stretch"), jig.MaxVonMises(name="stress"),
                 jig.Volume(), jig.ReactionForce(LEFT, (1, 0, 0), name="reaction")])
    v = jig.validate(study, size=1.0)
    assert v.responses["stretch"] == pytest.approx(F * BL / (E * AREA), rel=1e-5)
    assert v.responses["stress"] == pytest.approx(F / AREA, rel=1e-5)
    assert v.unaveraged["stress"] == pytest.approx(F / AREA, rel=1e-5)
    assert v.responses["volume"] == pytest.approx(BL * AREA, rel=1e-5)
    assert v.responses["mass"] == pytest.approx(BL * AREA * MAT.density * 1e-9, rel=1e-5)
    assert v.mesh_info["surface_error_max"] < 1e-5
    # The same sign as the voxel model's: what the part pushes on its support.
    voxel = study.evaluate(gradients=False).responses["reaction"]
    assert v.responses["reaction"] == pytest.approx(voxel, rel=1e-6)


def test_supports_that_leave_the_part_free_are_refused():
    """As on the voxel model: named, before any solve, not as a solver error."""
    study = bar([jig.Fixed(LEFT, "x")], [jig.Force(RIGHT, (800.0, 0, 0))], [jig.Volume()])
    with pytest.raises(jig.ModelError, match="free to slide along y"):
        jig.validate(study, size=2.0)


def test_a_loose_piece_is_held_and_reported():
    """A piece that touches no support (an island a generated shape can
    leave) is held still so the model is not singular: it keeps its volume,
    the bar's answer is unchanged, and it is reported.  If it carries a load,
    the study is refused."""
    F = 800.0
    cube = G.box_between((O + 3, O + BA + 1.5, O + 1), (O + 5, O + BA + 3.5, O + 3))  # off the rollers
    study = dataclasses.replace(
        bar([jig.Fixed(LEFT, "x")] + ROLLERS, [jig.Force(RIGHT, (F, 0, 0))],
            [jig.Displacement(RIGHT, (1, 0, 0), name="stretch"), jig.Volume()]),
        domain=jig.Domain((0, 0, 0), (BL + 1, 2 * BA + 1, BA + 1), voxel=0.5))
    study = dataclasses.replace(study, geometry=G.union(study.geometry, cube))
    v = jig.validate(study, size=1.0)
    assert v.mesh_info["loose_pieces"] == 1
    assert v.mesh_info["loose_volume"] == pytest.approx(8.0, rel=1e-5)
    assert v.responses["volume"] == pytest.approx(BL * AREA + 8.0, rel=1e-5)
    assert v.responses["stretch"] == pytest.approx(F * BL / (E * AREA), rel=1e-5)
    on_cube = jig.Region("cube", G.box_between((O + 2.9, O + BA + 1.4, -1), (O + 5.1, O + BA + 3.6, 9)))
    loaded = dataclasses.replace(study, loads=[*study.loads, jig.Force(on_cube, (0, 0, -10))])
    with pytest.raises(jig.ModelError, match="touches no support"):
        jig.validate(loaded, size=1.0)


def test_remote_load_is_carried_exactly():
    """The reactions balance a remote force and moment to round-off, and the
    work of a remote force is the force times the displacement of its point
    (the RBE3 reciprocity the voxel model also has)."""
    point, force, moment = (O + BL + 15, 1.0, 3.0), (0.0, 30.0, -100.0), (50.0, 0.0, 20.0)
    reactions = [jig.ReactionForce(LEFT, d, name=f"F{a}") for a, d in zip("xyz", np.eye(3))] + \
                [jig.ReactionMoment(LEFT, d, about=(0, 0, 0), name=f"M{a}") for a, d in zip("xyz", np.eye(3))]
    study = bar([jig.Fixed(LEFT)], [jig.RemoteLoad(RIGHT, point, force, moment)], reactions)
    r = jig.validate(study, size=1.0).responses
    total_moment = np.cross(point, force) + moment
    assert [r[f"F{a}"] for a in "xyz"] == pytest.approx(force, abs=1e-8 * 100)
    assert [r[f"M{a}"] for a in "xyz"] == pytest.approx(total_moment, abs=1e-8 * 2000)

    f = np.array(force)
    study = bar([jig.Fixed(LEFT)], [jig.RemoteLoad(RIGHT, point, tuple(f))],
                [jig.Compliance(), jig.Displacement(RIGHT, tuple(f), point=point, name="at_point")])
    r = jig.validate(study, size=1.0).responses
    assert r["compliance"] == pytest.approx(np.linalg.norm(f) * r["at_point"], rel=1e-10)


def test_springs_carry_the_load_they_are_stretched_by():
    """A bar on a spring support: the end moves by F / k plus the bar's own
    stretch, and the springs' reaction is the load."""
    F, k = 500.0, 2.0e4
    study = bar([jig.Spring(LEFT, (k, 0, 0))] + ROLLERS, [jig.Force(RIGHT, (F, 0, 0))],
                [jig.Displacement(RIGHT, (1, 0, 0), name="end"),
                 jig.ReactionForce(LEFT, (1, 0, 0), name="spring")])
    r = jig.validate(study, size=1.0).responses
    assert r["end"] == pytest.approx(F / k + F * BL / (E * AREA), rel=0.01)
    assert r["spring"] == pytest.approx(F, rel=1e-8)


def test_an_inclusion_is_stiff_and_not_part_of_the_part():
    """A stiff slab across the bar's middle: the elements conform to its
    faces (to fTetWild's envelope, size / 8), so the bar stretches as two
    materials in series, within 0.5% (measured +0.14%), and the slab's
    volume is not the part's.  With nu = 0: otherwise the slab holds the
    bar's lateral contraction near its faces and the 3D bar is a few
    percent stiffer than the 1D formula.  (Before the elements conformed,
    taking the slab's material by centroid read 4.2% stiff.)"""
    F, x0, x1 = 800.0, O + 4.0, O + 6.0
    plastic = jig.Material("nu = 0", E=E, nu=0.0, density=MAT.density, yield_strength=200.0)
    steel = jig.Material("steel", E=7 * E, nu=0.0, density=7800.0, yield_strength=500.0)
    slab = jig.Inclusion("slab", G.box_between((x0, O, O), (x1, O + BA, O + BA)), steel)
    study = bar([jig.Fixed(LEFT, "x")] + ROLLERS, [jig.Force(RIGHT, (F, 0, 0))],
                [jig.Displacement(RIGHT, (1, 0, 0), name="stretch"), jig.Volume()], [slab])
    study = dataclasses.replace(study, material=plastic)
    r = jig.validate(study, size=1.0).responses
    s = x1 - x0
    assert r["stretch"] == pytest.approx(F / AREA * ((BL - s) / E + s / (7 * E)), rel=5e-3)
    assert r["volume"] == pytest.approx((BL - s) * AREA, rel=5e-3)


def test_four_point_bending_meets_beam_theory():
    """The voxel model's beam (test_validation.py, held to 5% there), five
    2 mm tetrahedra through the depth: deflection within 0.5% (measured
    -0.03% and -0.12%), the averaged surface stress within 0.5% (+0.06%,
    +0.01%), the mass exact.  Line supports and loads inside the part,
    which no mesh node lies on, take the nearest nodes and the nodes within
    half an element.  (Before the boundary nodes were snapped to the beam's
    edges, the bevelled edges read the stress +1.7% at 2 mm and +4.0% at
    1 mm.)

    fTetWild's mesh differs from run to run (with one thread too), so the
    supports must not depend on where its nodes fall.  The voxel model holds
    x on a 0.2 mm strip along the neutral axis at one end; on a tetrahedral
    mesh no node need lie on it, and the nearest ones either clamp the end
    (two nodes at different heights: -1.7% in 2 of 30 runs) or leave the beam
    free to turn about z (one node: 1 in 30).  Here a soft spring along x
    holds the midspan section instead, which by symmetry neither moves in x
    nor turns: it carries about 0.2 N and stops both motions on any mesh.
    (Held rigidly there, the nodes it catches 0.2 mm off the plane raised
    the stress +2.4 to +6.4%.)  Over 30 meshes: deflection -0.03 to -0.13%,
    stress -0.04 to +0.12%."""
    for offset in (0.0, 0.45):
        study, sigma, w = four_point(1.25, offset)
        midspan = jig.Region("midspan", G.box_between((L / 2 - 0.1, -1, -1), (L / 2 + 0.1, 99, 99)))
        study = dataclasses.replace(
            study, supports=[s for s in study.supports if s.region.name != "axis"]
            + [jig.Spring(midspan, (1000.0, 0, 0))])
        v = jig.validate(study, size=2.0)
        assert v.responses["mid_deflection"] == pytest.approx(w, rel=0.005)
        assert v.responses["zone_stress"] == pytest.approx(sigma, rel=0.005)
        assert v.responses["mass"] == pytest.approx(L * B * D * MAT.density * 1e-9, rel=1e-5)


def test_plate_with_hole_with_a_symmetry_plane():
    """symmetry='y' describes the whole plate; the check meshes all of it and
    holds only the rigid modes the plane removed, which then carry no load
    (0.012 N of the 1000 N).  The averaged peak at the hole is within 5% of
    Heywood's Kt (-2.4% at 2 mm, about four elements round a quarter of the
    hole)."""
    study, ref = plate_with_hole(1.25)
    v = jig.validate(study, size=2.0)
    assert v.responses["stress"] == pytest.approx(ref, rel=0.05)
    assert v.mesh_info["symmetry_reaction"] < 1e-3 * PF


def test_a_region_that_misses_the_part_is_refused():
    study = bar([jig.Fixed(LEFT, "x")] + ROLLERS,
                [jig.Force(jig.Region("far", G.Sphere((50, 50, 50), 1.0)), (1, 0, 0))],
                [jig.Volume()])
    with pytest.raises(jig.ModelError, match="far"):
        jig.validate(study, size=1.0)
