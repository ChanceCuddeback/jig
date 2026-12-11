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
    1 mm.)"""
    for offset in (0.0, 0.45):
        study, sigma, w = four_point(1.25, offset)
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
