"""Analysis accuracy against closed-form solutions, through the public API.

These check what the optimizer constrains and what ``verify`` reports:
deflection and *peak surface* stress of an explicit shape on the voxel grid.
Each case runs with surfaces on grid planes ("aligned") and with surfaces
cutting through voxels ("cut"), which is the usual case for a real part.
The tolerances are the accuracy the README quotes; keep them in step.
"""

import dataclasses

import numpy as np
import pytest

import jig
from jig import geometry as G

E, NU = 70_000.0, 0.3
MAT = jig.materials.Material("test alloy", E=E, nu=NU, density=2700.0, yield_strength=200.0)

# Four-point bending: supports 0 and L, loads at L/3 and 2L/3.  Between the
# loads the moment is constant, M = (P/2)(L/3), so the surface stress there
# is uniform and the peak in that zone has an exact value.
L, B, D, P = 120.0, 10.0, 10.0, 600.0


def four_point(h, offset, material=MAT):
    """(study, stress reference, deflection reference).  ``offset`` shifts
    the beam off the grid planes so that its faces cut through voxels.  The
    beam runs along x and bends in xz, so the references use E_x and G_xz of
    ``material`` in grid axes (any orientation of an orthotropic one)."""
    o = offset
    beam = G.box_between((0, o, o), (L, o + B, o + D))
    dom = jig.Domain((0, 0, 0), (L, B + 2 * o + 1e-6, D + 2 * o + 1e-6), voxel=h)
    inner = lambda x0, x1, z0, z1: G.box_between((x0, o + 0.2, z0), (x1, o + B - 0.2, z1))
    # Line supports and line loads through the depth of the section.
    left = jig.Region("left", inner(-0.1, 0.1, o + 0.2, o + D - 0.2))
    right = jig.Region("right", inner(L - 0.1, L + 0.1, o + 0.2, o + D - 0.2))
    # x is held only on the neutral axis, so the ends are free to rotate.
    axis = jig.Region("axis", G.box_between((-0.1, o + 0.2, o + D / 2 - 0.1), (0.1, o + B - 0.2, o + D / 2 + 0.1)))
    pin = jig.Region("pin", G.Sphere((0.0, o + B / 2, o + D / 2), 0.75 * h))
    loads = [jig.Force(jig.Region(f"load{i}", inner(x - 0.1, x + 0.1, o + 0.2, o + D - 0.2)),
                      (0, 0, -P / 2)) for i, x in enumerate((L / 3, 2 * L / 3))]
    mid = jig.Region("mid", inner(L / 2 - 0.1, L / 2 + 0.1, o + 0.2, o + D - 0.2))
    zone = G.box_between((L / 3 + 1.5 * D, -1, -1), (2 * L / 3 - 1.5 * D, 99, 99))
    study = jig.Study(
        geometry=beam, material=material, domain=dom,
        supports=[jig.Fixed(left, "z"), jig.Fixed(axis, "x"), jig.Fixed(right, "z"), jig.Fixed(pin, "y")],
        loads=loads, objective=jig.Minimize(jig.Mass()),
        monitor=[jig.Displacement(mid, (0, 0, -1), name="mid_deflection"),
                 jig.MaxVonMises(within=zone, name="zone_stress"),
                 jig.MaxFailureIndex(within=zone, name="zone_index")])
    E0, D_hat = material.elasticity()
    compliance = np.linalg.inv(E0 * D_hat)
    Ex, Gxz = 1 / compliance[0, 0], 1 / compliance[4, 4]
    I = B * D ** 3 / 12
    a = L / 3
    sigma = (P / 2) * a * (D / 2) / I
    # Mid-span deflection of four-point bending (bending + shear, k = 5/6).
    w = (P / 2) * a * (3 * L ** 2 - 4 * a ** 2) / (24 * Ex * I) + (P / 2) * a / (5 / 6 * B * D * Gxz)
    return study, sigma, w


def _errors(h, offset):
    study, sigma, w = four_point(h, offset)
    ev = study.evaluate(gradients=False)
    return ev.responses["mid_deflection"] / w - 1, ev.peaks["zone_stress"] / sigma - 1


@pytest.mark.parametrize("offset", [0.0, 0.45], ids=["aligned", "cut"])
def test_four_point_bending_deflection_and_surface_stress(offset):
    """Eight voxels through the depth: within 5% for both."""
    dw, ds = _errors(1.25, offset)
    assert abs(dw) < 0.05, f"deflection off by {dw:+.1%}"
    assert abs(ds) < 0.05, f"surface stress off by {ds:+.1%}"


# An orthotropic material with every constant distinct.  E_x / G_xz is 16
# along the raster and 2.5 across it, so shear is ~10% of the deflection in
# one orientation and ~2% in the other: a modulus in the wrong slot shows.
ORTHO = jig.OrthotropicMaterial(
    "test orthotropic", E=(4000.0, 2500.0, 1500.0), nu=(0.35, 0.30, 0.40),
    G=(1200.0, 250.0, 600.0), density=1250.0,
    strength=(40.0, 25.0, 15.0), shear_strength=(20.0, 10.0, 12.0))


def _uniaxial_index(material, sigma_xx):
    """The failure index of uniaxial stress along grid x."""
    return float(material.strength_measure().value(np.array([sigma_xx, 0, 0, 0, 0, 0.0])))


@pytest.mark.parametrize("raster,build", [("x", "z"), ("y", "x")], ids=["raster-x", "build-x"])
@pytest.mark.parametrize("offset", [0.0, 0.45], ids=["aligned", "cut"])
def test_four_point_bending_of_an_orthotropic_beam(offset, raster, build):
    """Same accuracy as the isotropic beam (5%), for deflection, surface
    stress and the failure index, which in the constant-moment zone is
    sigma_xx / X_x with X_x the strength along the beam."""
    material = ORTHO.oriented(raster, build)
    study, sigma, w = four_point(1.25, offset, material)
    ev = study.evaluate(gradients=False)
    index = _uniaxial_index(material, sigma)
    dw = ev.responses["mid_deflection"] / w - 1
    ds = ev.peaks["zone_stress"] / sigma - 1
    di = ev.peaks["zone_index"] / index - 1
    assert abs(dw) < 0.05, f"deflection off by {dw:+.1%}"
    assert abs(ds) < 0.05, f"surface stress off by {ds:+.1%}"
    assert abs(di) < 0.05, f"failure index off by {di:+.1%}"


# Weaker in tension than in compression along every axis, as printed polymers are.
ORTHO_TW = jig.OrthotropicMaterial(
    "test Tsai-Wu", E=ORTHO.E, nu=ORTHO.nu, G=ORTHO.G, density=ORTHO.density,
    strength=ORTHO.strength, shear_strength=ORTHO.shear_strength,
    compressive_strength=(55.0, 35.0, 30.0))


@pytest.mark.parametrize("raster,build", [("x", "z"), ("y", "x")], ids=["raster-x", "build-x"])
@pytest.mark.parametrize("offset", [0.0, 0.45], ids=["aligned", "cut"])
def test_tsai_wu_reads_tension_and_compression_sides_of_a_beam(offset, raster, build):
    """Between the loads the top fibre is in compression and the bottom in
    tension, both at sigma: the Tsai-Wu index there is sigma / Xc_x on top
    and sigma / Xt_x below, within the same 5%."""
    material = ORTHO_TW.oriented(raster, build)
    study, sigma, _ = four_point(1.25, offset, material)
    mid = offset + D / 2
    half = lambda z0, z1: G.box_between((L / 3 + 1.5 * D, -1, z0), (2 * L / 3 - 1.5 * D, 99, z1))
    study = dataclasses.replace(study, monitor=[
        jig.MaxFailureIndex(within=half(mid, 99), name="top"),
        jig.MaxFailureIndex(within=half(-1, mid), name="bottom")])
    peaks = study.evaluate(gradients=False).peaks
    top, bottom = _uniaxial_index(material, -sigma), _uniaxial_index(material, sigma)
    assert top < bottom   # the reference itself tells the two sides apart
    dt, db = peaks["top"] / top - 1, peaks["bottom"] / bottom - 1
    assert abs(dt) < 0.05, f"compression side off by {dt:+.1%}"
    assert abs(db) < 0.05, f"tension side off by {db:+.1%}"


def test_four_point_bending_converges_on_cut_cells():
    coarse = _errors(2.5, 0.45)
    fine = _errors(1.25, 0.45)
    assert abs(fine[0]) < abs(coarse[0])
    assert abs(coarse[1]) < 0.12 and abs(fine[1]) < 0.05


# Plate with a central hole in tension (symmetric about y).  Heywood:
# Kt (net section) = 2 + (1 - d/W)^3.
PL, PW, PT, HOLE_D, PF = 120.0, 40.0, 2.5, 10.0, 1_000.0


def plate_with_hole(h):
    plate = G.Difference(G.box_between((0, 0, 0), (PL, PW, PT)),
                         G.Cylinder((PL / 2, PW / 2, PT / 2), HOLE_D / 2, 2 * PT, "z"))
    # End faces of the plate only: the grid may overshoot the plate's edge,
    # and a load on void nodes past it would not reach the plate.
    left = jig.Region("left", G.box_between((-0.1, 0, 0), (0.1, PW, PT)))
    right = jig.Region("right", G.box_between((PL - 0.1, 0, 0), (PL + 0.1, PW, PT)))
    corner = jig.Region("corner", G.Sphere((0.0, PW / 2, 0.0), 0.75 * h))
    study = jig.Study(
        geometry=plate, material=MAT,
        domain=jig.Domain((0, 0, 0), (PL, PW, PT), voxel=h, symmetry="y"),
        supports=[jig.Fixed(left, "x"), jig.Fixed(corner, "z")],
        loads=[jig.Force(right, (PF, 0, 0))], objective=jig.Minimize(jig.Mass()),
        monitor=[jig.MaxVonMises(name="stress")])
    kt = 2 + (1 - HOLE_D / PW) ** 3
    return study, kt * PF / ((PW - HOLE_D) * PT)


def test_plate_with_hole_stress_concentration():
    """Peak at the hole edge, four voxels across the hole radius: within 10%."""
    study, ref = plate_with_hole(1.25)
    peak = study.evaluate(gradients=False).peaks["stress"]
    assert abs(peak / ref - 1) < 0.10, f"peak {peak:.1f} vs Heywood {ref:.1f}"


def test_analysed_volume_follows_the_geometry():
    """Mass is not a voxel staircase.  Away from the domain boundary the
    finite-cell fill is exact for flat faces (only the box's edges add a
    little), so the error is small and falls fast with the grid.  A face
    *on* the domain boundary loses the outer half of its fill ramp and reads
    about 1-2% light (README, "Accuracy and limits")."""
    def err(h, offset):
        study, _, _ = four_point(h, offset)
        study.monitor.append(jig.Volume())
        return study.evaluate(gradients=False).responses["volume"] / (L * B * D) - 1
    for offset in (0.45, 1.1):
        coarse, fine = err(2.5, offset), err(1.25, offset)
        assert abs(coarse) < 0.006 and abs(fine) < 0.001
    assert -0.025 < err(2.5, 0.0) < 0


def test_reported_stress_ignores_nodes_held_only_by_void():
    """A node that touches no material is held by the void stiffness alone
    and its displacement is arbitrary.  Scrambling such nodes must not change
    the reported stress (it once did, past the end of a bolt boss)."""
    # Faces just past a node plane: the void-side element holds under 5% fill
    # but has a sample within a sub-cell of the surface, and its far nodes
    # touch nothing else.  Without the anchoring rule, scrambling them moves
    # the reported peak from ~70 MPa to ~7e5 MPa.
    study, _, _ = four_point(2.5, 2.55)
    an = study.analysis()
    an.run(gradients=False)
    d, shape = an.discretization, study.geometry
    u, fill = an.fem.u[0].copy(), an.model.vol
    ref = d.surface_von_mises(shape, {}, u, fill)
    nodes = d.edof[:, ::3] // 3
    touched = np.zeros(d.grid.n_nodes, bool)
    touched[nodes[fill >= 0.05].ravel()] = True
    floppy = np.flatnonzero(~touched)
    assert floppy.size > 0
    rng = np.random.default_rng(0)
    for i in range(3):
        u[3 * floppy + i] = rng.normal(0, 10.0, floppy.size)
    np.testing.assert_array_equal(d.surface_von_mises(shape, {}, u, fill), ref)
