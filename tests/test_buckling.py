"""Linear buckling on the body-fitted mesh (physics/buckling.py, theory manual
§11.4): closed forms, dense eigenvalues, CalculiX, and what the verdict does
with the factor."""

import dataclasses

import numpy as np
import pytest

import jig
import jig.geometry as G
from jig import calculix
from jig.physics import buckling
from jig.physics.fem import elasticity_matrix
from jig.physics.tet import (GAUSS_W, TetElastic, TetMesh, at_gauss, boundary_faces, box_tets, face_loads,
                             tet10_from_tet4, thermal_load)
from test_tet import D_ISO, anisotropic_D, bent_mesh

E, NU = 3000.0, 0.35


def end_loaded(size, n, force, D, springs=None):
    """A bar along x, clamped at x = 0, ``force`` spread over its far face:
    ``(model, Gauss stress)``."""
    mesh = tet10_from_tet4(*box_tets((0, 0, 0), size, n))
    X = mesh.nodes
    faces, _ = boundary_faces(mesh)
    tip = faces[(X[faces][:, :, 0] > size[0] - 1e-9).all(1)]
    t = np.asarray(force, float) / (size[1] * size[2])
    F = face_loads(X, tip, lambda x, n: np.broadcast_to(t, x.shape))
    root = np.flatnonzero(X[:, 0] < 1e-9)
    model = TetElastic(mesh, D, (3 * root[:, None] + np.arange(3)).ravel(), springs)
    return model, model.gauss_stress(model.solve(F))


def euler(EI, L, k, GA=np.inf):
    """Euler's load for effective length ``k L``, with Engesser's shear
    correction where the shear stiffness ``GA`` (kappa G A) is given."""
    P = np.pi ** 2 * EI / (k * L) ** 2
    return P / (1 + P / GA)


# -- the matrix -------------------------------------------------------------------

def test_geometric_stiffness_is_the_stress_work_of_the_full_quadratic_strain():
    """v' K_g v = int sigma : (grad v)' (grad v) dV, all nine products of
    displacement gradients: exact for a linear field, zero for a translation."""
    mesh = bent_mesh(n=(3, 2, 2), size=(3.0, 2.0, 2.0), wobble=0.0)
    s = np.array([5.0, -3.0, 2.0, 0.7, -1.1, 0.4])
    S = np.array([[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]])
    A = np.random.default_rng(0).normal(size=(3, 3))
    v = mesh.nodes @ A.T + 1.0
    kg = buckling.geometric_stiffness(mesh, np.broadcast_to(s, (mesh.n_elements, 4, 6)))
    np.testing.assert_allclose(kg, kg.transpose(0, 2, 1), atol=1e-12)
    ve = v[mesh.tets]
    assert np.einsum("eai,eab,ebi->", ve, kg, ve) == pytest.approx(12.0 * np.trace(A @ S @ A.T), rel=1e-12)
    np.testing.assert_allclose(kg.sum(-1), 0.0, atol=1e-11)


@pytest.mark.parametrize("force", [(-1.0, 0, 0), (-0.3, 0.2, -1.0), (20.0, 2.0, 0)])
def test_the_factor_is_the_least_positive_one_of_the_dense_problem(force):
    """Compression, a skew load and tension with a little bending.  The dense
    spectrum has modes of the reversed load too, which are not the answer."""
    from scipy.linalg import eigh
    model, s = end_loaded((40.0, 4.0, 4.0), (8, 1, 1), force, elasticity_matrix(E, NU))
    K, Kg = np.zeros((2, model.ndof, model.ndof))
    kg = buckling.geometric_stiffness(model.mesh, s)
    from jig.physics.tet import element_stiffness
    for e, k in enumerate(element_stiffness(model.mesh, model.D)):
        K[np.ix_(model.edof[e], model.edof[e])] += k
        Kg[np.ix_(model.edof[e], model.edof[e])] += np.kron(kg[e], np.eye(3))
    f = model.free
    mu = eigh(-Kg[np.ix_(f, f)], K[np.ix_(f, f)], eigvals_only=True)
    assert mu[0] < 0 < mu[-1]
    assert buckling.critical_factor(model, s) == pytest.approx(1 / mu[-1], rel=1e-4)


# -- closed forms -------------------------------------------------------------------

def test_a_cantilever_column_buckles_at_eulers_load():
    """A square column, whose two bending modes coincide.  Euler with shear
    -1.4% for L/d = 17 is a 1D model; the clamp's 3D restraint is not in it."""
    size, P = (100.0, 6.0, 6.0), 50.0
    model, s = end_loaded(size, (20, 2, 2), (-P, 0, 0), elasticity_matrix(E, NU))
    ref = euler(E * 6.0 ** 4 / 12, 100.0, 2.0, 5 / 6 * E / (2 * (1 + NU)) * 36.0)
    assert buckling.critical_factor(model, s) * P == pytest.approx(ref, rel=0.015)


@pytest.mark.parametrize("raster, axial", [("x", 9000.0), ("y", 3000.0)])
def test_an_orthotropic_column_buckles_on_its_axial_modulus(raster, axial):
    """Three times as stiff along the rasters: along the column, or across it."""
    mat = jig.OrthotropicMaterial("print", E=(9000.0, 3000.0, 3000.0), nu=(0.3, 0.3, 0.3),
                                  G=(1200.0, 1200.0, 1100.0), density=1240.0, strength=(50.0,) * 3,
                                  shear_strength=(30.0,) * 3).oriented(raster=raster, build="z")
    E0, D_hat = mat.elasticity()
    model, s = end_loaded((120.0, 4.0, 6.0), (24, 2, 2), (-10.0, 0, 0), E0 * D_hat)
    ref = euler(axial * 6.0 * 4.0 ** 3 / 12, 120.0, 2.0, 5 / 6 * 1200.0 * 24.0)
    assert buckling.critical_factor(model, s) * 10.0 == pytest.approx(ref, rel=0.02)


def test_a_deep_cantilever_strip_buckles_sideways():
    """Lateral-torsional buckling under a tip force through the centroid:
    P = 4.013 sqrt(E I_z G J) / L^2 (Timoshenko & Gere), whichever way the
    force points: no compressive member anywhere.  The formula is a long,
    thin strip's: with nu = 0 the factor is +5.2, +3.1 and +2.1% above it at
    L/d = 12, 24 and 48 (3 mm elements), +4.0% on this coarser mesh."""
    L, t, d = 240.0, 1.0, 10.0
    EI, GJ = E * d * t ** 3 / 12, E / 2 * d * t ** 3 / 3 * (1 - 0.63 * t / d)
    ref = 4.013 * np.sqrt(EI * GJ) / L ** 2
    for sign in (-1.0, 1.0):
        model, s = end_loaded((L, t, d), (60, 1, 4), (0, 0, sign), elasticity_matrix(E, 0.0))
        assert buckling.critical_factor(model, s) == pytest.approx(ref, rel=0.045)


def test_a_bar_in_tension_has_no_factor():
    """Also far past the load at which it would buckle if reversed, where the
    reversed modes outweigh everything; and with no stress at all."""
    for P in (1.0, 500.0):
        model, s = end_loaded((100.0, 6.0, 6.0), (20, 2, 2), (P, 0, 0), elasticity_matrix(E, NU))
        assert buckling.critical_factor(model, s) == np.inf
    assert buckling.critical_factor(model, 0 * s) == np.inf


def test_springs_hold_the_part_in_the_eigenproblem_too():
    """A column whose tip leans on a lateral spring, clamped below: the root of
    tan(kL) = kL - (kL)^3 E I / (c L^3)."""
    from scipy.optimize import brentq
    L, c = 100.0, 0.4
    mesh = tet10_from_tet4(*box_tets((0, 0, 0), (L, 4.0, 8.0), (20, 2, 2)))
    tip = np.flatnonzero(mesh.nodes[:, 0] > L - 1e-9)
    springs = np.zeros(3 * mesh.n_nodes)
    springs[3 * tip + 1] = c / tip.size
    model, s = end_loaded((L, 4.0, 8.0), (20, 2, 2), (-1.0, 0, 0), elasticity_matrix(E, NU), springs)
    EI = E * 8.0 * 4.0 ** 3 / 12
    a = brentq(lambda a: np.tan(a) - a + a ** 3 * EI / (c * L ** 3), np.pi / 2 + 1e-6, 4.49)
    assert buckling.critical_factor(model, s) == pytest.approx(EI * a ** 2 / L ** 2, rel=0.02)


# -- against CalculiX *BUCKLE ---------------------------------------------------------

@pytest.mark.parametrize("D", [D_ISO, anisotropic_D()], ids=["isotropic", "anisotropic"])
def test_the_factor_matches_calculix(D, tmp_path):
    """Curved C3D10 elements and a skew load, to the digits it prints.  No
    springs: ``*BUCKLE`` counts a SPRING1 element twice (its factor for k is
    ours for 2 k, which the closed form above does not bear out)."""
    mesh = bent_mesh(n=(12, 2, 2), size=(60.0, 3.0, 4.0), wobble=0.08)
    X = mesh.nodes
    root, tip = np.flatnonzero(X[:, 0] < 1e-9), np.flatnonzero(X[:, 0] > 60 - 1e-9)
    F = np.zeros(3 * mesh.n_nodes)
    F[3 * tip], F[3 * tip + 2] = -100.0 / tip.size, 20.0 / tip.size
    fixed = (3 * root[:, None] + np.arange(3)).ravel()
    model = TetElastic(mesh, D, fixed)
    ours = buckling.critical_factor(model, model.gauss_stress(model.solve(F)))
    theirs = calculix.solve_buckling(X, mesh.tets, D, fixed, F, workdir=tmp_path)
    assert ours == pytest.approx(min(f for f in theirs if f > 0), rel=1e-6)


# -- the check, jig.validate --------------------------------------------------------------

PLA = jig.materials.PLA_FFF
O = 0.3


def column(size=(60.0, 3.0, 6.0), loads=None, symmetry=None, material=PLA, **kw):
    """A column along x, clamped at one end, 10 N along it at the other."""
    lo, hi = np.full(3, O), np.array(size) + O
    end = [jig.Region(name, G.box_between((x - 0.1, -9, -9), (x + 0.1, 99, 99)))
           for name, x in (("base", O), ("top", hi[0]))]
    return jig.Study(
        geometry=G.box_between(tuple(lo), tuple(hi)), material=material,
        domain=jig.Domain((0, 0, 0), tuple(hi + O), voxel=1.0, symmetry=symmetry),
        supports=[jig.Fixed(end[0])], loads=[jig.Force(end[1], f, case) for f, case in
                                             (loads or [((-10.0, 0, 0), "")])],
        objective=jig.Minimize(jig.Mass()), **kw)


def test_a_symmetry_plane_does_not_hold_the_antisymmetric_mode():
    """The column is thin across the plane, so it buckles out of it: a mode a
    half model, or a whole part still pinned to the plane, would miss
    (fixed-free 1, pinned at the free end about 8 times that)."""
    half, whole = (jig.validate(column(symmetry=s), size=2.0).buckling[""] for s in ("y", None))
    EI = PLA.E[0] * 6.0 * 3.0 ** 3 / 12
    assert half == pytest.approx(euler(EI, 60.0, 2.0) / 10.0, rel=0.02)
    assert half == pytest.approx(whole, rel=2e-3)


def test_what_only_the_plane_held_stays_held():
    """Supports that leave the part free across the symmetry plane, which the
    half model held: still solvable, by three pins."""
    from jig.body_fitted import _symmetry_holds
    study = column(symmetry="y")
    X = tet10_from_tet4(*box_tets((O, O, O), (O + 60, O + 3, O + 6), (10, 2, 2)))
    base = np.flatnonzero(X.nodes[:, 0] < O + 1e-6)
    assert _symmetry_holds(study, X, 2.0, (3 * base[:, None] + np.arange(3)).ravel()).size == 0
    xz = (3 * base[:, None] + [0, 2]).ravel()
    pins = _symmetry_holds(study, X, 2.0, xz)
    assert pins.size == 1 and pins[0] % 3 == 1         # y; the face holds the rotations
    assert _symmetry_holds(study, X, 2.0, 3 * base[:1]).size == 3


def test_each_load_case_has_its_factor():
    v = jig.validate(column(loads=[((-10.0, 0, 0), "push"), ((10.0, 0, 0), "pull"),
                                   ((-20.0, 0, 0), "twice")]), size=2.0)
    assert v.buckling["pull"] == np.inf
    assert v.buckling["push"] == pytest.approx(2 * v.buckling["twice"], rel=1e-4)
    text = v.summary()
    assert "buckling_factor[push]" in text and "none below 1000" in text
    assert "[NOT CHECKED] creep, fatigue, vibration" in text
    d = v.to_dict()["buckling"]
    assert d["factors"]["pull"] is None and d["factors"]["push"] == v.buckling["push"] and d["min"] == 1.0


def test_a_heated_bar_between_walls_buckles_on_its_thermal_stress():
    """Clamped at both ends: N = E A alpha dT against 4 pi^2 E I / L^2, so the
    factor, on the temperature rise here, is 4 pi^2 I / (A L^2 alpha dT)."""
    mat = jig.Material("hot", E=E, nu=0.0, density=1240.0, yield_strength=50.0,
                       thermal=jig.Thermal(0.2, 1e-4))
    study = column(size=(60.0, 3.0, 6.0), material=mat, loads=[((0, 0, 0), "")])
    top = study.loads[0].region
    study = dataclasses.replace(
        study, loads=[], supports=[*study.supports, jig.Fixed(top)],
        conditions=[jig.FixedTemperature(r, 30.0) for r in (study.supports[0].region, top)],
        physics=[jig.Elasticity(stress_free_temperature=20.0)])
    v = jig.validate(study, size=2.0)
    P = euler(E * 6.0 * 27.0 / 12, 60.0, 0.5, 5 / 6 * E / 2 * 18.0)
    assert list(v.buckling.values()) == [pytest.approx(P / (E * 18.0 * 1e-4 * 10.0), rel=0.02)]


def test_an_unconverged_solve_is_not_checked(monkeypatch):
    monkeypatch.setattr(buckling, "MAX_STEPS", 2)
    v = jig.validate(column(), size=3.0)
    assert not v.buckling and "did not converge" in v.buckling_unchecked[""]
    assert "[NOT CHECKED] buckling, creep, fatigue, vibration" in v.summary()
    assert not v.buckling_met()
    assert v.to_dict()["buckling"]["not_checked"] == v.buckling_unchecked


# -- the verdict -----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def generated():
    from test_events import stress_part
    return jig.generate(stress_part(), maxiter=3, check_voxel=2.5, check_rounds=0, validate=2.0,
                        verbose=False, backend="numpy")


def judged(res, factors, minimum=1.0, unchecked=None):
    """``res`` with its limits all met and these buckling factors."""
    part = dataclasses.replace(res.part, constraints=[jig.Mass() <= 1e9], min_buckling_factor=minimum)
    v = dataclasses.replace(res.validation, buckling=factors, buckling_unchecked=unchecked or {},
                            min_buckling_factor=minimum,
                            responses=res.validation.responses | {"mass": 0.1})
    return dataclasses.replace(res, part=part, validation=v)


def test_a_part_that_buckles_under_its_load_is_not_feasible(generated):
    from jig.sweep import judge
    assert generated.validation.buckling, "generate's check computes the factor by default"
    assert "buckling" not in generated.to_dict()["not_modelled"]
    for factors, minimum, unchecked, met in (
            ({"": 1.01}, 1.0, None, True), ({"": np.inf}, 1.0, None, True),
            ({"": 0.995}, 1.0, None, False),                     # check_tol does not reach below 1
            ({"": 2.95}, 3.0, None, True), ({"": 2.9}, 3.0, None, False),
            ({"a": 9.0, "b": 0.5}, 1.0, None, False), ({"a": 9.0}, 1.0, {"b": "no"}, False)):
        res = judged(generated, factors, minimum, unchecked)
        assert res.validation_data()["feasible"] is met, factors
        assert judge(res.part, res)["feasible"] is met, factors
        text = res.report()
        assert ("[VIOLATED] buckling_factor" in text) == (not met and not unchecked), text
        assert ("[NOT CHECKED] buckling" in text) == bool(unchecked), text


def test_a_factor_asked_for_and_not_checked_is_not_met(generated):
    """No body-fitted check: buckling stays among what nothing looked at, and
    a design that has to keep a factor is not called feasible."""
    from jig.sweep import judge
    for minimum, met in ((1.0, True), (3.0, False)):
        res = dataclasses.replace(judged(generated, {}, minimum), validation=None, checks=[])
        assert judge(res.part, res)["feasible"] is met
        assert "[NOT CHECKED] buckling, creep, fatigue, vibration" in res.report()
        assert ("buckling_factor >= 3" in res.report()) is not met
        assert res.to_dict()["not_modelled"] == ["buckling", "creep", "fatigue", "vibration"]


def test_optimize_does_not_claim_a_buckling_factor():
    from test_study import build_study
    study = dataclasses.replace(build_study(voxel=8.0), min_buckling_factor=2.0, constraints=[jig.Mass() <= 1e9])
    res = jig.optimize(study, rounds=1, maxiter=1, backend="numpy", verbose=False)
    assert not res.feasible() and "buckling_factor >= 2" in res.report()
    assert dataclasses.replace(res, study=dataclasses.replace(study, min_buckling_factor=1.0)).feasible()


def test_the_least_factor_is_at_least_one_and_survives_json():
    with pytest.raises(jig.ModelError, match="at least 1"):
        column(min_buckling_factor=0.5)
    study = column(min_buckling_factor=3.0)
    assert jig.from_dict(study.to_dict()).min_buckling_factor == 3.0
