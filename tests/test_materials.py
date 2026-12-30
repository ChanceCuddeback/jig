"""Material models: the isotropic and orthotropic elasticity and failure index.

The constitutive checks are exact (a uniform stress state is reproduced to
round-off by trilinear hexahedra), so they pin down every constant's place
in D and H, in every orientation, independently of the code's own
compliance matrix.  Accuracy in bending is in ``test_validation.py``."""

import dataclasses
import itertools

import numpy as np
import pytest

import jig
from jig.physics.fem import VON_MISES_FORM, LinearElastic, VoxelGrid

from bracket import build_study  # noqa: E402


# A made-up orthotropic material with every constant distinct, so a
# constant in the wrong slot cannot go unnoticed.
ORTHO = jig.OrthotropicMaterial(
    "test orthotropic", E=(4000.0, 2500.0, 1500.0), nu=(0.35, 0.30, 0.40),
    G=(1200.0, 250.0, 600.0), density=1250.0,
    strength=(40.0, 25.0, 15.0), shear_strength=(20.0, 10.0, 12.0))
# The same with different compressive strengths (Tsai-Wu): stronger in
# compression along axes 1 and 3, weaker along axis 2.
ORTHO_TW = dataclasses.replace(ORTHO, compressive_strength=(60.0, 20.0, 45.0))

AXIS = {"x": 0, "y": 1, "z": 2}
SHEAR = {frozenset("yz"): 3, frozenset("xz"): 4, frozenset("xy"): 5}   # Voigt index


def _uniform_stress_strain(material, sigma):
    """Strain (6,) of a 2x2x2-element cube under the uniform stress ``sigma``
    (grid axes), from a real FE solve: the consistent load of a uniform
    stress field, statically determinate supports, strain read back from
    the displacements of every element."""
    grid = VoxelGrid.covering((0, 0, 0), (2, 2, 2), 1.0)
    E0, D_hat = material.elasticity()
    fem = LinearElastic(grid, E0, D_hat, penal=1.0)
    F = np.zeros(fem.ndof)
    np.add.at(F, fem.edof, np.broadcast_to(fem.B0.T @ sigma * grid.h ** 3, fem.edof.shape))
    nodes = grid.node_coords()
    node = lambda p: int(np.flatnonzero(np.all(np.isclose(nodes, p), axis=1))[0])
    a, b, c = node((0, 0, 0)), node((2, 0, 0)), node((0, 2, 0))
    fem.set_bcs([3 * a, 3 * a + 1, 3 * a + 2, 3 * b + 1, 3 * b + 2, 3 * c + 2], F)
    u = fem.solve(np.ones(grid.n_elements))
    eps = u[fem.edof] @ fem.B0.T                                   # (Ne, 6)
    np.testing.assert_allclose(eps, np.broadcast_to(eps[0], eps.shape), atol=1e-12)
    return eps[0]


ORIENTATIONS = ["xyz", "zxy", "yzx", "xzy", "zyx", "yxz"]


@pytest.mark.parametrize("axes", ORIENTATIONS)
def test_orthotropic_elasticity_matches_engineering_constants(axes):
    """Uniaxial stress along material axis i: strain sigma/E_i along it and
    -nu_ij sigma/E_i along j.  Shear in plane ij: gamma = tau/G_ij."""
    mat = dataclasses.replace(ORTHO, axes=axes)
    E, (n12, n13, n23), (G12, G13, G23) = mat.E, mat.nu, mat.G
    nu = {(0, 1): n12, (0, 2): n13, (1, 2): n23}
    G = {(0, 1): G12, (0, 2): G13, (1, 2): G23}
    for i in range(3):
        sigma = np.zeros(6)
        sigma[AXIS[axes[i]]] = 10.0
        eps = _uniform_stress_strain(mat, sigma)
        for j in range(3):
            if j == i:
                want = 10.0 / E[i]
            else:   # nu_ji / E_j = nu_ij / E_i, so either constant gives it
                want = -(nu[(i, j)] / E[i] if i < j else nu[(j, i)] / E[j]) * 10.0
            assert eps[AXIS[axes[j]]] == pytest.approx(want, rel=1e-9), (i, j)
        assert np.allclose(eps[3:], 0.0, atol=1e-12)
    for i, j in itertools.combinations(range(3), 2):
        sigma = np.zeros(6)
        sigma[SHEAR[frozenset(axes[i] + axes[j])]] = 4.0
        eps = _uniform_stress_strain(mat, sigma)
        k = SHEAR[frozenset(axes[i] + axes[j])]
        assert eps[k] == pytest.approx(4.0 / G[(i, j)], rel=1e-9)
        assert np.allclose(np.delete(eps, k), 0.0, atol=1e-12)


def test_isotropic_constants_give_the_isotropic_material():
    E, nu, Y = 3000.0, 0.3, 50.0
    iso = jig.Material("iso", E=E, nu=nu, density=1000.0, yield_strength=Y)
    ortho = jig.OrthotropicMaterial("iso", E=(E,) * 3, nu=(nu,) * 3, G=(E / (2 * (1 + nu)),) * 3,
                                    density=1000.0, strength=(Y,) * 3,
                                    shear_strength=(Y / np.sqrt(3),) * 3, axes="zxy")
    (Ea, Da), (Eb, Db) = iso.elasticity(), ortho.elasticity()
    np.testing.assert_allclose(Ea * Da, Eb * Db, rtol=1e-12, atol=1e-9)
    a, b = ortho.strength_measure(), iso.strength_measure()
    assert a.m is None and b.m is None
    np.testing.assert_allclose(a.M, b.M, rtol=1e-12)
    np.testing.assert_allclose(b.M, VON_MISES_FORM / Y ** 2)


def _index(material, s):
    return float(material.strength_measure().value(np.asarray(s, float)))


@pytest.mark.parametrize("material", [ORTHO, ORTHO_TW], ids=["symmetric", "tsai-wu"])
@pytest.mark.parametrize("axes", ORIENTATIONS)
def test_failure_index_reads_each_strength(axes, material):
    """sigma / X_k in tension, |sigma| / Xc_k in compression, tau / X_kl in
    shear, in every orientation (theory manual (8.1b))."""
    mat = dataclasses.replace(material, axes=axes)
    Xc = mat.compressive_strength or mat.strength
    for i in range(3):
        for sign, X in ((1, mat.strength[i]), (-1, Xc[i])):
            s = np.zeros(6)
            s[AXIS[axes[i]]] = sign * 7.0
            assert _index(mat, s) == pytest.approx(7.0 / X, rel=1e-12), (i, sign)
    for (i, j), S in zip([(0, 1), (0, 2), (1, 2)], mat.shear_strength):
        for sign in (1, -1):
            s = np.zeros(6)
            s[SHEAR[frozenset(axes[i] + axes[j])]] = sign * 3.0
            assert _index(mat, s) == pytest.approx(3.0 / S, rel=1e-12)
    M = mat.strength_measure().M
    assert np.linalg.eigvalsh(M).min() > -1e-15 * np.abs(M).max()


def test_tsai_wu_index_is_the_inverse_strength_ratio():
    """For any stress state the index is the factor that brings it to the
    Tsai-Wu surface w.s + s^T Y s = 1, so it scales with the load."""
    measure = ORTHO_TW.oriented("y", "x").strength_measure()
    rng = np.random.default_rng(5)
    for s in rng.normal(0.0, 20.0, (50, 6)):
        k = measure.value(s)
        on = s / k
        assert measure.m @ on + on @ measure.M @ on == pytest.approx(1.0, rel=1e-12)
        assert measure.value(2.5 * s) == pytest.approx(2.5 * k, rel=1e-12)
        assert k > 0


def test_tsai_wu_gradient_matches_finite_differences():
    measure = ORTHO_TW.oriented("z", "y").strength_measure()
    s = np.random.default_rng(6).normal(0.0, 20.0, (8, 6))
    g = measure.gradient(s)
    for a in range(6):
        e = np.zeros(6)
        e[a] = 1e-5
        fd = (measure.value(s + e) - measure.value(s - e)) / 2e-5
        np.testing.assert_allclose(g[:, a], fd, rtol=1e-7, atol=1e-12)


def test_equal_compressive_strengths_are_the_symmetric_index():
    explicit = dataclasses.replace(ORTHO, compressive_strength=ORTHO.strength).strength_measure()
    implicit = ORTHO.strength_measure()
    assert explicit.m is None
    np.testing.assert_array_equal(explicit.M, implicit.M)


@pytest.mark.parametrize("material", [ORTHO, ORTHO_TW], ids=["symmetric", "tsai-wu"])
def test_transversely_isotropic_index_is_invariant_in_the_layer_plane(material):
    """X1 = X2, Xc1 = Xc2 and X12 = sqrt(X1 Xc1) / sqrt(3): the index does
    not depend on how a stress state is turned about the build axis."""
    Xc = None if material.compressive_strength is None else (60.0, 60.0, 45.0)
    q = 40.0 if Xc is None else np.sqrt(40.0 * 60.0)
    mat = dataclasses.replace(material, strength=(40.0, 40.0, 15.0), compressive_strength=Xc,
                              shear_strength=(q / np.sqrt(3), 10.0, 10.0))
    s = np.array([30.0, -10.0, 5.0, 3.0, 4.0, 7.0])
    T = np.array([[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]])
    for th in (0.3, 1.1, 2.5):
        c, n = np.cos(th), np.sin(th)
        R = np.array([[c, -n, 0], [n, c, 0], [0, 0, 1]])
        Tr = R @ T @ R.T
        sr = np.array([Tr[0, 0], Tr[1, 1], Tr[2, 2], Tr[1, 2], Tr[0, 2], Tr[0, 1]])
        assert _index(mat, sr) == pytest.approx(_index(mat, s), rel=1e-12)


def test_oriented_names_the_raster_and_build_axes():
    assert ORTHO.oriented("x", "z").axes == "xyz"
    assert ORTHO.oriented("y", "x").axes == "yzx"
    assert ORTHO.oriented("z", "y").axes == "zxy"
    assert ORTHO.oriented(raster="y", build="z").axes == "yxz"
    with pytest.raises(ValueError, match="two different axes"):
        ORTHO.oriented("z", "z")


def test_invalid_orthotropic_constants_are_refused():
    with pytest.raises(ValueError, match="permutation"):
        dataclasses.replace(ORTHO, axes="xxz")
    with pytest.raises(ValueError, match="positive"):
        dataclasses.replace(ORTHO, G=(1200.0, 0.0, 600.0))
    with pytest.raises(ValueError, match="not positive definite"):
        dataclasses.replace(ORTHO, nu=(0.35, 1.8, 0.40))     # nu13**2 > E1/E3
    with pytest.raises(ValueError, match="three values"):
        dataclasses.replace(ORTHO, E=(4000.0, 2500.0))
    with pytest.raises(ValueError, match="give their magnitude"):
        dataclasses.replace(ORTHO, compressive_strength=(-60.0, 50.0, 45.0))
    with pytest.raises(ValueError, match="three values"):
        dataclasses.replace(ORTHO, compressive_strength=(60.0, 50.0))


@pytest.mark.parametrize("card, flat, upright", [
    ("PLA_FFF", 52.5, 33.1), ("NYLON_FFF", 63.1, 23.0), ("NYLON_FFF_WET", 34.3, 13.7)])
def test_print_cards_fail_at_their_data_sheets_strengths(card, flat, upright):
    """Pulled along the layers and across them, with the build along x."""
    m = getattr(jig.materials, card).oriented(raster="y", build="x")
    for axis, X in ((0, upright), (1, flat), (2, flat)):
        assert _index(m, X * np.eye(6)[axis]) == pytest.approx(1.0)


def test_pla_card_is_a_stable_material_and_says_it_is_provisional():
    pla = jig.materials.PLA_FFF_UNIDIRECTIONAL
    assert "PROVISIONAL" in pla.name
    E0, D_hat = pla.elasticity()
    assert np.linalg.eigvalsh(E0 * D_hat).min() > 0
    printed = pla.oriented(raster="x", build="z")
    assert _index(printed, [pla.strength[0], 0, 0, 0, 0, 0]) == pytest.approx(1.0)  # rasters
    assert _index(printed, [0, 0, pla.strength[2], 0, 0, 0]) == pytest.approx(1.0)  # layers


@pytest.mark.parametrize("material", [ORTHO, ORTHO_TW], ids=["symmetric", "tsai-wu"])
def test_orthotropic_material_round_trips_through_json(material):
    study = dataclasses.replace(build_study(voxel=8.0), material=material.oriented("z", "x"))
    clone = jig.from_dict(study.to_dict())
    assert isinstance(clone.material, jig.OrthotropicMaterial)
    assert clone.material.E == material.E and clone.material.axes == "zyx"
    assert clone.material.compressive_strength == material.compressive_strength
    assert clone.content_hash() == study.content_hash()


def test_a_study_saved_before_compressive_strengths_still_loads():
    """compressive_strength is optional, so older JSON keeps its meaning."""
    d = dataclasses.replace(build_study(voxel=8.0), material=ORTHO).to_dict()
    del d["material"]["compressive_strength"]
    assert jig.from_dict(d).material.compressive_strength is None


# -- through the analysis ------------------------------------------------------------

def _printed_bracket(voxel=8.0, material=ORTHO):
    """The bracket example as an orthotropic print, with both stress measures."""
    study = build_study(voxel=voxel)
    return dataclasses.replace(study, material=material.oriented("x", "z"), monitor=[
        jig.MaxFailureIndex(ignore_near_bcs=10 / 3), jig.MaxVonMises(name="vm_all")])


BOTH = pytest.mark.parametrize("material", [ORTHO, ORTHO_TW], ids=["symmetric", "tsai-wu"])


def test_failure_index_of_an_isotropic_material_is_von_mises_over_yield():
    study = build_study(voxel=8.0)
    study = dataclasses.replace(study, monitor=[jig.MaxFailureIndex(ignore_near_bcs=10 / 3)])
    an = study.analysis()
    rho = np.random.default_rng(1).uniform(0.1, 1.0, an.discretization.grid.n_elements)
    y = study.material.yield_strength
    for ev in (an.run(), an.run_density(rho)):
        assert ev.responses["max_failure_index"] == pytest.approx(ev.responses["max_von_mises"] / y,
                                                                  rel=1e-12)
        assert ev.peaks["max_failure_index"] == pytest.approx(ev.peaks["max_von_mises"] / y,
                                                              rel=1e-12)
        np.testing.assert_allclose(ev.fields["failure_index"], ev.fields["von_mises"] / y, rtol=1e-12)
        g = ev.gradients["max_von_mises"] / y
        np.testing.assert_allclose(ev.gradients["max_failure_index"], g, rtol=1e-10,
                                   atol=1e-12 * np.abs(g).max())


@BOTH
def test_shape_gradients_of_the_failure_index_match_finite_differences(material):
    """At a generic design (see test_study for why not a round one)."""
    study = _printed_bracket(material=material)
    an = study.analysis()
    vals = {p.name: p.value + 0.0137 * (p.bounds[1] - p.bounds[0]) for p in study.design_params()}
    ev = an.run(vals)
    for i, p in enumerate(study.design_params()):
        # 1e-4 of the range is too coarse for strut_arm_reach here: the
        # difference converges to the gradient, 0.5% off at 1e-4, 5e-5 at 1e-5.
        h = 1e-5 * (p.bounds[1] - p.bounds[0])
        vp, vm = dict(ev.values), dict(ev.values)
        vp[p.name] += h
        vm[p.name] -= h
        rp, rm = an.run(vp, False).responses, an.run(vm, False).responses
        for lab in ("max_failure_index", "tip_deflection"):
            fd = (rp[lab] - rm[lab]) / (2 * h)
            g = ev.gradients[lab][i]
            assert g == pytest.approx(fd, rel=2e-3, abs=1e-9 * abs(ev.responses[lab])), (lab, p.name)


@BOTH
def test_orthotropic_half_model_matches_the_full_model(material):
    """Axes along the grid keep the material mirror-symmetric about y, so a
    symmetry="y" half-model stays exact for every orientation; the Tsai-Wu
    linear term acts on normal stress only, which a mirror leaves alone.  (A
    voxel that divides the half-width, so both models have the same grid.)"""
    study = _printed_bracket(voxel=10.0)
    for axes in ("yzx", "zxy"):
        half = dataclasses.replace(study, material=dataclasses.replace(material, axes=axes))
        full = dataclasses.replace(half, domain=dataclasses.replace(study.domain, symmetry=None))
        a, b = half.evaluate(gradients=False), full.evaluate(gradients=False)
        for k in ("mass", "tip_deflection"):
            assert a.responses[k] == pytest.approx(b.responses[k], rel=1e-6), (axes, k)
        for k in ("max_failure_index", "vm_all"):   # the aggregate counts samples; the peak not
            assert a.peaks[k] == pytest.approx(b.peaks[k], rel=1e-6), (axes, k)


def test_a_part_makes_all_its_checks_at_once():
    """Print direction, preload and buckling limit, each refused by ``Part``."""
    pla = jig.materials.PLA_FFF.oriented(raster="y", build="x")
    bolt = jig.BoltHole("b", at=(0, 10, 10), axis="-x", size="M6", preload=1000.0)

    def part(material=pla, preload=1000.0, **kw):
        return jig.Part(jig.Domain((0, 0, 0), (20, 20, 20), 2.0), material,
                        [dataclasses.replace(bolt, preload=preload)], jig.Minimize(jig.Mass()), **kw)
    part(process=jig.Process(build="+x"))
    with pytest.raises(jig.ModelError, match="layers across x"):
        part(process=jig.Process(build="+z"))
    with pytest.raises(jig.ModelError, match="crush"):
        part(preload=5000.0)
    with pytest.raises(jig.ModelError, match="min_buckling_factor"):
        part(min_buckling_factor=0.5)
