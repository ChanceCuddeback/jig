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

needs_jax = pytest.mark.skipif(not jig.JaxBackend.is_available(), reason="jax not installed")

# A made-up orthotropic material with every constant distinct, so a
# constant in the wrong slot cannot go unnoticed.
ORTHO = jig.OrthotropicMaterial(
    "test orthotropic", E=(4000.0, 2500.0, 1500.0), nu=(0.35, 0.30, 0.40),
    G=(1200.0, 250.0, 600.0), density=1250.0,
    strength=(40.0, 25.0, 15.0), shear_strength=(20.0, 10.0, 12.0))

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
    np.testing.assert_allclose(ortho.strength_form(), iso.strength_form(), rtol=1e-12)
    np.testing.assert_allclose(iso.strength_form(), VON_MISES_FORM / Y ** 2)


@pytest.mark.parametrize("axes", ORIENTATIONS)
def test_failure_index_reads_each_strength(axes):
    mat = dataclasses.replace(ORTHO, axes=axes)
    H = mat.strength_form()
    index = lambda s: np.sqrt(s @ H @ s)
    for i in range(3):
        for sign in (1, -1):
            s = np.zeros(6)
            s[AXIS[axes[i]]] = sign * 7.0
            assert index(s) == pytest.approx(7.0 / mat.strength[i], rel=1e-12)
    for (i, j), S in zip([(0, 1), (0, 2), (1, 2)], mat.shear_strength):
        s = np.zeros(6)
        s[SHEAR[frozenset(axes[i] + axes[j])]] = 3.0
        assert index(s) == pytest.approx(3.0 / S, rel=1e-12)
    assert np.linalg.eigvalsh(H).min() > -1e-15 * np.abs(H).max()


def test_transversely_isotropic_index_is_invariant_in_the_layer_plane():
    """X1 = X2 and X12 = X1 / sqrt(3): the index does not depend on how a
    stress state is turned about the build axis (theory manual §8.1)."""
    mat = dataclasses.replace(ORTHO, strength=(40.0, 40.0, 15.0),
                              shear_strength=(40.0 / np.sqrt(3), 10.0, 10.0))
    H = mat.strength_form()
    s = np.array([30.0, -10.0, 5.0, 3.0, 4.0, 7.0])
    T = np.array([[s[0], s[5], s[4]], [s[5], s[1], s[3]], [s[4], s[3], s[2]]])
    for th in (0.3, 1.1, 2.5):
        c, n = np.cos(th), np.sin(th)
        R = np.array([[c, -n, 0], [n, c, 0], [0, 0, 1]])
        Tr = R @ T @ R.T
        sr = np.array([Tr[0, 0], Tr[1, 1], Tr[2, 2], Tr[1, 2], Tr[0, 2], Tr[0, 1]])
        assert sr @ H @ sr == pytest.approx(s @ H @ s, rel=1e-12)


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


def test_pla_card_is_a_stable_material_and_says_it_is_provisional():
    pla = jig.materials.PLA_FFF_UNIDIRECTIONAL
    assert "PROVISIONAL" in pla.name
    E0, D_hat = pla.elasticity()
    assert np.linalg.eigvalsh(E0 * D_hat).min() > 0
    printed = pla.oriented(raster="x", build="z")
    H = printed.strength_form()
    assert np.sqrt(H[0, 0]) * pla.strength[0] == pytest.approx(1.0)   # along the rasters
    assert np.sqrt(H[2, 2]) * pla.strength[2] == pytest.approx(1.0)   # across the layers


def test_orthotropic_material_round_trips_through_json():
    study = dataclasses.replace(build_study(voxel=8.0), material=ORTHO.oriented("z", "x"))
    clone = jig.from_dict(study.to_dict())
    assert isinstance(clone.material, jig.OrthotropicMaterial)
    assert clone.material.E == ORTHO.E and clone.material.axes == "zyx"
    assert clone.content_hash() == study.content_hash()


# -- through the analysis ------------------------------------------------------------

def _printed_bracket(voxel=8.0):
    """The bracket example as an orthotropic print, with both stress measures."""
    study = build_study(voxel=voxel)
    return dataclasses.replace(study, material=ORTHO.oriented("x", "z"), monitor=[
        jig.MaxFailureIndex(ignore_near_bcs=10 / 3), jig.MaxVonMises(name="vm_all")])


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
        g = ev.gradients["max_von_mises"] / y
        np.testing.assert_allclose(ev.gradients["max_failure_index"], g, rtol=1e-10,
                                   atol=1e-12 * np.abs(g).max())


def test_shape_gradients_of_the_failure_index_match_finite_differences():
    """At a generic design (see test_study for why not a round one)."""
    study = _printed_bracket()
    an = study.analysis()
    vals = {p.name: p.value + 0.0137 * (p.bounds[1] - p.bounds[0]) for p in study.design_params()}
    ev = an.run(vals)
    for i, p in enumerate(study.design_params()):
        h = 1e-4 * (p.bounds[1] - p.bounds[0])
        vp, vm = dict(ev.values), dict(ev.values)
        vp[p.name] += h
        vm[p.name] -= h
        rp, rm = an.run(vp, False).responses, an.run(vm, False).responses
        for lab in ("max_failure_index", "tip_deflection"):
            fd = (rp[lab] - rm[lab]) / (2 * h)
            g = ev.gradients[lab][i]
            assert g == pytest.approx(fd, rel=2e-3, abs=1e-9 * abs(ev.responses[lab])), (lab, p.name)


@needs_jax
def test_jax_matches_numpy_for_an_orthotropic_material():
    study = _printed_bracket()
    a, b = study.evaluate(backend="numpy"), study.evaluate(backend="jax")
    for k, v in a.responses.items():
        assert b.responses[k] == pytest.approx(v, rel=1e-9), k
        np.testing.assert_allclose(b.gradients[k], a.gradients[k], rtol=1e-7,
                                   atol=1e-9 * np.abs(a.gradients[k]).max())
    for k, v in a.peaks.items():
        assert b.peaks[k] == pytest.approx(v, rel=1e-9), k


def test_orthotropic_half_model_matches_the_full_model():
    """Axes along the grid keep the material mirror-symmetric about y, so a
    symmetry="y" half-model stays exact for every orientation.  (A voxel
    that divides the half-width, so both models have the same grid.)"""
    study = _printed_bracket(voxel=10.0)
    for axes in ("yzx", "zxy"):
        half = dataclasses.replace(study, material=dataclasses.replace(ORTHO, axes=axes))
        full = dataclasses.replace(half, domain=dataclasses.replace(study.domain, symmetry=None))
        a, b = half.evaluate(gradients=False), full.evaluate(gradients=False)
        for k in ("mass", "tip_deflection"):
            assert a.responses[k] == pytest.approx(b.responses[k], rel=1e-6), (axes, k)
        for k in ("max_failure_index", "vm_all"):   # the aggregate counts samples; the peak not
            assert a.peaks[k] == pytest.approx(b.peaks[k], rel=1e-6), (axes, k)
