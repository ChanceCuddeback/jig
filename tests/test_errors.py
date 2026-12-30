"""Bad input is refused early, as a jig.ModelError that says what to change."""
import json
from pathlib import Path

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.expr import from_dict
from jig.physics import sparse
from jig.run import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
SOLVERS = ["superlu", pytest.param("pardiso", marks=pytest.mark.skipif(
    not sparse.pardiso_available(), reason="pypardiso / MKL not installed"))]
AL = jig.materials.AL6061_T6


def test_the_exceptions_refine_the_builtins():
    assert issubclass(jig.ModelError, ValueError) and issubclass(jig.ModelError, jig.JigError)
    assert issubclass(jig.SolverError, np.linalg.LinAlgError)


# -- supports that leave the part free to move ------------------------------------

def plate(*supports):
    """A 40 x 10 x 4 mm plate, 100 N down at its right end face."""
    right = jig.Region("right", G.box_between((39.9, 0, 0), (40.1, 10, 4)))
    return jig.Study(geometry=G.box_between((0, 0, 0), (40, 10, 4)), material=AL,
                     domain=jig.Domain((0, 0, 0), (40, 10, 4), voxel=2.0),
                     supports=list(supports), loads=[jig.Force(right, (0, 0, -100))],
                     objective=jig.Minimize(jig.Mass()), monitor=[jig.MaxVonMises(name="stress")])


LEFT = jig.Region("left", G.box_between((-0.1, 0, 0), (0.1, 10, 4)))
CORNER = jig.Region("corner", G.Sphere((0, 0, 0), 1.5))                       # one node
EDGE = jig.Region("edge", G.box_between((-0.1, -0.1, -0.1), (0.1, 10.1, 0.1)))  # a line along y


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("support, free", [
    (jig.Fixed(LEFT, "z"), "slide along x, slide along y, turn about an axis along y and "
                           "turn about an axis along z"),
    (jig.Fixed(LEFT, "xz"), "slide along y,"),
    (jig.Fixed(CORNER, "xyz"), "turn about an axis along x, turn about an axis along y and "
                               "turn about an axis along z"),
    (jig.Fixed(EDGE, "xyz"), "turn about an axis along y,"),
])
def test_supports_that_leave_a_rigid_motion_free_are_refused(monkeypatch, solver, support, free):
    """Before this check SuperLU solved the z-only plate and read 51.4 MPa
    (fully held: 216 MPa); PARDISO failed with a solver error."""
    monkeypatch.setenv("JIG_SPARSE_SOLVER", solver)
    with pytest.raises(jig.ModelError, match=f"free to {free}"):
        plate(support).evaluate()


@pytest.mark.parametrize("solver", SOLVERS)
def test_enough_supports_pass_the_check(monkeypatch, solver):
    monkeypatch.setenv("JIG_SPARSE_SOLVER", solver)
    assert plate(jig.Fixed(LEFT, "xyz")).evaluate().responses["stress"] > 100
    # Held in separate directions at separate places: no rigid motion is left.
    pin = jig.Region("pin", G.Sphere((0, 5, 2), 1.5))
    right = jig.Region("right_z", G.box_between((39.9, 0, 0), (40.1, 10, 0.1)))
    plate(jig.Fixed(LEFT, "xz"), jig.Fixed(pin, "y"), jig.Fixed(right, "z")).evaluate()


# -- declarations -------------------------------------------------------------------

@pytest.mark.parametrize("make, match", [
    (lambda: jig.Material("m", E=-1, nu=0.3, density=2700, yield_strength=100), "must be positive"),
    (lambda: jig.Material("m", E=7e4, nu=0.5, density=2700, yield_strength=100), "Poisson's ratio"),
    (lambda: jig.Material("m", E=7e4, nu=0.3, density=0, yield_strength=100), "must be positive"),
    (lambda: jig.Param("t", 2.0, bounds=(5.0, 1.0)), "lo < hi"),
    (lambda: jig.Param("t", 9.0, bounds=(1.0, 5.0)), "outside its bounds"),
    (lambda: jig.Domain((0, 0, 0), (1, 1, 1), voxel=0), "voxel must be a positive"),
    (lambda: jig.Domain((5, 0, 0), (0, 1, 1), voxel=1), "must be below hi"),
    (lambda: jig.Domain((0, 0), (1, 1), voxel=1), "three coordinates"),
    (lambda: jig.Domain((0, 0, 0), (1, 1, 1), voxel=1, symmetry="q"), "symmetry must be"),
    (lambda: jig.Settings(emin=0), "emin"),
    (lambda: jig.Settings(cells=0), "cells"),
    (lambda: jig.Fixed(LEFT, "q"), "subset of 'xyz'"),
    (lambda: jig.Fixed(LEFT, ""), "subset of 'xyz'"),
])
def test_bad_declarations_are_refused_where_they_are_written(make, match):
    with pytest.raises(jig.ModelError, match=match):
        make()


def test_json_from_elsewhere_names_what_it_cannot_rebuild():
    with pytest.raises(jig.ModelError, match="unknown node type 'Sphera'"):
        from_dict({"type": "Sphera", "center": [0, 0, 0], "radius": 1})
    with pytest.raises(jig.ModelError, match="cannot rebuild a Sphere"):
        from_dict({"type": "Sphere", "center": [0, 0, 0], "radius": 1, "colour": "red"})


def test_driver_options_are_checked_before_the_run():
    from test_generative import small_part
    part = small_part()
    with pytest.raises(jig.ModelError, match="maxiter >= 1"):
        jig.generate(part, maxiter=0, verbose=False, validate=False)
    with pytest.raises(jig.ModelError, match="unknown analysis backend 'nmpy'"):
        jig.generate(part, backend="nmpy", verbose=False, validate=False)
    with pytest.raises(jig.ModelError, match="rounds >= 1"):
        jig.optimize(plate(jig.Fixed(LEFT)), rounds=0, verbose=False)


# -- jig-run --------------------------------------------------------------------------

def test_jig_run_prints_a_model_error_as_one_line(tmp_path, capsys):
    """A model error raised during the run, not only while loading, is one
    line on stderr and exit code 1, without a traceback."""
    code = main([str(EXAMPLES / "bracket_generative" / "bracket_generative.py"), "--voxel", "10",
                 "--maxiter", "1", "--backend", "nmpy", "--out", str(tmp_path)])
    err = capsys.readouterr().err
    assert code == 1
    assert err.strip() == ("jig-run: unknown analysis backend 'nmpy'; "
                           "known: ['jax', 'numpy', 'jax-cg', 'auto']")


# -- shapes that reach past the domain -----------------------------------------------

BAR = G.box_between((0, 0, 0), (40, 8, 8))
POST = G.Capsule(a=(20, 4, 4), b=(20, 4, 8), radius=3.0)      # 3 mm past the bar's top


def bar(shape, voxel=2.0, **domain):
    end = [jig.Region(f"x = {x}", G.box_between((x - 1, -1, -1), (x + 1, 9, 9))) for x in (0, 40)]
    return jig.Study(geometry=shape, material=AL,
                     domain=jig.Domain((0, 0, 0), (40, 8, 8), voxel=voxel, **domain),
                     supports=[jig.Fixed(end[0])], loads=[jig.Force(end[1], (0, 0, -100.0))],
                     objective=jig.Minimize(jig.Mass()), constraints=[jig.MaxVonMises() <= 100.0])


@pytest.mark.parametrize("backend", ["numpy", pytest.param("jax", marks=pytest.mark.skipif(
    not jig.available_backends()["analysis"]["jax"], reason="JAX not installed"))])
def test_a_shape_past_the_domain_is_reported(backend):
    """It is cut at the domain's faces, so the run says where and how far."""
    ev = bar(G.union(BAR, POST)).evaluate(backend=backend, gradients=False)
    assert len(ev.warnings) == 1 and ev.warnings[0] in ev.summary()
    assert "z hi by at least 3 mm (near x, y = 20, 4)" in ev.warnings[0]
    assert not any(f"{face} by" in ev.warnings[0] for face in ("x lo", "x hi", "y lo", "y hi", "z lo"))


def test_a_flush_cropped_or_meant_cut_is_not():
    for shape, domain in ((BAR, {}), (G.Intersection(G.union(BAR, POST, blend=2.0), BAR), {}),
                          (G.union(BAR, POST), {"cuts": "z hi"})):
        study = bar(shape, voxel=3.0, **domain)        # a grid that overshoots the domain
        assert jig.from_dict(json.loads(study.to_json())).domain.cuts == study.domain.cuts
        assert not study.evaluate(gradients=False).warnings
    with pytest.raises(jig.ModelError, match="cuts must be among"):
        jig.Domain((0, 0, 0), (1, 1, 1), 0.5, cuts=("top",))


def test_the_body_fitted_check_reports_it_too():
    v = jig.validate(bar(G.union(BAR, POST)), size=4.0)
    assert "z hi by at least 3 mm" in v.warnings[0] and v.warnings[0] in v.summary()
    assert v.mesh.nodes[:, 2].max() < 8.01                     # and cuts it, as the voxel grid does


# -- input that used to pass and give NaN, or a bare KeyError ----------------------

@pytest.mark.parametrize("make, says", [
    (lambda: jig.Param("p", float("nan")), "finite"),
    (lambda: jig.Param("p", float("inf")), "finite"),
    (lambda: jig.Param("p", 1.0, (0.0, float("inf"))), "finite"),
    (lambda: jig.Displacement(LEFT, (0, 0, 0)), "nonzero 3-vector"),
    (lambda: jig.Displacement(LEFT, (0, 1)), "nonzero 3-vector"),
    (lambda: G.Cylinder((0, 0, 0), 1, 2, "w"), "axis"),
    (lambda: G.Cone((0, 0, 0), 1, 2, 3, "+z"), "axis"),
])
def test_input_that_gave_nan_is_refused(make, says):
    with pytest.raises(jig.ModelError, match=says):
        make()


@pytest.mark.parametrize("backend", ["numpy", pytest.param("jax", marks=pytest.mark.skipif(
    not jig.JaxBackend.is_available(), reason="jax not installed"))])
def test_a_capsule_of_no_length_is_a_sphere(backend):
    """A strut whose ends an optimizer brings together, gradients included."""
    y = jig.Param("y", 5.0, (0.0, 10.0))
    strut = G.Capsule((5, 5, 5), (5, y, 5), 3.0)
    pts = np.random.default_rng(0).uniform(0, 10, (50, 3))
    np.testing.assert_allclose(strut.evaluate(pts), G.Sphere((5, 5, 5), 3.0).evaluate(pts))
    part = jig.Study(geometry=G.Union([strut, G.box_between((0, 0, 0), (10, 10, 3))]), material=AL,
                     domain=jig.Domain((0, 0, 0), (10, 10, 10), voxel=2.5),
                     supports=[jig.Fixed(jig.Region("floor", G.box_between((0, 0, -1), (10, 10, 0.1))))],
                     loads=[jig.Force(jig.Region("top", G.Sphere((5, 5, 7.5), 1.0)), (0, 0, -10.0))],
                     objective=jig.Minimize(jig.Mass()), monitor=[jig.Compliance()])
    ev = part.evaluate(backend=backend)
    assert all(np.isfinite(g).all() for g in ev.gradients.values())
