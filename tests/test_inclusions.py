"""Inclusions: bodies of another material in the part (heat-set inserts).

The closed-form reference is a bar in tension with a brass segment in
series, the part holed where the brass is, as an insert sits in its hole.
The part's faces are a voxel or more inside the domain (faces on the
domain's walls lose half their fill ramp)."""

import dataclasses
import json

import numpy as np
import pytest

import jig
from jig import geometry as G

needs_jax = pytest.mark.skipif(not jig.JaxBackend.is_available(), reason="jax not installed")

L, B, F = 60.0, 10.0, 1000.0
AL, BRASS = jig.materials.AL6061_T6, jig.materials.BRASS_C36000
# A stiff plastic with the brass's Poisson's ratio, so a bar of both is in exact uniaxial
# tension, at the stiffness ratio (28) of a brass insert in a print.
PLASTIC = jig.Material("test plastic", E=3_500.0, nu=0.31, density=1_240.0, yield_strength=50.0)
C = B / 2


def bar_stretch(voxel, length, off=0.0, insert=BRASS):
    """Stretch (mm) of a 60 x 10 x 10 mm plastic bar pulled by 1000 N at
    x = 60 and held at x = 0 against x only (two edges against y and z),
    so it is in uniaxial tension, with a brass segment of ``length`` mm
    filling a gap centred at x = 30 + off."""
    seg = G.Box((L / 2 + off, C, C), (length, B, B))

    def region(name, c, s):
        return jig.Region(name, G.Box(c, s))
    tip = region("tip", (L, C, C), (0.1, B, B))
    st = jig.Study(
        geometry=G.Difference(G.Box((L / 2, C, C), (L, B, B)), seg), material=PLASTIC,
        domain=jig.Domain((0, -2, -2), (L, B + 2, B + 2), voxel=voxel),
        supports=[jig.Fixed(region("face", (0, C, C), (0.1, B, B)), "x"),
                  jig.Fixed(region("ey", (0, C, 0), (0.1, B, 0.1)), "z"),
                  jig.Fixed(region("ez", (0, 0, C), (0.1, 0.1, B)), "y")],
        loads=[jig.Force(tip, (F, 0, 0))], objective=jig.Minimize(jig.Compliance()),
        monitor=[jig.Displacement(tip, (1, 0, 0), name="dx")],
        inclusions=[jig.Inclusion("brass", seg, insert)])
    return st.analysis().run(gradients=False).responses["dx"]


@pytest.mark.parametrize("off", [0.0, 0.37], ids=["aligned", "cut"])
def test_series_bar_matches_closed_form(off):
    """Lengthening the brass from 10 to 20 mm changes the stretch by
    F/A * 10 * (1/E_b - 1/E_p); every end effect (clamp, nodal load)
    cancels in the difference.  Within 4% at h = 2 mm (5 voxels across the
    bar) and 0.5% at h = 1 mm.  The error is the one sub-cell layer either
    side of each brass face, where the two stiffnesses add (theory §5.5)."""
    exact = F / (B * B) * 10 * (1 / BRASS.E - 1 / PLASTIC.E)
    for h, tol in ((2.0, 0.04), (1.0, 0.005)):
        change = bar_stretch(h, 20, off) - bar_stretch(h, 10, off)
        assert change == pytest.approx(exact, rel=tol), (h, change / exact - 1)


def test_brass_stiffens_and_an_empty_hole_softens():
    def tip(st):
        return st.analysis().run(gradients=False).responses["tip"]
    plain, brass = tip(insert_beam(hole=False)), tip(insert_beam())
    empty = tip(dataclasses.replace(insert_beam(), inclusions=[]))
    assert brass < plain < empty


def test_inclusion_of_the_parts_own_material_fills_its_hole_exactly():
    """An insert of the part's own material in its hole gives back the
    whole part: the two fills add up to one across the hole's wall, so
    there is no soft layer between them."""
    plain = insert_beam(hole=False).analysis().run(gradients=False).responses
    same = insert_beam(insert=AL).analysis().run(gradients=False).responses
    assert same["tip"] == pytest.approx(plain["tip"], rel=1e-6)          # epsilon * beta
    assert same["compliance"] == pytest.approx(plain["compliance"], rel=1e-6)


# -- gradients and backends ------------------------------------------------------

INSERT = G.Cylinder((8, 5, 5), 2.5, 4.0, "z")      # z 3-7: inside the beam, as an insert is


def insert_beam(symmetry=None, hole=True, insert=BRASS):
    """A 30 mm cantilever, bottom face at z = 2, whose thickness t and width
    w (about y = 5) are parameters, held at the wall x = 0 and loaded at mid
    height near its tip.  An insert of ``insert`` fills a hole in it near
    the wall (or, with ``hole=False``, there is neither)."""
    t = jig.Param("t", 6.0, bounds=(5.5, 9))
    w = jig.Param("w", 9.0, bounds=(7, 10))
    body = G.box_between((0, 5 - w / 2, 2), (30, 5 + w / 2, 2 + t))
    wall = jig.Region("wall", G.Box((0, 5, 5), (0.1, 11, 6)))      # z 2-8
    tip = jig.Region("tip", G.Box((24, 5, 5), (2, 11, 2)))         # z 4-6, in the beam
    return jig.Study(
        geometry=G.Difference(body, INSERT) if hole else body, material=AL,
        domain=jig.Domain((0, 0, 0), (40, 10, 12), voxel=1.0, symmetry=symmetry),
        supports=[jig.Fixed(wall)], loads=[jig.Force(tip, (0, 0, -100))],
        objective=jig.Minimize(jig.Compliance()),
        monitor=[jig.Mass(), jig.Displacement(tip, (0, 0, -1), name="tip"),
                 jig.MaxVonMises(ignore_near_bcs=1.5)],
        inclusions=[jig.Inclusion("insert", INSERT, insert)] if hole else [])


def test_shape_gradients_match_finite_differences():
    st = insert_beam()
    an = st.analysis("numpy")
    x0 = {p.name: p.value + 0.0137 * (p.bounds[1] - p.bounds[0]) for p in st.design_params()}
    ev = an.run(x0)
    for i, p in enumerate(st.design_params()):
        h = 1e-4 * (p.bounds[1] - p.bounds[0])
        rp = an.run({**x0, p.name: x0[p.name] + h}, False).responses
        rm = an.run({**x0, p.name: x0[p.name] - h}, False).responses
        for lab, g in ev.gradients.items():
            fd = (rp[lab] - rm[lab]) / (2 * h)
            assert g[i] == pytest.approx(fd, rel=2e-3, abs=1e-9 * abs(ev.responses[lab])), (lab, p.name)


def test_density_gradients_match_finite_differences():
    st = insert_beam()
    an = st.analysis("numpy")
    d = an.discretization
    rho = np.random.default_rng(7).uniform(0.2, 1.0, d.grid.n_elements)
    ev = an.run_density(rho)
    mixed = np.flatnonzero((d.incl_fill_el > 0.05) & (d.incl_fill_el < 0.95))   # part and brass
    for lab in ("compliance", "mass", "tip", "max_von_mises"):
        g = ev.gradients[lab]
        for e in [*mixed[:2], int(np.argmax(np.abs(g)))]:
            rp, rm = rho.copy(), rho.copy()
            rp[e] += 1e-4       # 1e-6 leaves the solver's round-off at 5e-5 to 3e-4 of the smallest
            rm[e] -= 1e-4
            fd = (an.run_density(rp, False).responses[lab] - an.run_density(rm, False).responses[lab]) / 2e-4
            assert g[e] == pytest.approx(fd, rel=1e-4, abs=1e-6 * np.abs(g).max()), (lab, e)


@needs_jax
def test_jax_matches_numpy_on_both_models():
    st = insert_beam(symmetry="y")
    a, b = st.analysis("numpy"), st.analysis("jax")
    for ea, eb in [(a.run(), b.run()),
                   (a.run_density(np.random.default_rng(8).uniform(0.2, 1, a.discretization.grid.n_elements)),
                    b.run_density(np.random.default_rng(8).uniform(0.2, 1, a.discretization.grid.n_elements)))]:
        for k, v in ea.responses.items():
            assert eb.responses[k] == pytest.approx(v, rel=1e-8), k
            np.testing.assert_allclose(eb.gradients[k], ea.gradients[k], rtol=1e-6,
                                       atol=1e-9 * np.abs(ea.gradients[k]).max())


def test_symmetric_model_matches_the_full_one():
    full = insert_beam().analysis().run(gradients=False).responses
    half = insert_beam("y").analysis().run(gradients=False).responses
    for k in ("compliance", "mass", "tip"):
        assert half[k] == pytest.approx(full[k], rel=1e-6), k


# -- declarations -----------------------------------------------------------------

def test_without_inclusions_nothing_changes():
    st = insert_beam()
    d = dataclasses.replace(st, inclusions=[]).analysis().discretization
    assert d.incl_fill is None and d.incl_fill_el is None


def test_inclusion_outside_the_domain_is_refused():
    st = dataclasses.replace(insert_beam(), inclusions=[
        jig.Inclusion("far", G.Sphere((100, 100, 100), 2.0), BRASS)])
    with pytest.raises(jig.ModelError, match="outside the analysed domain"):
        st.analysis()


def test_duplicate_names_are_refused():
    inc = insert_beam().inclusions[0]
    st = dataclasses.replace(insert_beam(), inclusions=[inc, jig.Inclusion("insert", inc.shape, AL)])
    with pytest.raises(jig.ModelError, match="both named"):
        st.analysis()


def test_study_with_inclusions_round_trips_through_json():
    st = insert_beam()
    back = jig.from_dict(json.loads(st.to_json()))
    assert back.content_hash() == st.content_hash()
    assert back.inclusions[0].material.E == BRASS.E
