"""The reported peak in elements that hold little material (theory manual §8.7).

An element 5 to 25% full follows nodes that nothing but such slivers hold, and
they move with the noise of the cut.  Read as they are, its strain is up to
20% high wherever a surface lies oblique to the grid: a flat face in uniform
tension shows it as well as a fillet does."""

import dataclasses
from dataclasses import dataclass

import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.physics.fem import VON_MISES

from test_validation import MAT, ORTHO_TW as PRINTED

FULL = 0.25


@dataclass(eq=False)
class Turned(G.Shape):
    """``shape`` turned by ``deg`` about the y axis through ``c``."""

    shape: G.Shape
    deg: float
    c: tuple = (15.0, 0.0, 15.0)

    def sdf(self, ctx, p):
        c, s = np.cos(np.deg2rad(self.deg)), np.sin(np.deg2rad(self.deg))
        x, z = p[0] - self.c[0], p[2] - self.c[2]
        return self.shape.sdf(ctx, [c * x - s * z + self.c[0], p[1], s * x + c * z + self.c[2]])

    def out(self, v):
        """A vector of the shape's own axes in the grid's."""
        c, s = np.cos(np.deg2rad(self.deg)), np.sin(np.deg2rad(self.deg))
        return (c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2])


def tilted_bar(deg, h=1.0, material=MAT, symmetry="y", moment=0.0):
    """A bar 8 mm deep and 6 mm wide, turned about y, pulled with 1200 N along
    itself (25 MPa everywhere) or bent by ``moment``.  The load is on the
    bar's own nodes: on void ones around it, it would bend the bar."""
    turn = lambda s: Turned(s, deg, (25.0, 0.0, 25.0))
    box = lambda x0, x1: turn(G.box_between((x0, -9, 21), (x1, 99, 29)))
    bar, middle = turn(G.box_between((0, 0, 21), (50, 6, 29))), turn(G.box_between((17, -9, 15), (33, 99, 35)))
    end = np.array(turn(bar).out((24.0, 0, 0))) + (25.0, 3.0, 25.0)
    force = turn(bar).out((0.0 if moment else 1200.0, 0, 0))
    return jig.Study(
        bar, material, jig.Domain((-4, 0, 4), (54, 6, 46), h, symmetry=symmetry),
        [jig.Fixed(jig.Region("foot", box(-1, 2)))],
        [jig.RemoteLoad(jig.Region("tip", box(48, 51)), tuple(end), force, (0, moment, 0))],
        jig.Minimize(jig.Mass()),
        monitor=[jig.MaxVonMises(within=middle, name="s"), jig.MaxFailureIndex(within=middle, name="i")])


def fillet(h, deg=0.0, r=4.0):
    """The inner corner of a loaded L, off the grid."""
    turn = (lambda s: Turned(s, deg)) if deg else (lambda s: s)
    o, pad = 0.3, 8.0 if deg else 0.0
    part = turn(G.union(G.box_between((o, 0, o), (o + 6, 10, o + 30)),
                        G.box_between((o, 0, o + 24), (o + 30, 10, o + 30)), blend=r))
    foot = jig.Region("foot", turn(G.box_between((o - 0.2, -1, o - 0.3), (o + 6.2, 11, o + 0.6))))
    tip = jig.Region("tip", turn(G.box_between((o + 29, -1, o + 24.2), (o + 30.5, 11, o + 29.8))))
    zone = turn(G.box_between((o + 3, -1, o + 14), (o + 16, 11, o + 27)))
    force = Turned(part, deg).out((0, 0, -400.0))
    return jig.Study(part, MAT, jig.Domain((-pad, 0, -pad), (31 + pad, 10, 31 + pad), h, symmetry="y"),
                     [jig.Fixed(foot)], [jig.Force(tip, force)], jig.Minimize(jig.Mass()),
                     monitor=[jig.MaxVonMises(within=zone, name="s")])


def peak(study, label="s"):
    return study.evaluate(gradients=False).peaks[label]


# -- accuracy -----------------------------------------------------------------------------

@pytest.mark.parametrize("deg", [17.0, 30.0])
def test_uniform_stress_on_a_tilted_face(deg):
    """25 MPa everywhere.  Before: +22% at 17 degrees and +16% at 30."""
    assert peak(tilted_bar(deg)) == pytest.approx(25.0, rel=0.05)


def test_bending_stress_on_a_tilted_face():
    """The outer nodes of a bent bar need the quadratic part of its motion.
    Before: +17%."""
    assert peak(tilted_bar(30.0, moment=6000.0)) == pytest.approx(6000 * 4 / (6 * 8 ** 3 / 12), rel=0.05)


@pytest.mark.parametrize("h", [1.0, 0.75])
def test_concave_fillet_agrees_with_the_body_fitted_check(h):
    """``jig.validate`` reads 229, 229 and 231 MPa at 2, 1.5 and 1.2 mm.
    Before: 256 and 279 MPa here."""
    assert peak(fillet(h)) == pytest.approx(231.0, rel=0.05)


# -- what the recovery reproduces ------------------------------------------------------------

def slivers(study):
    """(discretization, fill, elements that are read and hold little)."""
    an = study.analysis("numpy")
    an.run(gradients=False)
    d, fill = an.discretization, an.model.vol
    read = d.surface_von_mises(study.geometry, {}, an.states["displacement"][0], fill) > 0
    return an, d, fill, read & (fill < FULL)


def outer(d, fill):
    """Nodes that material touches, but no element at least FULL full."""
    on = lambda e: np.bincount(d.element_nodes[e].ravel(), minlength=d.grid.n_nodes) > 0
    return np.flatnonzero(on(fill >= 0.05) & ~on(fill >= FULL))


@pytest.mark.parametrize("material", [MAT, PRINTED], ids=["isotropic", "Tsai-Wu"])
def test_a_quadratic_motion_is_read_whatever_the_outer_nodes_do(material):
    """Nodes on a quadratic displacement field, the outer ones scrambled: the
    slivers read the stress of that field at their own surface points."""
    study = tilted_bar(30.0, h=1.5, material=material, symmetry=None)
    an, d, fill, poor = slivers(study)
    rng = np.random.default_rng(3)
    lin, quad = rng.normal(0, 1e-3, (3, 3)), rng.normal(0, 1e-5, (3, 3, 3))
    quad = quad + quad.transpose(0, 2, 1)
    x = d.nodes - d.nodes.mean(0)
    u = x @ lin.T + 0.5 * np.einsum("ijk,nj,nk->ni", quad, x, x)
    out = np.setdiff1d(outer(d, fill), d.fixed // 3)          # a support holds its nodes
    assert out.size > 50 and poor.sum() > 50
    u[out] += rng.normal(0, 0.1, (out.size, 3))
    _, counted, idx, _, xi = d._surface_points(study.geometry, {}, fill)[:5]
    at = d.sub_points.copy()
    at[idx] = d.centers[idx // d.xi_sub.shape[0]] + xi * d.grid.h / 2
    grad = lin + np.einsum("ijk,nk->nij", quad, at - d.nodes.mean(0))
    eps = np.stack([grad[:, 0, 0], grad[:, 1, 1], grad[:, 2, 2], grad[:, 1, 2] + grad[:, 2, 1],
                    grad[:, 0, 2] + grad[:, 2, 0], grad[:, 0, 1] + grad[:, 1, 0]], 1)
    for m in (VON_MISES, material.strength_measure()):
        exact = (m.value(eps @ d.D0, floor=0.0) * counted).reshape(len(fill), -1).max(1)
        read = d.surface_stress(study.geometry, {}, u.ravel(), fill, m)
        inside = poor & (fill >= 0.05) & (np.abs(d.centers[:, 0] - 25) < 12)     # off its ends
        np.testing.assert_allclose(read[inside], exact[inside], rtol=1e-6)


def test_well_filled_elements_read_their_own_field():
    study = tilted_bar(30.0, h=1.5)
    an, d, fill, _ = slivers(study)
    u = an.states["displacement"][0].copy()
    before = d.surface_von_mises(study.geometry, {}, u, fill)
    u.reshape(-1, 3)[outer(d, fill)] += 1.0
    after = d.surface_von_mises(study.geometry, {}, u, fill)
    np.testing.assert_array_equal(after[fill >= FULL], before[fill >= FULL])


def test_half_model_reads_what_the_whole_does():
    half, full = tilted_bar(17.0, h=1.5), tilted_bar(17.0, h=1.5, symmetry=None)
    for label in ("s", "i"):
        assert peak(half, label) == pytest.approx(peak(full, label), rel=1e-6)


# -- what must still be read ------------------------------------------------------------------

@pytest.mark.parametrize("z, t", [(1.8, 0.4), (1.9, 0.2)])
def test_a_sheet_thinner_than_an_element_is_read(z, t):
    """No element of it is over 20% full: there is nothing better to read."""
    sheet = G.box_between((0, 0, z), (30, 8, z + t))
    ends = [jig.Region(n, G.box_between((x - 0.1, 0, z - 1), (x + 0.1, 8, z + t + 1))) for n, x in (("l", 0), ("r", 30))]
    study = jig.Study(sheet, MAT, jig.Domain((0, 0, 0), (30, 8, 5), 1.0), [jig.Fixed(ends[0])],
                      [jig.RemoteLoad(ends[1], (30, 4, z + t / 2), (100.0, 0, 0), (0, 0, 0))],
                      jig.Minimize(jig.Mass()), monitor=[jig.MaxVonMises(within=G.box_between((10, -1, 0), (20, 9, 5)), name="s")])
    assert peak(study) == pytest.approx(100.0 / (8 * t), rel=0.08)


def test_a_member_under_two_and_a_half_elements_thick_keeps_its_own_reading():
    """Its elements under one face are cut by the other: there is nothing
    better to read from.  Corrected all the same, a tilted sheet 1.2 to 2
    elements thick read its bending stress up to 21 points lower."""
    turn = lambda s: Turned(s, 7.0, (20.0, 0.0, 20.0))
    for t, corrected in ((1.2, False), (2.0, False), (4.0, True)):
        sheet = turn(G.box_between((0, 0, 20.13 - t / 2), (40, 8, 20.13 + t / 2)))
        study = jig.Study(sheet, MAT, jig.Domain((8, 0, 12), (32, 8, 28), 1.0, cuts=("x lo", "x hi")),
                          [jig.Fixed(jig.Region("wall", G.box_between((7, -1, 0), (8.1, 9, 40))))],
                          [jig.Force(jig.Region("tip", G.Intersection(sheet, G.box_between((31.9, -1, 0), (33, 9, 40)))),
                                     (0, 0, -1.0))], jig.Minimize(jig.Mass()))
        an = study.analysis("numpy")
        an.run(gradients=False)
        els = an.discretization._surface_points(sheet, {}, an.model.vol)[5].els
        assert bool(els.size) == corrected, t


def test_a_thin_rib_is_read_up_to_the_block_it_stands_on():
    """The elements at its root hold little and touch full ones, but the block
    is beside the rib's surface, not under it: its stress is not the rib's."""
    rib = G.union(G.box_between((-1, -1, -1), (10, 9, 9)), G.box_between((5, -1, 4.8), (31, 9, 5.2)))
    tip = jig.Region("tip", G.box_between((29.9, 0, 4), (30.1, 8, 6)))
    root = G.box_between((10, -1, 3.5), (12, 9, 6.5))
    study = jig.Study(rib, MAT, jig.Domain((0, 0, 0), (30, 8, 8), 1.0, cuts=("x lo", "x hi", "y lo", "y hi", "z lo")),
                      [jig.Fixed(jig.Region("wall", G.box_between((-0.1, -1, -1), (0.1, 9, 9))))],
                      [jig.Force(tip, (100.0, 0, 0))], jig.Minimize(jig.Mass()),
                      monitor=[jig.MaxVonMises(within=root, name="s")])
    assert peak(study) > 0.95 * 100.0 / (8 * 0.4)


# -- with the rest of the model ------------------------------------------------------------------

def test_an_inclusion_holds_its_nodes():
    """A node inside an insert is not loose, however little of the part is there."""
    study = tilted_bar(17.0, h=1.5, symmetry=None)
    pin = G.Cylinder((25.0, 3.0, 25.0), 3.0, 20.0, "y")
    study = dataclasses.replace(study, geometry=G.Difference(study.geometry, pin),
                                inclusions=[jig.Inclusion("pin", pin, jig.materials.AL6061_T6)])
    an = study.analysis("numpy")
    an.run(gradients=False)
    d, fill = an.discretization, an.model.vol
    placed = d._surface_points(study.geometry, {}, fill)[5].nodes
    held = d.element_nodes[fill + d.incl_fill_el >= FULL]
    assert placed.size and not np.isin(placed, held).any()
    assert np.isin(outer(d, fill), held).any()               # the part's fill alone would have


def test_load_cases_read_as_they_do_alone():
    study = tilted_bar(17.0, h=1.5)
    pull, push = study.loads[0], tilted_bar(17.0, h=1.5, moment=5000.0).loads[0]
    alone = [dataclasses.replace(study, loads=[ld]).evaluate(gradients=False).fields["von_mises"] for ld in (pull, push)]
    both = dataclasses.replace(study, loads=[dataclasses.replace(ld, case=c) for ld, c in ((pull, "a"), (push, "b"))])
    np.testing.assert_allclose(both.evaluate(gradients=False).fields["von_mises"], np.maximum(*alone), rtol=1e-9)


def test_free_expansion_of_a_tilted_bar_has_no_stress():
    study = tilted_bar(17.0, h=1.5, material=dataclasses.replace(MAT, thermal=jig.Thermal(150.0, 20e-6)), symmetry=None)
    at = lambda p, dofs: jig.Fixed(jig.Region(str(p), G.Sphere(p, 0.8)), dofs)
    everywhere = jig.Region("everywhere", G.Box((0, 0, 0), (999, 999, 999)))
    study = dataclasses.replace(
        study, loads=[], conditions=[jig.FixedTemperature(everywhere, 120.0)], physics=[jig.Elasticity()],
        supports=[at((26.0, 3.0, 25.0), "xyz"), at((29.0, 3.0, 25.0), "yz"), at((26.0, 3.0, 23.5), "y")])
    assert peak(study) < 1e-3 * 70_000 * 20e-6 * 100


def test_the_same_run_reads_the_same_bits():
    study = tilted_bar(17.0, h=1.5)
    a, b = study.evaluate(gradients=False), study.evaluate(gradients=False)
    assert a.peaks == b.peaks
    np.testing.assert_array_equal(a.fields["von_mises"], b.fields["von_mises"])
