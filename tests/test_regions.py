"""Region selection on the voxel grid: the tolerance rule of theory §3.4.

A region selects the grid nodes with phi_sel <= 1e-6 + 0.01 h.  If none
qualify, the tolerance falls back to the nearest node layer within h / 2.
With symmetry the fallback searches both halves together.

The grids are tiny with h = 1 mm, so every expected node set can be read
off by hand: node id = i + nx (j + ny k), with (i, j, k) the node's integer
position from the grid's origin."""
import numpy as np
import pytest

import jig
from jig import geometry as G
from jig.physics.discretize import Discretization

AL = jig.materials.AL6061_T6


def grid(hi, symmetry=None):
    """The discretization of a box from the origin to ``hi`` with 1 mm
    voxels, held at x = 0 and loaded at the far x face (both whole faces, so
    the model is symmetric about y)."""
    lo = (0.0, 0.0, 0.0)
    left = jig.Region("left", G.box_between((-0.1, -1, -1), (0.1, hi[1] + 1, hi[2] + 1)))
    right = jig.Region("right", G.box_between((hi[0] - 0.1, -1, -1), (hi[0] + 0.1, hi[1] + 1, hi[2] + 1)))
    study = jig.Study(geometry=G.box_between(lo, hi), material=AL,
                      domain=jig.Domain(lo, hi, voxel=1.0, symmetry=symmetry),
                      supports=[jig.Fixed(left, "xyz")], loads=[jig.Force(right, (0, 0, -100))],
                      objective=jig.Minimize(jig.Mass()))
    return Discretization(study)


def ids(disc, xs, ys, zs):
    """Node ids of the grid positions (x, y, z) in mm, sorted."""
    nx, ny, _ = disc.grid.node_shape
    o = disc.grid.origin
    return sorted(int(x - o[0]) + nx * (int(y - o[1]) + ny * int(z - o[2]))
                  for x in xs for y in ys for z in zs)


def slab(x0, x1, y=(-1.0, 3.0)):
    """A region between x0 and x1 that spans the 4 x 2 x 2 grid in z, and in y
    over ``y``."""
    return jig.Region(f"slab {x0}..{x1}", G.box_between((x0, y[0], -1), (x1, y[1], 3)))


YS = ZS = (0, 1, 2)


@pytest.mark.parametrize("x0, x1, layers", [
    (2.009, 3.0, (2, 3)),     # the x = 2 layer is 0.009 mm outside: in the band
    (2.011, 3.0, (3,)),       # 0.011 mm outside: not
    (2.0, 2.991, (2, 3)),     # the x = 3 layer 0.009 mm outside, on the other side
    (2.0, 2.989, (2,)),
])
def test_band_of_one_hundredth_of_a_voxel(x0, x1, layers):
    """§3.4, the band: a node is selected when phi_sel <= 1e-6 + 0.01 h
    (here 0.010001 mm), so a layer 0.009 mm outside the selector is in and
    one 0.011 mm outside is out.  The region holds a layer of its own, so
    the fallback does not apply."""
    disc = grid((4, 2, 2))
    assert disc.region_nodes(slab(x0, x1)).tolist() == ids(disc, layers, YS, ZS)


@pytest.mark.parametrize("x0, x1, layers", [
    (2.3, 2.4, (2,)),         # between layers 2 and 3: layer 2 is nearer (0.3 mm)
    (2.6, 2.7, (3,)),         # layer 3 is nearer
    (2.45, 2.555, (2, 3)),    # 0.45 and 0.445 mm: both within 0.01 h of the nearest
    (4.4, 4.5, (4,)),         # past the end of the grid, 0.4 mm from its last layer
])
def test_empty_region_falls_back_to_the_nearest_layer(x0, x1, layers):
    """§3.4, the fallback: a thin selector that holds no node takes the
    nearest node layer, when it lies within h / 2.  The tolerance becomes
    that distance plus the same 0.01 h band, so two layers within 0.01 h of
    each other are both taken."""
    disc = grid((4, 2, 2))
    assert disc.region_nodes(slab(x0, x1)).tolist() == ids(disc, layers, YS, ZS)


def test_fallback_reaches_no_further_than_half_a_voxel():
    """§3.4, the fallback's limit: a selector 0.6 mm (more than h / 2) past
    the last layer selects nothing, and the model is refused."""
    disc = grid((4, 2, 2))
    with pytest.raises(jig.ModelError, match="selects no grid nodes"):
        disc.region_nodes(slab(4.6, 4.7))


def test_symmetry_band_holds_on_the_analysed_half_and_its_mirror():
    """§3.4 with §3.5: on a half model the band applies to the analysed
    nodes and to their mirror images alike.  The full part spans y = 0..4;
    the analysed half y = 2..4, mirrored about y = 2.  A selector over
    y = 0.991..1.5 is 0.009 mm from the mirrored layer y = 1 (the image of
    the analysed y = 3) and 0.5 mm from the plane: it selects no analysed
    node, and the image of y = 3 only."""
    disc = grid((4, 4, 2), symmetry="y")
    region = slab(2.0, 3.0, y=(0.991, 1.5))
    assert disc.region_nodes(region, allow_mirrored=True).size == 0
    mirrored = np.flatnonzero(disc._select(region, mirrored=True))
    assert mirrored.tolist() == ids(disc, (2, 3), (3,), ZS)


def test_symmetry_fallback_searches_both_halves():
    """§3.4 with §3.5, the fallback with symmetry: it looks for the nearest
    layer over both halves together.  The selector, x = 2.3..2.4 and
    y = 1.0..1.7, holds no node.  The nearest nodes are on the mirrored
    side: the image of (2, 3, z) sits at y = 1, 0.3 mm away.  The nearest
    analysed nodes, (2, 2, z) on the plane, are 0.42 mm away, inside h / 2:
    a search of the analysed half alone would snap the region onto the
    plane.  The joint search takes the mirrored layer only, so the region
    lies wholly on the mirrored side."""
    disc = grid((4, 4, 2), symmetry="y")
    region = slab(2.3, 2.4, y=(1.0, 1.7))
    assert disc.region_nodes(region, allow_mirrored=True).size == 0
    mirrored = np.flatnonzero(disc._select(region, mirrored=True))
    assert mirrored.tolist() == ids(disc, (2,), (3,), ZS)
    with pytest.raises(jig.ModelError, match="mirrored side of the symmetry plane"):
        grid((4, 4, 2), symmetry="y").region_nodes(region)


def test_symmetry_fallback_on_the_analysed_side():
    """§3.4 with §3.5: the same selector mirrored to y = 2.3..3.0 has its
    nearest nodes on the analysed side, the layer y = 3 at 0.3 mm (the
    analysed x = 2 layer, as above).  The analysed nodes (2, 3, z) are
    selected; no mirrored node is within the tolerance."""
    disc = grid((4, 4, 2), symmetry="y")
    region = slab(2.3, 2.4, y=(2.3, 3.0))
    assert disc.region_nodes(region).tolist() == ids(disc, (2,), (3,), ZS)
    assert not disc._select(region, mirrored=True).any()
