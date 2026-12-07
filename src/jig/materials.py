"""Material models (mm-N-MPa unit system; density in kg/m^3).

Every material implements the ``ElasticMaterial`` interface, which is all the
physics reads:

* ``elasticity()``: the reference modulus ``E0`` (MPa) and the unit
  elasticity matrix ``D_hat`` in grid axes, so that ``D = E0 * D_hat``;
* ``strength_measure()``: the failure index, a ``StressMeasure`` that is 1
  when the material reaches its strength (theory manual §8.1);
* ``density``.

Two models are provided: ``Material`` (isotropic) and ``OrthotropicMaterial``
(orthotropic, with its axes along the grid axes; FFF prints).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np

from .errors import ModelError
from .expr import Node
from .physics.fem import VON_MISES_FORM, StressMeasure, elasticity_matrix

AXES = "xyz"


class ElasticMaterial(Node):
    """Interface of a linear-elastic material.  Subclasses are dataclasses
    with at least ``name`` and ``density`` (kg/m^3)."""

    name: str
    density: float

    def elasticity(self) -> tuple[float, np.ndarray]:
        """``(E0, D_hat)``: reference modulus (MPa) and unit elasticity in grid axes."""
        raise NotImplementedError

    def strength_measure(self) -> StressMeasure:
        """The failure index in grid axes: quadratic form ``Y`` (MPa^-2) and,
        for different strengths in tension and compression, linear term
        ``w`` (MPa^-1)."""
        raise NotImplementedError


@dataclass(eq=False)
class Material(ElasticMaterial):
    """Isotropic material.  Its failure index is von Mises stress over
    ``yield_strength``."""

    name: str
    E: float               # Young's modulus, MPa
    nu: float              # Poisson's ratio
    density: float         # kg/m^3
    yield_strength: float  # MPa

    def __post_init__(self):
        if min(self.E, self.density, self.yield_strength) <= 0:
            raise ModelError(f"{self.name}: E, density and yield_strength must be positive "
                             f"(got E={self.E}, density={self.density}, "
                             f"yield_strength={self.yield_strength})")
        if not -1.0 < self.nu < 0.5:
            raise ModelError(f"{self.name}: Poisson's ratio must lie between -1 and 0.5 for a "
                             f"stable isotropic material, not {self.nu}")

    def elasticity(self):
        return self.E, elasticity_matrix(1.0, self.nu)

    def strength_measure(self):
        return StressMeasure(VON_MISES_FORM / self.yield_strength ** 2)


@dataclass(eq=False)
class OrthotropicMaterial(ElasticMaterial):
    """Orthotropic material whose axes 1, 2, 3 lie along grid axes.

    ``axes`` names the grid axis of material axes 1, 2 and 3 in turn: "xyz"
    (the default) puts them along x, y and z; "zxy" puts axis 1 along z.
    ``oriented`` builds it from the two axes you think in.

    Constants are in material axes.  ``nu = (nu12, nu13, nu23)`` with
    ``nu_ij`` the contraction along j under uniaxial stress along i
    (eps_j = -nu_ij * sigma_i / E_i); ``G = (G12, G13, G23)``.
    ``strength = (X1, X2, X3)`` are uniaxial tensile strengths,
    ``compressive_strength`` the compressive ones (positive numbers), and
    ``shear_strength = (X12, X13, X23)`` shear strengths, MPa.  Without
    ``compressive_strength`` compression has the tensile strengths.

    The failure index (``MaxFailureIndex``) is the Tsai-Wu criterion as an
    inverse strength ratio (theory manual §8.1): 1 at failure, and the
    factor the stress state could be scaled by to fail, so
    ``<= 1 / safety_factor`` is a safety factor on the load.  It reads
    sigma / Xk under uniaxial tension along axis k, |sigma| / Xck under
    compression and tau / Xkl under shear in plane kl.

    For a planar FFF print the convention is: 1 = raster (filament)
    direction, 2 = across the rasters in the layer, 3 = build direction.
    """

    name: str
    E: tuple               # (E1, E2, E3), MPa
    nu: tuple              # (nu12, nu13, nu23)
    G: tuple               # (G12, G13, G23), MPa
    density: float         # kg/m^3
    strength: tuple        # (X1, X2, X3), MPa, tensile
    shear_strength: tuple  # (X12, X13, X23), MPa
    axes: str = "xyz"
    compressive_strength: tuple | None = None   # (Xc1, Xc2, Xc3), MPa; None: as in tension

    _tuple_fields: ClassVar[tuple] = ("E", "nu", "G", "strength", "shear_strength",
                                      "compressive_strength")

    def __post_init__(self):
        for f in self._tuple_fields:
            if getattr(self, f) is None:
                continue
            v = tuple(float(x) for x in getattr(self, f))
            if len(v) != 3:
                raise ModelError(f"{self.name}: {f} needs three values, got {len(v)}")
            setattr(self, f, v)
        if sorted(self.axes) != list(AXES):
            raise ModelError(f"{self.name}: axes must be a permutation of 'xyz', not {self.axes!r}")
        if min(self.E + self.G + self.strength + self.shear_strength
               + (self.compressive_strength or ())) <= 0:
            raise ModelError(f"{self.name}: moduli and strengths must be positive "
                             "(compressive strengths too: give their magnitude)")
        if self.density <= 0:
            raise ModelError(f"{self.name}: density must be positive, not {self.density}")
        if np.linalg.eigvalsh(self._compliance()).min() <= 0:
            raise ModelError(f"{self.name}: these constants give no stable material (the "
                             "compliance matrix is not positive definite); check the Poisson's "
                             "ratios against nu_ij**2 < E_i / E_j")

    def oriented(self, raster: str, build: str) -> "OrthotropicMaterial":
        """The same material with axis 1 (the raster direction of a print)
        along grid axis ``raster`` and axis 3 (the build direction) along
        ``build``; axis 2 takes the remaining one."""
        if raster == build or {raster, build} - set(AXES):
            raise ModelError("raster and build must be two different axes of 'xyz'")
        across = next(a for a in AXES if a not in (raster, build))
        return replace(self, axes=raster + across + build)

    def _compliance(self) -> np.ndarray:
        """Compliance in material axes, Voigt [11, 22, 33, 23, 13, 12]."""
        (E1, E2, E3), (n12, n13, n23), (G12, G13, G23) = self.E, self.nu, self.G
        C = np.diag([1 / E1, 1 / E2, 1 / E3, 1 / G23, 1 / G13, 1 / G12])
        C[0, 1] = C[1, 0] = -n12 / E1
        C[0, 2] = C[2, 0] = -n13 / E1
        C[1, 2] = C[2, 1] = -n23 / E2
        return C

    def _voigt_order(self) -> list[int]:
        """Grid Voigt index of each material Voigt index [11, 22, 33, 23, 13, 12]."""
        g = [AXES.index(a) for a in self.axes]        # grid index of material axis k
        shear = {frozenset((1, 2)): 3, frozenset((0, 2)): 4, frozenset((0, 1)): 5}
        return g + [shear[frozenset((g[1], g[2]))], shear[frozenset((g[0], g[2]))],
                    shear[frozenset((g[0], g[1]))]]

    def _to_grid(self, M: np.ndarray) -> np.ndarray:
        """Re-index a Voigt 6x6 matrix or 6-vector from material axes to grid
        axes.  The axes are a permutation of the grid's, so this is exact and
        only moves entries (engineering shear keeps its sign)."""
        p = self._voigt_order()
        out = np.zeros_like(M, dtype=float)
        out[np.ix_(p, p) if M.ndim == 2 else p] = M
        return out

    def elasticity(self):
        E0 = max(self.E)
        return E0, self._to_grid(np.linalg.inv(E0 * self._compliance()))

    def strength_measure(self):
        """Tsai-Wu with the Tsai-Hahn interaction, in grid axes (theory
        manual (8.1a), (8.1b)): Y = T V T with T_k = 1 / sqrt(Xk Xck) and
        the shear terms 1 / (sqrt(3) Xkl); w_k = 1 / Xk - 1 / Xck.  Equal
        strengths in tension and compression give w = 0, and no linear term."""
        Xt = np.array(self.strength)
        Xc = Xt if self.compressive_strength is None else np.array(self.compressive_strength)
        Xq = Xt if self.compressive_strength is None else np.sqrt(Xt * Xc)
        X12, X13, X23 = self.shear_strength
        r3 = np.sqrt(3.0)
        T = np.diag([*(1 / Xq), 1 / (r3 * X23), 1 / (r3 * X13), 1 / (r3 * X12)])
        w = np.concatenate([1 / Xt - 1 / Xc, np.zeros(3)])
        return StressMeasure(self._to_grid(T @ VON_MISES_FORM @ T),
                             self._to_grid(w) if np.any(w) else None)


# Typical room-temperature values; check your supplier's data before relying on them.
AL6061_T6 = Material("Al 6061-T6", E=68_900.0, nu=0.33, density=2_700.0, yield_strength=276.0)
ALSI10MG_AM = Material("AlSi10Mg (LPBF, stress relieved)", E=70_000.0, nu=0.33, density=2_670.0,
                       yield_strength=200.0)
TI6AL4V_AM = Material("Ti-6Al-4V (LPBF, annealed)", E=110_000.0, nu=0.34, density=4_430.0,
                      yield_strength=880.0)
SS316L_AM = Material("316L (LPBF)", E=193_000.0, nu=0.30, density=7_990.0, yield_strength=450.0)
# C36000 free-cutting brass, the usual heat-set insert alloy (Copper
# Development Association data).  Yield is the soft temper's, the lowest listed.
BRASS_C36000 = Material("Brass C36000", E=97_000.0, nu=0.31, density=8_500.0, yield_strength=124.0)

# PLA, planar FFF print with every layer's rasters in one direction (axis 1),
# solid infill.  PROVISIONAL: meant to follow Song et al. (2017), "Measurements
# of the mechanical response of unidirectional 3D-printed PLA", Materials &
# Design 123, 154-164, but the paper could not be read when this was written,
# so no value here has been checked against it.  Where each value comes from:
#   E1, E2      tensile moduli 3430-3680 MPa attributed to Song et al. by a
#               secondary source (Materials 13, 15, 2020); higher one taken
#               along the rasters.
#   E3          assumed equal to E2 (both cross the bonds between filaments).
#   nu          0.34, attributed to Song's Table 6 by a secondary source that
#               also calls that table's Poisson ratios inconsistent; used for all three.
#   G12, G13    1500 MPa, attributed to Song's Table 6 by the same source.
#   G23         assumed E2 / (2 (1 + nu23)), isotropic across the rasters.
#   X1, X2      tensile strengths 47 and 30 MPa: the ends of the 30-47 MPa
#               range in the secondary source; along the rasters is the higher.
#   X3          assumed equal to X2 (failure across bonds either way).
#   X12, X13, X23  assumed X2 / sqrt(3) = 17 MPa: the bond read with von Mises.
#   density     assumed bulk PLA, 1240 kg/m^3 (a print is a few percent lighter).
# Replace with the paper's values, or better, with coupons from your own printer.
PLA_FFF_UNIDIRECTIONAL = OrthotropicMaterial(
    "PLA, FFF unidirectional (PROVISIONAL, after Song et al. 2017, unverified)",
    E=(3_680.0, 3_430.0, 3_430.0), nu=(0.34, 0.34, 0.34),
    G=(1_500.0, 1_500.0, 3_430.0 / (2 * 1.34)), density=1_240.0,
    strength=(47.0, 30.0, 30.0), shear_strength=(30.0 / 3 ** 0.5,) * 3)
