"""Material models (mm-N-MPa unit system; density in kg/m^3).

Every material implements the ``ElasticMaterial`` interface, which is all the
physics reads:

* ``elasticity()``: the reference modulus ``E0`` (MPa) and the unit
  elasticity matrix ``D_hat`` in grid axes, so that ``D = E0 * D_hat``;
* ``strength_measure()``: the failure index, a ``StressMeasure`` that is 1
  when the material reaches its strength (theory manual §8.1);
* ``density``;
* ``thermal_properties()``: conductivity and expansion, from the optional
  ``Thermal`` set, for studies with heat conduction.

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


@dataclass(eq=False)
class Thermal(Node):
    """Thermal properties of a material.

    ``conductivity`` in W/(m K) and ``expansion``, the linear coefficient in
    1/K: one number, or one per material axis (1, 2, 3) for an
    ``OrthotropicMaterial``.  Both are constant with temperature.

    ``strength``: how the strength falls with temperature, as pairs
    ``(deg C, fraction of the material's strength values)`` with increasing
    temperatures, linear between them and constant beyond.  ``MaxFailureIndex``
    uses it where the study has a temperature.  Stiffness does not change."""

    conductivity: float | tuple
    expansion: float | tuple = 0.0
    strength: tuple | None = None

    def __post_init__(self):
        for f in ("conductivity", "expansion"):
            v = getattr(self, f)
            if isinstance(v, (list, tuple)):
                v = tuple(float(x) for x in v)
                if len(v) != 3:
                    raise ModelError(f"Thermal: {f} is one number or three, one per material "
                                     f"axis, not {v}")
            else:
                v = float(v)
            setattr(self, f, v)
        if np.min(self.conductivity) <= 0:
            raise ModelError(f"Thermal: conductivity must be positive, not {self.conductivity}")
        if self.strength is not None:
            self.strength = tuple((float(T), float(f)) for T, f in self.strength)
            T, f = np.array(self.strength).reshape(-1, 2).T
            if not len(T) or np.any(np.diff(T) <= 0) or np.min(f) <= 0:
                raise ModelError("Thermal: strength is pairs (deg C, fraction) with increasing temperatures "
                                 f"and positive fractions, not {self.strength}")

    def strength_factor(self, T):
        """The fraction of the strength left at temperatures ``T`` (deg C)."""
        at, f = np.array(self.strength).T
        return np.interp(T, at, f)

    def strength_slope(self, T) -> np.ndarray:
        """d(``strength_factor``)/dT, 1/K."""
        at, f = np.array(self.strength).T
        slope = np.concatenate([[0.0], np.diff(f) / np.diff(at), [0.0]])
        return slope[np.searchsorted(at, T, side="right")]

    def per_axis(self) -> tuple[np.ndarray, np.ndarray]:
        """``(conductivity, expansion)``, each (3,), in material axes."""
        return (np.broadcast_to(np.asarray(self.conductivity, float), 3).copy(),
                np.broadcast_to(np.asarray(self.expansion, float), 3).copy())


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

    def thermal_properties(self) -> tuple[np.ndarray, np.ndarray]:
        """``(k, alpha)`` in grid axes: conductivities (3,) in W/(m K), and
        the Voigt strain per kelvin (6,), whose shear terms are zero."""
        thermal = getattr(self, "thermal", None)
        if thermal is None:
            raise ModelError(f"{self.name} has no thermal properties; give the material "
                             "thermal=Thermal(conductivity=..., expansion=...)")
        k, alpha = thermal.per_axis()
        return k, np.concatenate([alpha, np.zeros(3)])


@dataclass(eq=False)
class Material(ElasticMaterial):
    """Isotropic material.  Its failure index is von Mises stress over
    ``yield_strength``."""

    name: str
    E: float               # Young's modulus, MPa
    nu: float              # Poisson's ratio
    density: float         # kg/m^3
    yield_strength: float  # MPa
    thermal: Thermal | None = None   # for heat conduction and thermal stress

    def __post_init__(self):
        if self.thermal is not None and any(isinstance(v, tuple) for v in
                                            (self.thermal.conductivity, self.thermal.expansion)):
            raise ModelError(f"{self.name}: an isotropic material has one conductivity and one "
                             "expansion coefficient; use OrthotropicMaterial for one per axis")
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
    thermal: Thermal | None = None   # for heat conduction and thermal stress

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

    def thermal_properties(self):
        k, alpha = super().thermal_properties()                # in material axes
        g = [AXES.index(a) for a in self.axes]                 # grid index of material axis k
        kg = np.empty(3)
        kg[g] = k[:3]
        return kg, self._to_grid(alpha)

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
# The thermal sets (W/(m K), 1/K) are commonly quoted handbook values that have
# not been traced to a source, so treat them as rough; the printed alloys'
# depend on the build and its heat treatment, and AlSi10Mg's is left out for
# that reason (about 110 to 180 W/(m K)).
AL6061_T6 = Material("Al 6061-T6", E=68_900.0, nu=0.33, density=2_700.0, yield_strength=276.0,
                     thermal=Thermal(167.0, 23.6e-6))
ALSI10MG_AM = Material("AlSi10Mg (LPBF, stress relieved)", E=70_000.0, nu=0.33, density=2_670.0,
                       yield_strength=200.0)
TI6AL4V_AM = Material("Ti-6Al-4V (LPBF, annealed)", E=110_000.0, nu=0.34, density=4_430.0,
                      yield_strength=880.0, thermal=Thermal(6.7, 8.6e-6))
SS316L_AM = Material("316L (LPBF)", E=193_000.0, nu=0.30, density=7_990.0, yield_strength=450.0,
                     thermal=Thermal(16.0, 16.0e-6))
# C36000 free-cutting brass, the usual heat-set insert alloy (Copper
# Development Association data).  Yield is the soft temper's, the lowest listed.
BRASS_C36000 = Material("Brass C36000", E=97_000.0, nu=0.31, density=8_500.0, yield_strength=124.0,
                        thermal=Thermal(115.0, 20.5e-6))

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


def _flat_print(name: str, E, X, *, nu: float, density: float,
                compressive=None) -> OrthotropicMaterial:
    """A solid (100% infill) FFF print from a data sheet that tests flat (XY)
    and upright (Z) bars: ``E`` and ``X`` are the two moduli and strengths.
    Its layers cross at +-45 degrees, so directions 1 and 2 are alike.

    Assumed, because no data sheet states them: the shear moduli are those of
    an isotropic material with the lower modulus of the two directions, and
    the shear strengths are the weaker direction's strength over sqrt(3).
    """
    (e, ez), (x, xz) = E, X
    soft = min(e, ez)
    return OrthotropicMaterial(
        name, E=(e, e, ez), nu=(nu,) * 3, G=(e / (2 * (1 + nu)),) + (soft / (2 * (1 + nu)),) * 2,
        density=density, strength=(x, x, xz),
        shear_strength=(x / 3 ** 0.5,) + (min(x, xz) / 3 ** 0.5,) * 2,
        compressive_strength=compressive)


# Printed PLA and nylon.  Short-term strengths at room temperature, means of a
# few bars on the maker's printer at its best settings: a print of yours can be
# weaker, above all across its layers, and both creep under a load that stays.
#
# PLA: UltiMaker PLA data sheet v5.00 (ASTM D3039, 0.15 mm layers, 100% infill).
#   Flat bar 3250 MPa, yields at 52.5 MPa; upright bar 3071 MPa, breaks at
#   33.1 MPa without yielding.  Softens at 59 degC (glass transition).
#   Compression: Brischetto & Torre 2020, American J. Eng. Appl. Sci. 13(4),
#   563-583: 82.9 MPa at the end of the linear range, one print direction; the
#   other had not yielded when the machine reached its limit.  Used for all
#   three axes.  Poisson's ratio 0.35 is assumed.
PLA_FFF = _flat_print("PLA, FFF print (UltiMaker data sheet v5.00)", (3_250.0, 3_071.0), (52.5, 33.1),
                      nu=0.35, density=1_240.0, compressive=(82.9,) * 3)
# Nylon, room dry: UltiMaker Nylon (PA6/66) data sheet v5.00, tested as PLA was.
#   Flat bar 2331 MPa, yields at 63.1 MPa; upright bar 2300 MPa, breaks at
#   23.0 MPa.  The sheet does not state the bars' moisture.
# Nylon, wet: Polymaker PolyMide CoPA (PA6/66) data sheet v5.4 (ISO 527),
#   annealed bars after 48 h in water at 60 degC (6.2% moisture): 724 and
#   660 MPa, 34.3 and 13.7 MPa.  The worst case; a part in room air ends up in
#   between, so check a design with both.
#   Neither sheet has a compressive strength, so the tensile one is used for
#   both, which is on the safe side.  Poisson's ratio 0.39 is assumed.
NYLON_FFF = _flat_print("Nylon PA6/66, FFF print, dry (UltiMaker data sheet v5.00)", (2_331.0, 2_300.0),
                        (63.1, 23.0), nu=0.39, density=1_140.0)
NYLON_FFF_WET = _flat_print("Nylon PA6/66, FFF print, water-soaked (Polymaker CoPA data sheet v5.4)",
                            (724.0, 660.0), (34.3, 13.7), nu=0.39, density=1_120.0)
