"""Material records (mm-N-MPa unit system; density in kg/m^3)."""

from __future__ import annotations

from dataclasses import dataclass

from .expr import Node


@dataclass(eq=False)
class Material(Node):
    name: str
    E: float               # Young's modulus, MPa
    nu: float              # Poisson's ratio
    density: float         # kg/m^3
    yield_strength: float  # MPa


# Typical room-temperature values; check your supplier's data before relying on them.
AL6061_T6 = Material("Al 6061-T6", E=68_900.0, nu=0.33, density=2_700.0, yield_strength=276.0)
ALSI10MG_AM = Material("AlSi10Mg (LPBF, stress relieved)", E=70_000.0, nu=0.33, density=2_670.0,
                       yield_strength=200.0)
TI6AL4V_AM = Material("Ti-6Al-4V (LPBF, annealed)", E=110_000.0, nu=0.34, density=4_430.0,
                      yield_strength=880.0)
SS316L_AM = Material("316L (LPBF)", E=193_000.0, nu=0.30, density=7_990.0, yield_strength=450.0)
