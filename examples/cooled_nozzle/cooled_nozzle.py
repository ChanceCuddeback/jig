"""A small water-cooled thrust chamber: gas, wall, water and stress at once.

Burnt gas at 0.35 MPa and 2900 degC heats a copper-alloy wall; water in twelve
channels takes the heat away.  Every wall and channel dimension follows the
nozzle's contour.  ``optimize`` finds the lightest chamber whose wall stays
below 200 degC and elastic, for a limited pressure drop.  The stress is
almost all thermal: the hot side wants to grow and the cold side holds it.
That is why the pressure is low: at 1 MPa the same wall yields at the throat,
as the walls of real chambers do, and is then a matter of fatigue life.

This is a sizing study.  Bartz's correlation reads high against measurements
(README, "Flow models"), and nothing here models injection, film cooling,
boiling, yielding or fatigue.

Run:  uv run examples/cooled_nozzle/cooled_nozzle.py         (about 8 min at 1 mm)
"""

import argparse

import numpy as np

import jig
from jig import geometry as G

# The bore: position along the axis and radius, mm.  The throat is an arc of
# THROAT_ARC radius between a 30-degree and a 15-degree cone.
LENGTH, CHAMBER, THROAT, EXIT, THROAT_ARC = 70.0, 15.0, 8.0, 11.0, 10.0
CHANNELS = 12
# The water's centreline when nothing has been designed yet, over the bore, mm.
OVER = 3.7


def bore() -> list[tuple[float, float]]:
    """The contour's corners from x = 0 to LENGTH."""
    down, up = np.radians(30.0), np.radians(15.0)
    turn = np.linspace(-down, up, 10)
    arc = np.stack([np.sin(turn), 1 - np.cos(turn)], 1) * THROAT_ARC + (0.0, THROAT)
    start = arc[0, 0] - (CHAMBER - arc[0, 1]) / np.tan(down)
    stop = arc[-1, 0] + (EXIT - arc[-1, 1]) / np.tan(up)
    pts = np.array([(start, CHAMBER), *arc, (stop, EXIT)])
    pts[:, 0] += LENGTH - stop
    return [(0.0, CHAMBER), *map(tuple, pts)]


COPPER = jig.Material(
    # CuCrZr, round handbook numbers that have not been traced to a source.
    "CuCrZr (illustrative)", E=125_000.0, nu=0.33, density=8_900.0, yield_strength=300.0,
    thermal=jig.Thermal(320.0, 17e-6, strength=((20.0, 1.0), (200.0, 0.87), (400.0, 0.67), (500.0, 0.4))))
WATER = jig.Fluid("water at 50 degC", density=988.0, viscosity=5.5e-4, conductivity=0.64,
                  specific_heat=4_180.0, valid=(10.0, 90.0))
# Roughly LOX and ethanol.
GAS = jig.Gas("burnt gas (illustrative)", gamma=1.2, molar_mass=23.0, viscosity=9e-5, prandtl=0.6)


def build_study(voxel: float = 1.0) -> jig.Study:
    """A quarter: ``symmetry`` mirrors it in y, and z = 0 is held in z."""
    # The region that holds the water reaches from 1 to 6 mm over the bore, so
    # the channel must end below 6 mm and the part above it in every design.
    wall = jig.Param("wall", 2.5, bounds=(2.0, 3.0), description="bore to channel")
    height = jig.Param("height", 2.5, bounds=(2.0, 3.0), description="channel, radial")
    width = jig.Param("width", 3.0, bounds=(2.0, 3.6), description="channel, around")
    jacket = jig.Param("jacket", 3.0, bounds=(2.5, 5.0), description="channel to outside")

    contour = bore()
    ahead, behind = (-5.0, CHAMBER), (LENGTH + 5.0, EXIT)
    line = [ahead, *contour[1:-1], behind]
    solid = G.Revolve([(ahead[0], 0), *[(x, r + wall + height + jacket) for x, r in line], (behind[0], 0)], axis="x")
    gas = G.Revolve([(ahead[0] - 5, 0), (ahead[0] - 5, CHAMBER), *line, (behind[0] + 5, EXIT), (behind[0] + 5, 0)],
                    axis="x")

    def channel(angle, over, w, h):
        """One along the contour, its middle ``over`` the bore."""
        a = np.radians(angle)
        path = [(x, (r + over) * np.cos(a), (r + over) * np.sin(a)) for x, r in line]
        return G.RectSweep(path, w, h, normal=(0.0, -np.sin(a), np.cos(a)))
    step = 360.0 / CHANNELS
    water = G.PolarArray(channel(step / 2, wall + height * 0.5, width, height), CHANNELS, axis="x", angle=step / 2)

    nozzle = jig.Nozzle(
        jig.Region("bore", G.Revolve([(-9, 0), *[(x, r + 1.0) for x, r in line], (LENGTH + 9, 0)], axis="x")),
        GAS, chamber_pressure=0.35, chamber_temperature=2_900.0, axis="x", sector=0.5)
    cooling = []
    for k in range(CHANNELS // 4):
        a = step * (k + 0.5)
        # the water runs against the gas, along a fixed line that the design stays around
        path = [(x, (r + OVER) * np.cos(np.radians(a)), (r + OVER) * np.sin(np.radians(a)))
                for x, r in reversed(contour)]
        cooling.append(jig.CoolantChannel(
            f"water {k + 1}", jig.Region(f"water {k + 1}", channel(a, 3.5, 4.4, 5.0)), tuple(path), WATER,
            mass_flow=0.10, inlet_temperature=20.0, inlet_pressure=1.5))

    size = 30.0
    flat = jig.Region("z = 0", G.Box((LENGTH / 2, 0, 0), (200, 200, 0.1)))
    front = jig.Region("front", G.Box((0, 0, 0), (0.1, 200, 200)))
    return jig.Study(
        name="cooled nozzle",
        geometry=G.Difference(solid, G.union(gas, water)),
        material=COPPER,
        domain=jig.Domain((0, -size, 0), (LENGTH, size, size), voxel, symmetry="y",
                          cuts=("x lo", "x hi", "z lo")),
        supports=[jig.Fixed(front, "x"), jig.Fixed(flat, "z")],
        loads=[],
        conditions=[jig.NozzleHeat(nozzle, wall_temperature=100.0, throat_curvature=THROAT_ARC),
                    jig.NozzlePressure(nozzle), *cooling],
        objective=jig.Minimize(jig.Mass()),
        constraints=[jig.MaxTemperature() <= 200.0,
                     jig.MaxFailureIndex(ignore_near_bcs=3.0) <= 0.8,
                     jig.CoolantPressureDrop("water 2") <= 0.10,
                     jig.CoolantOutletTemperature("water 2") <= 60.0],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--voxel", type=float, default=1.0)
    ap.add_argument("--once", action="store_true", help="analyse the starting design only")
    args = ap.parse_args()
    study = build_study(args.voxel)
    if args.once:
        ev = study.evaluate(gradients=False)
        print(ev.summary(), {k: round(v, 3) for k, v in ev.peaks.items()})
    else:
        print(jig.optimize(study, rounds=2, maxiter=12).report())
