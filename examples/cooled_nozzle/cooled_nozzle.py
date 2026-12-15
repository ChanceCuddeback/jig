"""A small water-cooled thrust chamber, from the thrust it must give.

You set the thrust, the chamber's pressure and the pressure outside.
``NozzleContour.for_thrust`` works out the bore from them: throat, exit,
chamber, and between throat and exit the bell of most thrust.  ``optimize``
then finds the lightest chamber that still gives the thrust, with the throat
and the exit free again beside the wall and the channels, whose wall stays
below 200 degC and elastic, for a limited pressure drop in the water.

Burnt gas at 0.35 MPa and 2900 degC heats a copper-alloy wall; water in twelve
channels takes the heat away.  The stress is almost all thermal: the hot side
wants to grow and the cold side holds it.  That is why the pressure is low: at
1 MPa the same wall yields at the throat, as the walls of real chambers do,
and is then a matter of fatigue life.

This is a sizing study.  Bartz's correlation reads high against measurements
(README, "Flow models"), and nothing here models injection, film cooling,
boiling, friction's loss of thrust, yielding or fatigue.

Run:  uv run examples/cooled_nozzle/cooled_nozzle.py         (about 20 min at 1 mm)
"""

import argparse
import dataclasses

import numpy as np

import jig
from jig import geometry as G
from jig.expr import value_of

# What the chamber must do.
THRUST, AMBIENT = 100.0, 0.0103                 # N, and MPa outside: about 16 km up
PRESSURE, TEMPERATURE = 0.35, 2_900.0           # of the gas in the chamber: MPa, deg C
# The last LENGTH mm of it are modelled; the rest is more of the same cylinder.
LENGTH = 70.0
CHANNELS = 12
# The water's centreline when nothing has been designed yet, over the bore, mm.
OVER = 3.5


COPPER = jig.Material(
    # CuCrZr, round handbook numbers that have not been traced to a source.
    "CuCrZr (illustrative)", E=125_000.0, nu=0.33, density=8_900.0, yield_strength=300.0,
    thermal=jig.Thermal(320.0, 17e-6, strength=((20.0, 1.0), (200.0, 0.87), (400.0, 0.67), (500.0, 0.4))))
WATER = jig.Fluid("water at 50 degC", density=988.0, viscosity=5.5e-4, conductivity=0.64,
                  specific_heat=4_180.0, valid=(10.0, 90.0))
# Roughly LOX and ethanol.
GAS = jig.Gas("burnt gas (illustrative)", gamma=1.2, molar_mass=23.0, viscosity=9e-5, prandtl=0.6)


def sized() -> jig.NozzleContour:
    """The bore that gives THRUST with the gas leaving at the outside
    pressure, through a bell 80% as long as a 15 degree cone."""
    return jig.NozzleContour.for_thrust(
        THRUST, GAS, PRESSURE, TEMPERATURE, AMBIENT, bell=0.8, contraction=4.0,
        characteristic_length=1_000.0)          # mm; a round number, combustion decides it


def build_study(voxel: float = 1.0) -> jig.Study:
    """A quarter: ``symmetry`` mirrors it in y, and z = 0 is held in z."""
    start = sized()
    # The region that holds the water is fixed, 1 to 5.8 mm over the bore as
    # sized, so the bounds keep the channel inside it and the part around it.
    contour = dataclasses.replace(
        start,
        throat_radius=jig.Param("throat", start.throat_radius, description="throat radius",
                                bounds=(start.throat_radius - 0.2, start.throat_radius + 0.2)),
        exit_radius=jig.Param("exit", start.exit_radius, description="exit radius",
                              bounds=(start.exit_radius - 0.6, start.exit_radius + 0.4)))
    wall = jig.Param("wall", 2.1, bounds=(2.0, 2.6), description="bore to channel")
    height = jig.Param("height", 2.1, bounds=(2.0, 2.5), description="channel, radial")
    width = jig.Param("width", 3.4, bounds=(2.0, 3.6), description="channel, around")
    jacket = jig.Param("jacket", 3.5, bounds=(2.5, 5.0), description="channel to outside")

    def beyond(c):
        """The contour, going straight on past the exit."""
        return [*c.points(exit_at=LENGTH), (LENGTH + 5.0, c.exit_radius)]
    line, fixed = beyond(contour), [tuple(map(value_of, p)) for p in beyond(start)]
    head, back = line[0][0], LENGTH + 5.0
    solid = G.Revolve([(head, 0), *[(x, r + wall + height + jacket) for x, r in line], (back, 0)], axis="x")
    gas = G.Revolve([(head - 5, 0), (head - 5, contour.chamber_radius), *line, (back + 5, contour.exit_radius),
                     (back + 5, 0)], axis="x")

    def channel(line, angle, over, w, h):
        """One along ``line``, its middle ``over`` the bore."""
        a = np.radians(angle)
        path = [(x, (r + over) * np.cos(a), (r + over) * np.sin(a)) for x, r in line]
        return G.RectSweep(path, w, h, normal=(0.0, -np.sin(a), np.cos(a)))
    step = 360.0 / CHANNELS
    water = G.PolarArray(channel(line, step / 2, wall + height * 0.5, width, height), CHANNELS, axis="x", angle=step / 2)

    nozzle = jig.Nozzle(
        jig.Region("bore", G.Revolve(
            [(fixed[0][0], 0), *[(x, r + 1.0) for x, r in fixed], (back, 0)], axis="x")),
        GAS, PRESSURE, TEMPERATURE, axis="x", sector=0.5)
    cooling = []
    for k in range(CHANNELS // 4):
        a = step * (k + 0.5)
        # the water runs against the gas, along a fixed line that the design stays around
        path = [(x, (r + OVER) * np.cos(np.radians(a)), (r + OVER) * np.sin(np.radians(a)))
                for x, r in np.clip(fixed, (0.0, 0.0), (LENGTH, np.inf))[::-1]]
        path = [p for k, p in enumerate(path) if k == 0 or p != path[k - 1]]
        cooling.append(jig.CoolantChannel(
            f"water {k + 1}", jig.Region(f"water {k + 1}", channel(fixed, a, 3.4, 4.4, 4.8)), tuple(path), WATER,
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
        conditions=[jig.NozzleHeat(nozzle, wall_temperature=100.0, throat_curvature=start.throat_curvature),
                    jig.NozzlePressure(nozzle, AMBIENT), *cooling],
        objective=jig.Minimize(jig.Mass()),
        constraints=[jig.Thrust(nozzle, AMBIENT, start.flow_factor) >= THRUST,
                     jig.MaxTemperature() <= 200.0,
                     jig.MaxFailureIndex(ignore_near_bcs=3.0) <= 0.8,
                     jig.CoolantPressureDrop("water 2") <= 0.10,
                     jig.CoolantOutletTemperature("water 2") <= 60.0],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--voxel", type=float, default=1.0)
    ap.add_argument("--once", action="store_true", help="analyse the starting design only")
    ap.add_argument("--validate", type=float, metavar="MM",
                    help="check the result on tetrahedra of this size (1.4: about 8 min)")
    args = ap.parse_args()
    study = build_study(args.voxel)
    if args.once:
        ev = study.evaluate(gradients=False)
        print(ev.summary(), {k: round(v, 3) for k, v in ev.peaks.items()})
    else:
        result = jig.optimize(study, rounds=2, maxiter=12)
        print(result.report())
        if args.validate:
            print("Body-fitted check:")
            print(jig.validate(study, result.values, size=args.validate).summary())
