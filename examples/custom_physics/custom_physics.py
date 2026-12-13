"""A physics of your own: electrical conduction, added without touching jig.

A busbar link carries 400 A from one bolted pad to the other and a 500 N
cable load.  jig has no electrical model, so this file adds one, with the
interface jig's own heat conduction and elasticity use:

* ``Ohmic``, a ``jig.Physics``: solves for the electric potential;
* ``Ground`` and ``Current``, two ``jig.Condition``s: where it is held, and
  where the current enters;
* ``Voltage``, a ``jig.Response``: what the optimizer limits.

Then ``optimize`` sizes the link for both at once.  Gradients, load cases,
every backend, the JSON files and the run viewer come with the interface.

Run:  uv run examples/custom_physics/custom_physics.py     (about 20 s at 2 mm)
"""

import argparse
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

import jig
from jig import geometry as G
from jig.physics.fem import scalar_stiffness


# -- the physics -----------------------------------------------------------------------------

@dataclass(eq=False)
class Ground(jig.Condition, kind="ohmic.Ground"):
    """Holds a region at 0 V."""

    physics: ClassVar[str] = "ohmic.Ohmic"
    region: jig.Region


@dataclass(eq=False)
class Current(jig.Condition, kind="ohmic.Current"):
    """Total current (A) that enters through a region."""

    physics: ClassVar[str] = "ohmic.Ohmic"
    region: jig.Region
    amperes: float
    case: str = ""


@dataclass(eq=False)
class Ohmic(jig.Physics, kind="ohmic.Ohmic"):
    """Steady electrical conduction, div(sigma grad V) = 0.

    ``conductivity`` in S/m (aluminium 6061-T6: about 25e6).  Inside, the
    unit is S/mm, so volts and amperes stay volts and amperes."""

    provides: ClassVar[tuple] = ("potential",)
    conductivity: float

    def prepare(self, disc):
        return OhmicSolver(self, disc)


class OhmicSolver(jig.LinearVoxelSolver):
    """``LinearVoxelSolver`` has the solve, the adjoint and the void model;
    this names the matrices and the conditions."""

    def __init__(self, physics, disc):
        sub = scalar_stiffness(disc.grid.h, np.eye(3), disc.cells)        # one matrix per sub-cell
        super().__init__(disc, "potential", 1e-3 * physics.conductivity,
                         {"shape": sub, "density": sub.sum(0)[None]}, void_ratio=1e-6, penal=3.0)
        fixed, sources = [], np.zeros((len(disc.cases), disc.grid.n_nodes))
        for c in disc.study.conditions:
            if isinstance(c, Ground):
                fixed.append(disc.region_nodes(c.region))
            elif isinstance(c, Current):
                nodes, weights = disc.region_weights(c.region)
                for i, case in enumerate(disc.cases):
                    if c.case in ("", case):
                        sources[i, nodes] += c.amperes * weights
        if not fixed:
            raise jig.ModelError("the current has nowhere to go: give a Ground condition")
        fixed = np.unique(np.concatenate(fixed))
        self.set_conditions(fixed, np.zeros(fixed.size), sources)
        # A shape check fails a design that cuts the current off from the ground.
        ground = np.zeros(disc.grid.n_nodes, bool)
        ground[fixed] = True
        disc.load_paths["potential"] = (sources.any(0), ground)

    def element_fields(self, states):
        """The potential of each element, for the recorder."""
        return {"potential": states["potential"][:, self.disc.element_nodes].mean(2).max(0)}


@dataclass(eq=False)
class Voltage(jig.Response, kind="ohmic.Voltage"):
    """Mean potential (V) of a region."""

    unit: ClassVar[str] = "V"
    reads: ClassVar[tuple] = ("potential",)
    one_case: ClassVar[bool] = True
    region: jig.Region
    name: str = "voltage"
    case: str = ""

    def evaluate(self, view):
        V, row = view.states["potential"], view.cases(self)[0]
        grad = np.zeros_like(V)
        grad[row] = view.discretization.mean_weights(self.region)
        return grad[row] @ V[row], {"potential": grad}, None


# -- the part --------------------------------------------------------------------------------

AMPERES, MILLIVOLTS = 400.0, 8.0


def build_study(voxel: float = 2.0) -> jig.Study:
    """A 100 x 24 mm link between two end faces, its waist and thickness free."""
    thickness = jig.Param("thickness", 8.0, bounds=(3.0, 12.0))
    waist = jig.Param("waist", 18.0, bounds=(6.0, 24.0))
    pads = [G.Box((x, 14.0, 8.0), (20.0, 24.0, thickness)) for x in (10.0, 90.0)]
    body = G.Union([G.Box((50.0, 14.0, 8.0), (100.0, waist, thickness)), *pads])
    wall = jig.Region("wall", G.box_between((-1, 0, 0), (0.1, 28, 16)))
    tip = jig.Region("tip", G.box_between((99.9, 8, 5), (101, 20, 11)))
    return jig.Study(
        geometry=body,
        material=jig.materials.AL6061_T6,
        domain=jig.Domain((0, 0, 0), (100, 28, 16), voxel),
        supports=[jig.Fixed(wall)],
        loads=[jig.Force(tip, (0.0, 500.0, 0.0))],
        physics=[Ohmic(conductivity=25e6)],
        conditions=[Ground(wall), Current(tip, AMPERES)],
        objective=jig.Minimize(jig.Mass()),
        constraints=[Voltage(tip) <= 1e-3 * MILLIVOLTS,
                     jig.MaxVonMises(ignore_near_bcs=4.0) <= 60.0],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--voxel", type=float, default=2.0)
    args = ap.parse_args()
    result = jig.optimize(build_study(args.voxel))
    print(result.report())
