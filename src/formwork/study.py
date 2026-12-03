"""The Study: one declarative object describing *what* the part must do.

A Study bundles geometry, material, analysis domain, boundary conditions,
objective and constraints.  It is plain data (``to_json()`` / ``from_dict``),
and ``evaluate(values, backend=...)`` turns it into numbers plus exact
gradients with respect to every design parameter on any analysis backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .expr import Node, Param
from .geometry import Shape
from .materials import Material
from .responses import Response

if TYPE_CHECKING:  # pragma: no cover
    from .backends import Analysis, Evaluation


@dataclass(eq=False)
class Domain(Node):
    """Analysis box and voxel size.  With ``symmetry='y'`` only the upper half
    (y >= centre) is analysed and the geometry must be mirror-symmetric."""

    lo: tuple
    hi: tuple
    voxel: float
    symmetry: str | None = None

    def __post_init__(self):
        self.lo, self.hi = tuple(map(float, self.lo)), tuple(map(float, self.hi))


@dataclass(eq=False)
class Settings(Node):
    penal: float = 3.0           # SIMP exponent
    emin: float = 1e-6           # void stiffness ratio
    projection_width: float = 0.5  # Heaviside half-width, in voxels


@dataclass(eq=False)
class Study(Node):
    geometry: Shape
    material: Material
    domain: Domain
    supports: list
    loads: list
    objective: Node
    constraints: list = field(default_factory=list)
    settings: Settings = field(default_factory=Settings)
    name: str = "study"
    monitor: list = field(default_factory=list)   # responses reported, not constrained

    # -- design variables ------------------------------------------------------
    def design_params(self) -> list[Param]:
        return [p for p in self.geometry.params() if p.bounds is not None]

    def initial_values(self) -> dict[str, float]:
        return {p.name: p.value for p in self.geometry.params()}

    def responses(self) -> list[Response]:
        out = ([self.objective.response] + [c.response for c in self.constraints]
               + list(self.monitor))
        seen, uniq = set(), []
        for r in out:
            if id(r) not in seen:
                seen.add(id(r))
                uniq.append(r)
        return uniq

    # -- evaluation --------------------------------------------------------------
    def analysis(self, backend="numpy", **options) -> "Analysis":
        """Discretize for an analysis backend (name or instance)."""
        from .backends import get_analysis_backend
        return get_analysis_backend(backend, **options).prepare(self)

    def evaluate(self, values: dict | None = None, gradients: bool = True,
                 backend="numpy", **options) -> "Evaluation":
        return self.analysis(backend, **options).run(values, gradients)
