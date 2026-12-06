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
from .materials import ElasticMaterial
from .responses import Response
from .threads import serial_blas

if TYPE_CHECKING:  # pragma: no cover
    from .backends import Analysis, Evaluation


@dataclass(eq=False)
class Domain(Node):
    """Analysis box and voxel size.  With ``symmetry='y'`` only the upper half
    (y >= centre) is analysed.  The Study still describes the whole part:
    geometry, supports and loads must be mirror-symmetric, and analysis
    refuses loads or supports that are not."""

    lo: tuple
    hi: tuple
    voxel: float
    symmetry: str | None = None

    def __post_init__(self):
        self.lo, self.hi = tuple(map(float, self.lo)), tuple(map(float, self.hi))


@dataclass(eq=False)
class Settings(Node):
    """Analysis model settings.

    An explicit shape (``Analysis.run``: parametric studies, ``verify``, the
    shape check in ``generate``) is analysed with the **finite cell** model:
    each voxel is split into ``cells**3`` sub-cells, and each sub-cell is
    stiff where it is inside the shape.  ``cells=3`` reads deflection and
    peak surface stress within about 5% with eight voxels through a member
    (``tests/test_validation.py``).

    ``penal`` is the SIMP exponent of the **density** model that topology
    optimization (``Analysis.run_density``) uses.  It does not apply to
    explicit shapes: penalizing a shape's cut cells would make it too soft.
    """

    penal: float = 3.0             # SIMP exponent (density model only)
    emin: float = 1e-6             # void stiffness ratio
    projection_width: float = 1.0  # inside/outside ramp half-width, in sub-cells
    cells: int = 3                 # finite-cell sub-cells per voxel edge


@dataclass(eq=False)
class Study(Node):
    geometry: Shape
    material: ElasticMaterial      # Material (isotropic) or OrthotropicMaterial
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
        seen, uniq, labels = set(), [], {}
        for r in out:
            if id(r) in seen:
                continue
            seen.add(id(r))
            if r.label in labels:
                raise ValueError(f"two different responses are both labelled {r.label!r}; results "
                                 "are keyed by label, so give them distinct names (name=...)")
            labels[r.label] = r
            uniq.append(r)
        return uniq

    # -- evaluation --------------------------------------------------------------
    def analysis(self, backend="auto", **options) -> "Analysis":
        """Discretize for an analysis backend (name or instance; ``"auto"``
        is ``jax-cg`` when JAX is installed, see ``default_analysis_backend``)."""
        from .backends import get_analysis_backend
        return get_analysis_backend(backend, **options).prepare(self)

    @serial_blas()
    def evaluate(self, values: dict | None = None, gradients: bool = True,
                 backend="auto", **options) -> "Evaluation":
        return self.analysis(backend, **options).run(values, gradients)
