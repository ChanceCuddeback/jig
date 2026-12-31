"""The Study: one declarative object describing *what* the part must do.

A Study bundles geometry, material, analysis domain, boundary conditions,
objective and constraints.  It is plain data (``to_json()`` / ``from_dict``),
and ``evaluate(values, backend=...)`` turns it into numbers plus exact
gradients with respect to every design parameter on any analysis backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .errors import ModelError
from .expr import Node, Param
from .geometry import Shape
from .limits import check_min_buckling_factor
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
    refuses loads or supports that are not.

    Material past the box is not analysed, and a run whose shape reaches past
    a face says so (``Evaluation.warnings``).  ``cuts`` names the faces that
    are meant to cut the part, such as ``("z lo",)`` for a half model whose
    supports hold the plane z = lo; they are not reported."""

    lo: tuple
    hi: tuple
    voxel: float
    symmetry: str | None = None
    cuts: tuple = ()

    def __post_init__(self):
        self.lo, self.hi = tuple(map(float, self.lo)), tuple(map(float, self.hi))
        if len(self.lo) != 3 or len(self.hi) != 3:
            raise ModelError(f"Domain lo and hi need three coordinates each, got {self.lo} and {self.hi}")
        if not all(a < b for a, b in zip(self.lo, self.hi)):
            raise ModelError(f"Domain: lo {self.lo} must be below hi {self.hi} on every axis")
        if not self.voxel > 0:
            raise ModelError(f"Domain: voxel must be a positive size in mm, not {self.voxel}")
        if self.symmetry not in (None, "x", "y", "z"):
            raise ModelError(f"Domain: symmetry must be None, 'x', 'y' or 'z', not {self.symmetry!r}")
        faces = [f"{a} {end}" for a in "xyz" for end in ("lo", "hi")]
        self.cuts = (self.cuts,) if isinstance(self.cuts, str) else tuple(self.cuts)
        if not set(self.cuts) <= set(faces):
            raise ModelError(f"Domain: cuts must be among {faces}, not {list(self.cuts)}")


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

    def __post_init__(self):
        if not self.penal >= 1:
            raise ModelError(f"Settings: penal must be at least 1, not {self.penal}")
        if not 0 < self.emin < 1:
            raise ModelError(f"Settings: emin is a stiffness ratio between 0 and 1, not {self.emin}")
        if not self.projection_width > 0:
            raise ModelError(f"Settings: projection_width must be positive, not {self.projection_width}")
        if int(self.cells) != self.cells or self.cells < 1:
            raise ModelError(f"Settings: cells must be a whole number of at least 1, not {self.cells}")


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
    inclusions: list = field(default_factory=list)  # Inclusion: other material inside the domain
    # Boundary conditions and sources of physics other than elasticity, such
    # as HeatSource; using one switches its physics on.
    conditions: list = field(default_factory=list)
    # Physics to configure or add (jig.Physics); those the supports, loads,
    # conditions and responses imply are added with their defaults.
    physics: list = field(default_factory=list)
    # The least buckling factor each load case must keep, >= 1.  Only the
    # body-fitted check (jig.validate) computes it; no optimizer is steered by it.
    min_buckling_factor: float = 1.0
    # What the part rests against, slides on or is pressed onto (jig.Contact).
    contacts: list = field(default_factory=list)

    def __post_init__(self):
        check_min_buckling_factor(self)

    @property
    def nonlinear(self) -> bool:
        """Whether something in it can let go, slide or was tightened first."""
        return bool(self.contacts) or any(getattr(s, "tightened", False) for s in self.supports)

    @property
    def bodies(self) -> list:
        """The elastic bodies its contacts name (``jig.Body``), each once."""
        out = {}
        for b in (b for c in self.contacts for b in (c.of, c.against) if hasattr(b, "supports")):
            if out.setdefault(b.name, b) is not b and out[b.name].to_dict() != b.to_dict():
                raise ModelError(f"two different bodies are both called {b.name!r}")
        return list(out.values())

    # -- design variables ------------------------------------------------------
    def design_params(self) -> list[Param]:
        return [p for p in self.geometry.params() if p.bounds is not None]

    def initial_values(self) -> dict[str, float]:
        return {p.name: p.value for p in self.geometry.params()}

    def responses(self) -> list[Response]:
        """Every response of the study once, by label.  One response may carry
        several limits (``sag <= 0.1``, ``sag >= 0.05``).  After a JSON round
        trip they hold equal copies of it, which count as one."""
        out = ([self.objective.response] + [c.response for c in self.constraints]
               + list(self.monitor))
        seen, uniq, labels = set(), [], {}
        for r in out:
            if id(r) in seen:
                continue
            seen.add(id(r))
            if r.label in labels:
                if r.to_dict() == labels[r.label].to_dict():
                    continue
                raise ModelError(f"two different responses are both labelled {r.label!r}; results "
                                 "are keyed by label, so give them distinct names (name=...)")
            labels[r.label] = r
            uniq.append(r)
        return uniq

    # -- evaluation --------------------------------------------------------------
    def analysis(self, backend="auto", **options) -> "Analysis":
        """Discretize for an analysis backend (name or instance; ``"auto"``:
        see ``default_analysis_backend``)."""
        from .backends import get_analysis_backend
        return get_analysis_backend(backend, **options).prepare(self)

    @serial_blas()
    def evaluate(self, values: dict | None = None, gradients: bool = True,
                 backend="auto", **options) -> "Evaluation":
        return self.analysis(backend, **options).run(values, gradients)
