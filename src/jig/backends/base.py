"""Backend interfaces.

jig separates *what* a design is (the declarative Study) from *how* it is
computed.  Two kinds of backend plug in underneath:

``AnalysisBackend``
    Turns a Study into numbers: discretize once (``prepare``), then
    ``run(values)`` returns every response and its gradient with respect to
    every design parameter.  Implementations: ``numpy`` (forward-mode dual
    numbers + hand-written adjoints) and ``jax`` (``jax.jacrev`` through the
    geometry, density, FEM and responses).

``RealizationBackend``
    Turns a shape plus parameter values into a manufacturable part (mesh,
    voxels) at high resolution, with no gradients.  Implementations: ``mesh``
    (marching cubes, always available) and ``picogk`` (PicoPie).

The optimizer and verification code only see these interfaces, so a study
runs unchanged on any backend::

    jig.optimize(study, backend="jax")
    jig.realize(study.geometry, values, study.domain, backend="picogk")

A backend is registered with ``@register_analysis`` / ``@register_realization``
and looked up by name.  ``is_available()`` lets optional dependencies (JAX,
PicoPie) stay optional.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

import numpy as np

from ..errors import ModelError, SolverError

if TYPE_CHECKING:  # pragma: no cover
    from ..physics.discretize import Discretization
    from ..study import Study


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

@dataclass
class Evaluation:
    """Backend-neutral result of analysing one design.

    ``responses`` and ``gradients`` are keyed by response label; gradients are
    NumPy arrays ordered like ``design``.  ``peaks`` holds the true (non-
    aggregated) maximum of each stress response, which the optimizer uses to
    recalibrate smooth aggregates.  ``fields`` holds per-element NumPy arrays
    for plotting and post-processing: ``rho``, and those of the study's
    physics (``von_mises``, ``temperature``, ``failure_index`` where the study
    has a ``MaxFailureIndex``), the largest over the load cases.
    ``states`` holds each physics' states, one row per load case:
    ``displacement`` (C, 3 Nn), ``temperature`` (C, Nn).
    """

    values: dict                       # parameter values used
    design: list                       # names of differentiated parameters
    responses: dict                    # label -> float
    gradients: dict                    # label -> np.ndarray (P,)
    peaks: dict = field(default_factory=dict)    # label -> float
    fields: dict = field(default_factory=dict)   # name -> np.ndarray (Ne,)
    discretization: "Discretization | None" = None
    backend: str = ""
    wrt: str = "params"   # gradients are w.r.t. "params" or per-element "density"
    states: dict = field(default_factory=dict)   # name -> np.ndarray (C, n)
    #: Where the run left what its model is valid for, one sentence each: a
    #: physics outside its range, a shape that reaches past the domain.
    warnings: list = field(default_factory=list)

    @property
    def rho(self) -> np.ndarray:
        return self.fields["rho"]

    @property
    def grid(self):
        return self.discretization.grid

    def require_finite(self, labels, gradients: dict | None = None) -> None:
        """Raise ``SolverError`` naming the responses in ``labels`` whose
        value or gradient is NaN or infinite.  The drivers call this on what
        they hand to an optimizer: MMA returns the design unchanged when it is
        given a NaN, which reads as convergence.  ``gradients``: the ones it
        is given, if not this evaluation's own."""
        grads = self.gradients if gradients is None else gradients
        bad = []
        for lab in dict.fromkeys(labels):
            if not np.isfinite(self.responses[lab]):
                bad.append(f"{lab!r} is {self.responses[lab]}")
            elif lab in grads and not np.isfinite(grads[lab]).all():
                bad.append(f"the gradient of {lab!r} is not finite")
        if bad:
            raise SolverError(f"the analysis gave numbers no optimizer can use: {', '.join(bad)}")

    def summary(self) -> str:
        return "\n".join([f"  {k:<28s} {v:12.5g}" for k, v in self.responses.items()]
                         + [f"  OUTSIDE ITS RANGE: {w}" for w in self.warnings])


class Analysis(ABC):
    """A Study discretized for one backend.  Create with ``backend.prepare``.

    ``stress_scales`` maps the label of each smooth peak estimate
    (``Response.aggregate``: every ``StressResponse``, ``MaxTemperature``)
    to the factor that makes it match the true peak.  It is solver state:
    optimizers recalibrate it (``optimize.calibrate_stress``) and backends
    read it on every run.  The Study itself is never modified.
    ``stress_measures`` maps each label to its ``StressMeasure`` for the
    study's material (fixed for the analysis)."""

    backend: "AnalysisBackend"
    study: "Study"
    discretization: "Discretization"
    stress_scales: dict

    @abstractmethod
    def run(self, values: dict | None = None, gradients: bool = True) -> Evaluation:
        """Analyse the design at ``values`` (missing params keep their
        defaults).  With ``gradients`` every response is differentiated with
        respect to every bounded Param."""

    @abstractmethod
    def run_density(self, rho: np.ndarray, gradients: bool = True) -> Evaluation:
        """Analyse an explicit per-element density field (0 = void, 1 = solid),
        bypassing the geometry.  Gradients are per element, shape (Ne,).
        This is what topology optimization (``jig.generate``) drives."""

    def run_sdf(self, phi: np.ndarray, geometry, gradients: bool = True,
                hold_weights: bool = False) -> Evaluation:
        """Analyse a shape given by its signed distance ``phi`` at the
        discretization's sub-cell samples (``sub_points``, (Ne*Q,)), with the
        finite-cell model of ``run``.  ``geometry`` is the same shape as a
        node; stress peaks are recovered on its surface.  Gradients are with
        respect to ``phi``, (Ne*Q,), and ``wrt`` is ``"sdf"``.  This is what
        the shape stage (``jig.refine``) drives.

        ``hold_weights`` leaves out the part of each stress aggregate's
        gradient that comes from its samples' weights ``ws``: a knowingly
        approximate gradient (theory manual §11.2).  Exact, that part says
        that moving the surface past the most stressed samples lowers the
        aggregate, as they drop out, though the stress there rises."""
        raise NotImplementedError(f"{type(self).__name__} cannot analyse a sampled SDF")

    # Shared helpers --------------------------------------------------------
    def _surface_peaks(self, geometry, values: dict, u: np.ndarray, fill: np.ndarray,
                       vm_cases: np.ndarray, thermal: tuple | None = None,
                       temperature: np.ndarray | None = None) -> tuple[dict, dict]:
        """Surface-recovered peak of each stress response over its load
        cases (theory §8.7), for an explicit ``geometry``, and the element
        fields they were read from, the largest over all load cases.
        ``vm_cases`` is the surface von Mises stress per case, (C, Ne);
        ``thermal`` as ``surface_stress`` takes it, ``temperature`` (C, Nn) if
        there is one."""
        from ..physics.fem import VON_MISES
        from ..responses import StressResponse
        d, peaks, fields = self.discretization, {}, {"von_mises": vm_cases.max(axis=0)}
        for r in self.study.responses():
            if isinstance(r, StressResponse):
                m = self.stress_measures[r.label]
                hot = self.hot_strength.get(r.label)
                field = vm_cases if m is VON_MISES else d.surface_stress(
                    geometry, values, u, fill, m, thermal,
                    None if hot is None else (np.asarray(temperature), hot))
                keep = d.stress_mask(r.ignore_near_bcs, r.within)
                peaks[r.label] = float(np.max(keep * field[d.response_cases(r)]))
                if r.label == self.index_label:
                    fields["failure_index"] = field.max(axis=0)
        return peaks, fields

    def _init_stress_scales(self):
        from ..responses import MaxFailureIndex, StressResponse
        stress = [r for r in self.study.responses() if isinstance(r, StressResponse)]
        peaks = [r for r in self.study.responses() if r.aggregate]
        self.stress_scales = {r.label: 1.0 for r in peaks}
        # Every failure index is the same measure; the first one gives the field.
        self.index_label = next((r.label for r in stress if isinstance(r, MaxFailureIndex)), None)
        self.aggregate_bases = {r.label: r.aggregate_base(self.study) for r in peaks}
        self.stress_measures = {r.label: self.discretization.stress_measure(r) for r in stress}
        # label -> the Thermal whose strength table it is judged with
        self.hot_strength, self._cold_strength = {}, []
        if any("temperature" in p.provides for p in self.discretization.physics):
            found = {r.label: r.softening(self.study.material) for r in stress}
            self.hot_strength = {k: t for k, t in found.items() if t is not None}
            self._cold_strength = [r.label for r in stress if isinstance(r, MaxFailureIndex)
                                   and found[r.label] is None]

    def _shape_warnings(self, wrt: str, values: dict) -> list[str]:
        """Whether an explicit shape reaches past the domain.  A density field
        cannot, and the shape stage crops its shapes."""
        from ..physics.discretize import past_domain
        return past_domain(self.study.geometry, values, self.study.domain) if wrt == "params" else []

    def _strength_warnings(self, states: dict, vol: np.ndarray) -> list[str]:
        """Failure indices judged outside what is known of the strength."""
        if not (self.hot_strength or self._cold_strength):
            return []
        d = self.discretization
        hottest = float(np.asarray(states["temperature"])[:, d.element_nodes[np.asarray(vol) >= 0.5]].max())
        out = [f"{k}: judged with the strength at {t.strength[-1][0]:g} degC, the end of the material's "
               f"table, where the part reaches {hottest:.0f} degC"
               for k, t in self.hot_strength.items() if hottest > t.strength[-1][0]]
        return out + [f"{k}: judged with one strength at every temperature, and the part reaches "
                      f"{hottest:.0f} degC; give the material Thermal(strength=...)"
                      for k in self._cold_strength]

    def recalibrate(self, ev: Evaluation, label: str, damping: float = 1.0,
                    gradients: dict | None = None) -> None:
        """Move the scale of aggregate ``label`` by ``damping`` of the way to
        the one that makes it equal ``ev``'s true peak, and rescale its value
        in ``ev`` (and its gradient in ``gradients``) to match.  No new
        analysis is needed, because an aggregate is linear in its scale.

        Where a region could hold material but the design has none, the true
        peak is 0, and a full recalibration makes the scale 0: the response
        is 0 and pulls on nothing.  The scale starts afresh once there is
        something to read."""
        scale, base = self.stress_scales[label], self.aggregate_bases[label]
        if scale == 0:
            self.stress_scales[label] = 1.0 if ev.peaks[label] > base else 0.0
            return
        raw = (ev.responses[label] - base) / scale
        if not raw > 0:       # nothing where it reads: no stress, or no temperature rise
            return
        target = (ev.peaks[label] - base) / raw
        new = target if damping == 1.0 else (1 - damping) * scale + damping * target
        ev.responses[label] = base + new * raw
        if gradients is not None:
            gradients[label] = gradients[label] * (new / scale)
        self.stress_scales[label] = new

    def _values(self, values: dict | None) -> dict:
        """Every Param's value for a run.  Refuses to change one that places a
        region, ``within`` shape or inclusion: those stay where they were when
        the analysis was prepared."""
        vals = self.study.initial_values()
        vals.update(values or {})
        moved = [f"Param {n!r} to {float(vals[n]):g}, but {', '.join(places)} was placed with {v:g}"
                 for n, (v, places) in self.discretization.placing_params.items()
                 if n in vals and float(vals[n]) != v]
        if moved:
            raise ModelError(f"the values set {'; '.join(moved)}.  Regions, within shapes and "
                             "inclusions are fixed on the grid when the analysis is prepared and "
                             "do not follow.  Build the study with the new value as the Param's "
                             "own (Param(name, value)), or place them with a plain number")
        return vals


class AnalysisBackend(ABC):
    """Factory for ``Analysis`` objects.  Instances hold backend options
    (solver choice, precision, device); they are cheap to create."""

    name: ClassVar[str] = "abstract"

    @classmethod
    def is_available(cls) -> bool:
        """True if the backend's dependencies import."""
        return True

    @abstractmethod
    def prepare(self, study: "Study") -> Analysis:
        """Discretize ``study`` (grid, supports, loads) and return an Analysis."""

    #: response type -> this backend's own implementation
    _impls: ClassVar[dict[type, Any]] = {}

    @classmethod
    def implementation(cls, response_type: type):
        """How this backend computes a response type: the function registered
        for it, or ``"evaluate"`` for ``Response.evaluate``; whichever is
        defined nearest in the class's ancestry, so a subclass inherits its
        parent's.  None if there is neither."""
        from ..responses import Response
        for c in response_type.__mro__:
            if c in cls._impls:
                return cls._impls[c]
            if c is Response:
                return None
            if "evaluate" in vars(c):
                return "evaluate"
        return None

    def supports(self, response_type: type) -> bool:
        """Whether this backend can compute (and differentiate) a response type."""
        return self.implementation(response_type) is not None

    def __repr__(self):
        return f"{type(self).__name__}()"


# ---------------------------------------------------------------------------
# Realization
# ---------------------------------------------------------------------------

@runtime_checkable
class Realized(Protocol):
    """What every realization returns: at least something that writes STL."""

    def save_stl(self, path) -> Path: ...


class RealizationBackend(ABC):
    """Builds manufacturable geometry from a shape and parameter values."""

    name: ClassVar[str] = "abstract"

    @classmethod
    def is_available(cls) -> bool:
        return True

    @abstractmethod
    def realize(self, shape, values: dict, domain, **options: Any) -> Realized:
        """Build ``shape`` at ``values`` inside ``domain``."""

    def __repr__(self):
        return f"{type(self).__name__}()"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_ANALYSIS: dict[str, type[AnalysisBackend]] = {}
_REALIZATION: dict[str, type[RealizationBackend]] = {}


def register_analysis(cls: type[AnalysisBackend]) -> type[AnalysisBackend]:
    _ANALYSIS[cls.name] = cls
    return cls


def register_realization(cls: type[RealizationBackend]) -> type[RealizationBackend]:
    _REALIZATION[cls.name] = cls
    return cls


# Named presets of a registered backend: name -> (backend, constructor options).
_ANALYSIS_PRESETS: dict[str, tuple[str, dict]] = {"jax-cg": ("jax", {"solver": "cg"})}


def default_analysis_backend() -> str:
    """The backend ``"auto"`` stands for: ``$JIG_BACKEND`` if set; otherwise
    ``"numpy"`` when PARDISO is installed (the ``pardiso`` extra); otherwise
    ``"jax-cg"`` when JAX is installed; otherwise ``"numpy"`` (SuperLU).

    The direct solve with PARDISO is the fastest on every grid measured on
    the example bracket (``benchmarks/profile_backends.py``).  Without it,
    matrix-free CG reaches grids that SuperLU's factor does not fit in
    memory."""
    env = os.environ.get("JIG_BACKEND")
    if env:
        return env
    from ..physics.sparse import pardiso_available
    if pardiso_available():
        return "numpy"
    jax_cls = _ANALYSIS.get("jax")
    return "jax-cg" if jax_cls is not None and jax_cls.is_available() else "numpy"


def _resolve(spec, registry, kind, **options):
    if isinstance(spec, (AnalysisBackend, RealizationBackend)):
        if options:
            raise TypeError("pass options to the backend constructor, not alongside an instance")
        return spec
    if registry is _ANALYSIS:
        if spec is None or spec == "auto":
            spec = default_analysis_backend()
        if spec in _ANALYSIS_PRESETS:
            spec, preset = _ANALYSIS_PRESETS[spec]
            options = {**preset, **options}
    if spec not in registry:
        known = sorted(registry) + (sorted(_ANALYSIS_PRESETS) + ["auto"] if registry is _ANALYSIS else [])
        raise ModelError(f"unknown {kind} backend {spec!r}; known: {known}")
    cls = registry[spec]
    if not cls.is_available():
        raise ImportError(f"{kind} backend {spec!r} is not installed "
                          f"(try: uv sync --extra {spec})")
    return cls(**options)


def get_analysis_backend(spec: "str | AnalysisBackend | None" = "auto", **options) -> AnalysisBackend:
    """Backend instance from a name (``"numpy"``, ``"jax"``, ``"jax-cg"``,
    ``"auto"``: see ``default_analysis_backend``) or an instance."""
    return _resolve(spec, _ANALYSIS, "analysis", **options)


def get_realization_backend(spec: "str | RealizationBackend" = "mesh", **options) -> RealizationBackend:
    return _resolve(spec, _REALIZATION, "realization", **options)


def available_backends() -> dict[str, dict[str, bool]]:
    """``{"analysis": {name: installed}, "realization": {...}}``."""
    return {"analysis": {n: c.is_available() for n, c in _ANALYSIS.items()},
            "realization": {n: c.is_available() for n, c in _REALIZATION.items()}}
