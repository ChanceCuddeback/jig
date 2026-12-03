"""formwork: declarative, physics-constrained CAD optimization.

    model  = geometry graph of Params (pure data, JSON-serializable)
    study  = model + material + supports + loads + objective + constraints
    optimize(study, backend="numpy" | "jax")   -> exact gradients, constrained optimum
    realize(..., backend="mesh" | "picogk")    -> watertight mesh or PicoGK voxels
"""

from . import geometry, materials
from .backends import (AnalysisBackend, Evaluation, JaxBackend, NumpyBackend, RealizationBackend,
                       available_backends, get_analysis_backend, get_realization_backend, realize)
from .expr import Const, EvalContext, Param, from_dict
from .optimize import OptResult, optimize, verify
from .responses import (Compliance, Constraint, Displacement, Fixed, Force, Mass, Maximize,
                        MaxVonMises, Minimize, Region, Volume)
from .study import Domain, Settings, Study

__version__ = "0.1.0"

__all__ = [
    "Param", "Const", "EvalContext", "from_dict", "geometry", "materials",
    "Study", "Domain", "Settings", "Region", "Fixed", "Force",
    "Mass", "Volume", "Compliance", "Displacement", "MaxVonMises",
    "Minimize", "Maximize", "Constraint", "optimize", "verify", "OptResult", "realize",
    "Evaluation", "AnalysisBackend", "RealizationBackend", "NumpyBackend", "JaxBackend",
    "available_backends", "get_analysis_backend", "get_realization_backend",
]
