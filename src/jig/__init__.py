"""jig: declarative, physics-constrained CAD optimization.

    model  = geometry graph of Params (pure data, JSON-serializable)
    study  = model + material + supports + loads + objective + constraints
    optimize(study, backend="auto" | "numpy")  -> exact gradients, constrained optimum
    realize(...)     -> watertight mesh

    part = interfaces + material + objective + constraints (no geometry)
    generate(part)   -> topology-optimized shape that meets the requirements
    generate(part, optimizer="mma" | Optimizer)  -> optimizers.py: the protocol
    generate(part, shape_stage=True), refine(result)  -> a smooth spline surface,
        optimized with the finite-cell model (refine.py)

    optimize/generate(..., on_event=listener)  -> run events (docs/icd.md):
        Recorder(root) writes them to a run directory, RunReader reads it back
"""

from . import events, geometry, materials
from .backends import (AnalysisBackend, Evaluation, NumpyBackend, RealizationBackend,
                       available_backends, default_analysis_backend, get_analysis_backend,
                       get_realization_backend, realize)
from .errors import JigError, LoadPathError, ModelError, SolverError
from .events import CancelRun, ConsoleListener, Event
from .expr import Const, EvalContext, Param, from_dict, load
from .fasteners import Fastener
from .joints import BoltStress, Joint, PreloadNeeded
from .interfaces import BoltHole, HeatSetInsert, Interface, KeepIn, KeepOut, LoadPad, Part, Process
from . import optimizers
from .materials import ElasticMaterial, Material, OrthotropicMaterial, Thermal
from .optimize import OptResult, optimize, verify
from .optimizers import (GCMMAOptimizer, MMAOptimizer, OCOptimizer, Optimizer,
                         available_optimizers, get_optimizer, register_optimizer)
from .recorder import Recorder, RunReader, list_runs
from .bodies import Body, BodyResponse
from .contact import Contact, ContactForce, ContactPressure
from .responses import (Compliance, Constraint, Displacement, Fixed, Force, Mass, Maximize,
                        Inclusion, MaxFailureIndex, MaxTemperature, MaxVonMises, MeanTemperature, Minimize, Reaction, ReactionForce,
                        ReactionMoment, Region, RemoteLoad, Response, Spring, StressResponse, Volume)
from .physics.base import Condition, Physics, PhysicsSolver
from .physics.elasticity import Elasticity
from .physics.heat import Convection, FixedTemperature, HeatConduction, HeatSource
from .physics.linear import LinearVoxelSolver
from .physics.loads import AeroPressure, Pressure, Profile, SurfaceLoads
from .physics.surface import SurfaceField, SurfaceFilm, SurfacePressure
from .study import Domain, Settings, Study
from .topology import GenerationResult, generate
from .refine import refine
from .printing import PrintCheck, PrintOrientations, overhangs, print_orientations
from .sweep import SweepResult, sweep
from .body_fitted import Validation, validate

__version__ = "0.3.0"

__all__ = [
    "Param", "Const", "EvalContext", "from_dict", "load", "geometry", "materials",
    "Study", "Domain", "Settings", "Region", "Fixed", "Spring", "Contact", "Body", "BodyResponse", "ContactForce", "ContactPressure", "Force", "RemoteLoad", "Inclusion",
    "Material", "ElasticMaterial", "OrthotropicMaterial",
    "Mass", "Volume", "Compliance", "Displacement", "ReactionForce", "ReactionMoment", "Reaction",
    "MaxVonMises", "MaxFailureIndex",
    "Response", "StressResponse", "MeanTemperature", "MaxTemperature",
    "Thermal", "FixedTemperature", "HeatSource", "Convection",
    "Pressure", "AeroPressure", "Profile", "SurfaceLoads",
    "SurfaceFilm", "SurfacePressure", "SurfaceField",
    "Physics", "PhysicsSolver", "LinearVoxelSolver", "Condition", "Elasticity", "HeatConduction",
    "Minimize", "Maximize", "Constraint", "optimize", "verify", "OptResult", "realize",
    "Evaluation", "AnalysisBackend", "RealizationBackend", "NumpyBackend",
    "available_backends", "default_analysis_backend", "get_analysis_backend",
    "get_realization_backend", "Part", "Interface", "BoltHole", "Joint", "BoltStress", "PreloadNeeded", "Fastener", "HeatSetInsert", "LoadPad", "KeepOut", "KeepIn", "Process",
    "generate", "GenerationResult", "refine", "sweep", "SweepResult", "validate", "Validation",
    "overhangs", "PrintCheck", "print_orientations", "PrintOrientations",
    "optimizers", "Optimizer", "MMAOptimizer", "GCMMAOptimizer", "OCOptimizer",
    "available_optimizers", "get_optimizer",
    "register_optimizer",
    "events", "Event", "CancelRun", "ConsoleListener", "Recorder", "RunReader", "list_runs",
    "JigError", "LoadPathError", "ModelError", "SolverError",
]
