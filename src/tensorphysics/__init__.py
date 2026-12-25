"""TensorPhysics: solver-neutral multiphysics orchestration."""
from .artifact_store import ArtifactStore, ArtifactStoreError, LocalArtifactStore
from .s3_artifact_store import S3ArtifactStore
from .checkpoint import Checkpoint, CheckpointError, CheckpointStore
from .config import SimulationConfig
from .coupling import CouplingContext, CouplingError, CouplingManager, CouplingPhase
from .diagnostics import DiagnosticRecord, Diagnostics
from .fields import FieldDescriptor, FieldExchangeError, FieldStore, FieldValue
from .protocols import Solver, SolverContext, SolverState
from .platform_registry import PlatformRegistryError, TensorPlatformRunRegistry
from .provenance import ArtifactRef, ManifestError, RunManifest, RunStatus, ValidationStatus
from .research_contracts import (
    ExperimentPlan, ResearchContractError, ResearchGoal, ResearchMemoryRecord, ValidationReport,
)
from .research_runtime import (
    AgentBackend, AgentRequest, AgentResult, InvalidTaskTransition, ResearchRuntimeError,
    ResearchTask, ResearchTaskStore, TaskEvent, TaskNotFoundError, TaskStatus,
)
from .research_runner import ResearchTaskRunner, ResearchValidator
from .research_policy import ResearchDecision, decide_next_action
from .agent_subprocess import SubprocessAgentBackend
from .scheduler import Simulation, SimulationError, SimulationState
from .campaign import (
    CouplingClock, CouplingClockSpec, ExchangeEvent, FailureFace, FailureFacePacket,
    FailureFaceV1, GeometryContractRegistry, GeometryHandle, LedgerEntry, PrincipalDimensions,
    QuantityKind, ReferenceFluxes, SideLedger, build_reference_dual_ledgers, clock_drift,
    reconcile, reconcile_books, schema_fingerprints, tetrahedron_face_packet,
    verify_alignment, verify_same_batch,
)

from importlib import import_module as _import_module

_LAZY_EXPORTS = {
    "WinklerPlateParams": ".ice_sheet",
    "navier_center_deflection": ".ice_sheet",
    "navier_deflection_field": ".ice_sheet",
    "solve_winkler_plate_fd": ".ice_sheet",
    "winkler_kw_parametric": ".ice_sheet",
    "CouplingDomain": ".multifield_coupling",
    "EnergyFlux": ".multifield_coupling",
    "EnergyLedger": ".multifield_coupling",
    "InterpolationOrder": ".multifield_coupling",
    "MultiFieldCouplingSimulator": ".multifield_coupling",
    "MultiFieldCouplingResult": ".multifield_coupling",
    "SubCyclingConfig": ".multifield_coupling",
    "SimpleLBMSolver": ".multifield_coupling",
    "SimpleFEMSolver": ".multifield_coupling",
    "SimpleDEMSolver": ".multifield_coupling",
    "interpolate_temporal": ".multifield_coupling",
    "FARADAY_CONSTANT": ".fuel_cell",
    "H2_MOLAR_MASS": ".fuel_cell",
    "H2_LOWER_HEATING_VALUE": ".fuel_cell",
    "PEMFCParameters": ".fuel_cell",
    "FuelCellEnergyLedger": ".fuel_cell",
    "FuelComparison": ".fuel_cell",
    "activation_overpotential": ".fuel_cell",
    "cell_voltage": ".fuel_cell",
    "concentration_overpotential": ".fuel_cell",
    "compare_fuel_paths": ".fuel_cell",
    "hydrogen_consumption_rate": ".fuel_cell",
    "hydrogen_mass_rate": ".fuel_cell",
    "hydrogen_specific_consumption": ".fuel_cell",
    "nernst_voltage": ".fuel_cell",
    "ohmic_overpotential": ".fuel_cell",
    "polarization_curve": ".fuel_cell",
    "stack_power": ".fuel_cell",
    "stack_voltage": ".fuel_cell",
    "standard_fuel_comparison": ".fuel_cell",
}


def __getattr__(name):
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = [
    "ArtifactStore", "ArtifactStoreError", "LocalArtifactStore", "S3ArtifactStore",
    "Checkpoint", "CheckpointError", "CheckpointStore", "CouplingContext",
    "CouplingError", "CouplingManager", "CouplingPhase", "DiagnosticRecord",
    "Diagnostics", "ArtifactRef", "ManifestError", "RunManifest", "RunStatus",
    "ValidationStatus", "ResearchGoal", "ExperimentPlan", "ValidationReport",
    "ResearchMemoryRecord", "ResearchContractError", "ResearchDecision", "decide_next_action", "FieldDescriptor", "FieldExchangeError",
    "FieldStore", "FieldValue", "Simulation", "SimulationConfig", "SimulationError",
    "SimulationState", "Solver", "SolverContext", "SolverState",
    "PlatformRegistryError", "TensorPlatformRunRegistry",
    "AgentBackend", "AgentRequest", "AgentResult", "InvalidTaskTransition",
    "ResearchRuntimeError", "ResearchTask", "ResearchTaskStore", "TaskEvent",
    "TaskNotFoundError", "TaskStatus", "ResearchTaskRunner", "ResearchValidator",
    "SubprocessAgentBackend",
    "WinklerPlateParams", "navier_center_deflection", "navier_deflection_field",
    "solve_winkler_plate_fd", "winkler_kw_parametric",
    "CouplingClock", "CouplingClockSpec", "ExchangeEvent", "FailureFace",
    "FailureFacePacket", "FailureFaceV1", "GeometryContractRegistry", "GeometryHandle",
    "LedgerEntry", "PrincipalDimensions", "QuantityKind", "ReferenceFluxes", "SideLedger",
    "build_reference_dual_ledgers", "clock_drift", "reconcile", "reconcile_books",
    "schema_fingerprints", "tetrahedron_face_packet", "verify_alignment", "verify_same_batch",
    # Multi-field coupling
    "CouplingDomain", "EnergyFlux", "EnergyLedger", "InterpolationOrder",
    "MultiFieldCouplingSimulator", "MultiFieldCouplingResult", "SubCyclingConfig",
    "SimpleLBMSolver", "SimpleFEMSolver", "SimpleDEMSolver", "interpolate_temporal",
    # Fuel cell
    "FARADAY_CONSTANT", "H2_MOLAR_MASS", "H2_LOWER_HEATING_VALUE",
    "PEMFCParameters", "FuelCellEnergyLedger", "FuelComparison",
    "activation_overpotential", "cell_voltage", "concentration_overpotential",
    "compare_fuel_paths", "hydrogen_consumption_rate", "hydrogen_mass_rate",
    "hydrogen_specific_consumption", "nernst_voltage", "ohmic_overpotential",
    "polarization_curve", "stack_power", "stack_voltage", "standard_fuel_comparison",
]
__version__ = "0.1.0"
