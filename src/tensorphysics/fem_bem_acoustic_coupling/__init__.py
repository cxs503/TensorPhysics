"""FEM-BEM acoustic coupling verification module."""

from .solver import (
    PlateGeometry,
    ModalResult,
    RadiationResult,
    critical_frequency,
    dry_modal_frequency,
    wet_modal_frequency,
    radiation_efficiency_wallace,
    radiation_efficiency_maidanik,
    wet_modal_frequency_analytical,
    energy_conservation_check,
    non_matching_interface_error,
    convergence_order,
    cylindrical_shell_radiation,
    negative_control_check,
    run_verification_suite,
)

__all__ = [
    "PlateGeometry",
    "ModalResult",
    "RadiationResult",
    "critical_frequency",
    "dry_modal_frequency",
    "wet_modal_frequency",
    "radiation_efficiency_wallace",
    "radiation_efficiency_maidanik",
    "wet_modal_frequency_analytical",
    "energy_conservation_check",
    "non_matching_interface_error",
    "convergence_order",
    "cylindrical_shell_radiation",
    "negative_control_check",
    "run_verification_suite",
]
