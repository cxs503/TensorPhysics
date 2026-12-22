"""BEM-FEM hydroelasticity validation surface for Wigley hull.

This module provides a complete validation surface for the BEM-FEM
hydroelasticity coupling, using the Wigley III hull as the test case.

Module structure
----------------
``geometry``  Wigley III hull geometry: panel mesh, waterplane width,
              cross-section properties, ShipGirder interface.
``bem``       BEM potential flow wave force calculation: Froude-Kylov
              forces, sectional forces, generalised modal forces, RAOs.
``modal``     Modal interface: force projection, modal response, physical
              displacement/stress, energy balance, orthogonality checks.
``analytical`` Timoshenko beam analytical solutions: natural frequencies,
               mode shapes, static deflection, modal forces, resonant response.
``runner``    End-to-end validation runner with acceptance gates C1-C6.

Physics
-------
The validation surface couples:
1. BEM potential flow (Froude-Kylov + strip diffraction) for wave forces
2. FEM Timoshenko beam for structural response
3. Modal superposition for the coupled response

Validation gates
----------------
C1: Modal orthogonality - off-diagonal terms ≤ 1% of diagonal
C2: Natural frequency - FEM vs Timoshenko analytical, error ≤ 2%
C3: Modal force projection - uniform pressure → first mode = total × 8/pi², error ≤ 1%
C4: Resonant response - R₁ = F₁/(C₁·ω₁), error ≤ 5%
C5: Energy conservation - input = dissipated + radiated, residual ≤ 5%
C6: Rigid body limit - EI→∞ gives displacement → 0, error ≤ 1e-9

Evidence grade
--------------
REAL: Timoshenko dry modes, 2-D added mass, modal superposition,
      Froude-Kylov wave forces, energy balance.
APPROXIMATE: Strip diffraction correction (no 3-D radiation/diffraction),
             rigid body limit approximation.
NOT MODELLED: 3-D radiation Green function, forward-speed effects,
              horizontal/torsional modes, bow-flare slamming.
"""

from .geometry import (
    WigleyHull,
    wigley_iii_geometry,
    wigley_iii_y,
    wigley_iii_block_coefficient,
    wigley_waterplane_width,
    wigley_cross_section,
)
from .bem import (
    WigleyBEMResult,
    wigley_fk_forces,
    wigley_fk_sectional_force,
    wigley_generalised_force,
    wigley_excitation_matrix,
    wigley_heave_excitation_RAO,
    wigley_pitch_excitation_RAO,
)
from .modal import (
    ModalResponse,
    modal_projection,
    modal_response,
    modal_displacement,
    modal_stress,
    modal_energy_balance,
    hydroelastic_response,
    modal_orthogonality_check,
    modal_force_projection_check,
)
from .analytical import (
    TimoshenkoAnalytic,
    timoshenko_natural_frequency,
    timoshenko_static_deflection,
    timoshenko_mode_shape,
    timoshenko_modal_force_uniform,
    timoshenko_resonant_response,
    wigley_beam_analytic,
)
from .runner import (
    WigleyHydroelasticResult,
    run_wigley_validation,
    gate_c1_modal_orthogonality,
    gate_c2_natural_frequency,
    gate_c3_modal_force_projection,
    gate_c4_resonant_response,
    gate_c5_energy_conservation,
    gate_c6_rigid_limit,
    all_gates,
)

__all__ = [
    # Geometry
    "WigleyHull",
    "wigley_iii_geometry",
    "wigley_iii_y",
    "wigley_iii_block_coefficient",
    "wigley_waterplane_width",
    "wigley_cross_section",
    # BEM
    "WigleyBEMResult",
    "wigley_fk_forces",
    "wigley_fk_sectional_force",
    "wigley_generalised_force",
    "wigley_excitation_matrix",
    "wigley_heave_excitation_RAO",
    "wigley_pitch_excitation_RAO",
    # Modal
    "ModalResponse",
    "modal_projection",
    "modal_response",
    "modal_displacement",
    "modal_stress",
    "modal_energy_balance",
    "hydroelastic_response",
    "modal_orthogonality_check",
    "modal_force_projection_check",
    # Analytical
    "TimoshenkoAnalytic",
    "timoshenko_natural_frequency",
    "timoshenko_static_deflection",
    "timoshenko_mode_shape",
    "timoshenko_modal_force_uniform",
    "timoshenko_resonant_response",
    "wigley_beam_analytic",
    # Runner
    "WigleyHydroelasticResult",
    "run_wigley_validation",
    "gate_c1_modal_orthogonality",
    "gate_c2_natural_frequency",
    "gate_c3_modal_force_projection",
    "gate_c4_resonant_response",
    "gate_c5_energy_conservation",
    "gate_c6_rigid_limit",
    "all_gates",
]
