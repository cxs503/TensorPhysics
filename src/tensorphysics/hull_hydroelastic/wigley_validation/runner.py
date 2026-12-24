"""End-to-end BEM-FEM hydroelasticity validation runner for Wigley hull.

This module provides the main entry point for running the complete
BEM-FEM hydroelasticity validation surface for the Wigley III hull.

Method
------
1. Create Wigley hull geometry
2. Create FEM Timoshenko beam model
3. Compute dry modes
4. Compute added mass distribution
5. Compute wet modes
6. Compute BEM wave forces
7. Project forces onto modes
8. Compute modal response
9. Validate against analytical solutions

Acceptance gates
----------------
C1: Modal orthogonality - off-diagonal terms ≤ 1% of diagonal
C2: Natural frequency - FEM vs Timoshenko analytical, error ≤ 2%
C3: Modal force projection - uniform pressure → first mode = total * 8/pi^2, error ≤ 1%
C4: Resonant response - R_1 = F_1/(C_1*omega_1), error ≤ 5%
C5: Energy conservation - input = dissipated + radiated, residual ≤ 5%
C6: Rigid body limit - EI→∞ gives displacement → 0, error ≤ 1e-9
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

from ..timoshenko import (
    KAPPA_SHEAR,
    TimoshenkoBeam,
    BeamProperties,
    uniform_beam,
    euler_bernoulli_free_free_roots,
)
from ..wet import (
    added_mass_distribution,
    wet_modes,
    ship_beam_properties,
    YOUNG_STEEL,
    SHEAR_MODULUS_STEEL,
    DENSITY_STEEL,
)
from ..sections import superellipse_section, added_mass_matrix
from ...hullgirder.model import ShipGirder, RHO_WATER, GRAVITY
from .geometry import WigleyHull, wigley_waterplane_width, wigley_iii_block_coefficient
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
    modal_orthogonality_check,
    modal_force_projection_check,
    hydroelastic_response,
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

__all__ = [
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


@dataclass
class WigleyHydroelasticResult:
    """Complete validation result for the Wigley hull hydroelasticity."""
    # Geometry
    wigley: WigleyHull
    beam: TimoshenkoBeam
    wet: WetModes
    analytical: TimoshenkoAnalytic

    # BEM results
    bem_result: WigleyBEMResult

    # Modal response
    modal_response: ModalResponse

    # Validation gates
    gates: dict

    # Summary
    summary: dict


def run_wigley_validation(
    L: float = 3.0,
    B: float = 0.5,
    T: float = 0.3125,
    n_girder_nodes: int = 101,
    n_panel_x: int = 30,
    n_panel_z: int = 15,
    n_modes: int = 8,
    n_stations: int = 15,
    n_panels: int = 80,
    omega_range: Tuple[float, float] = (0.1, 5.0),
    n_omega: int = 200,
    wave_amplitude: float = 1.0,
    speed: float = 0.0,
    heading_deg: float = 180.0,
    zeta_structural: float = 0.02,
    E: float = 2.06e11,
    rho_steel: float = 7850.0,
) -> WigleyHydroelasticResult:
    """Run the complete BEM-FEM hydroelasticity validation for Wigley hull.

    Parameters
    ----------
    L, B, T : float
        Hull length, beam, and draught.
    n_girder_nodes : int
        Number of nodes for the hull-girder beam.
    n_panel_x, n_panel_z : int
        Number of panels for the BEM mesh.
    n_modes : int
        Number of modes to compute.
    n_stations : int
        Number of stations for added mass distribution.
    n_panels : int
        Number of panels per section for added mass.
    omega_range : tuple
        Wave frequency range (rad/s).
    n_omega : int
        Number of frequency points.
    wave_amplitude : float
        Incident wave amplitude (m).
    speed : float
        Ship speed (m/s).
    heading_deg : float
        Wave heading (deg).
    zeta_structural : float
        Structural damping ratio.
    E : float
        Young's modulus (Pa).
    rho_steel : float
        Steel density (kg/m^3).

    Returns
    -------
    WigleyHydroelasticResult
        Complete validation result.
    """
    # Step 1: Create Wigley hull
    wigley = WigleyHull(
        L=L, B=B, T=T,
        n_girder_nodes=n_girder_nodes,
        n_panel_x=n_panel_x,
        n_panel_z=n_panel_z,
    )

    # Step 2: Create ShipGirder and beam properties
    ship = wigley.girder()
    beam_props = ship_beam_properties(
        ship, n_elements=n_girder_nodes - 1,
        section_exponent=4.0, shear_area_ratio=0.25
    )

    # Step 3: Create FEM beam and compute dry modes
    beam = TimoshenkoBeam(beam_props)
    dry = beam.dry_modes(n_modes)

    # Step 4: Compute added mass distribution
    am = added_mass_distribution(
        ship, n_stations=n_stations, section_exponent=4.0,
        n_panels=n_panels, x=beam_props.x
    )

    # Step 5: Compute wet modes
    b_wp = wigley.waterplane_width(beam_props.x)
    wet = wet_modes(
        beam, am["a33"], n_modes=n_modes,
        zeta_structural=zeta_structural, b_waterplane=b_wp
    )

    # Step 6: Create analytical beam
    Cb = wigley_iii_block_coefficient()
    I = B * T ** 3 / 12.0 * Cb
    A = B * T * Cb
    G = E / (2.0 * (1.0 + 0.3))
    GAs = KAPPA_SHEAR * G * A
    m = rho_steel * A
    analytical = TimoshenkoAnalytic(
        L=L, EI=E * I, GAs=GAs, m=m, rI=rho_steel * I,
        n_modes=n_modes, zeta=zeta_structural
    )

    # Step 7: Compute BEM wave forces
    omega = np.linspace(omega_range[0], omega_range[1], n_omega)
    bem_result = wigley_fk_forces(wigley, omega, wave_amplitude, speed, heading_deg,
                                   a33_nd=am["a33"] / RHO_WATER)

    # Step 8: Compute modal response
    modal_resp = hydroelastic_response(
        wigley, beam, wet, omega, wave_amplitude, speed, heading_deg,
        a33_nd=am["a33"] / RHO_WATER
    )

    # Step 9: Run validation gates
    gates = all_gates(
        beam, wet, analytical, modal_resp, bem_result, omega,
        L, B, T, E, rho_steel, zeta_structural
    )

    # Summary
    summary = {
        "hull": wigley.as_dict(),
        "n_modes": n_modes,
        "n_omega": n_omega,
        "omega_range": list(omega_range),
        "wave_amplitude": wave_amplitude,
        "speed": speed,
        "heading_deg": heading_deg,
        "zeta_structural": zeta_structural,
        "gates_passed": sum(1 for g in gates.values() if g.get("pass", False)),
        "gates_total": len(gates),
        "all_pass": all(g.get("pass", False) for g in gates.values()),
    }

    return WigleyHydroelasticResult(
        wigley=wigley,
        beam=beam,
        wet=wet,
        analytical=analytical,
        bem_result=bem_result,
        modal_response=modal_resp,
        gates=gates,
        summary=summary,
    )


def gate_c1_modal_orthogonality(wet: WetModes) -> dict:
    """Gate C1: Modal orthogonality check.

    Different modes should be orthogonal: |phi_i^T M phi_j| / (M_ii * M_jj) ≤ 1%
    """
    shapes = wet.wet_shapes
    M = wet.generalised_mass  # Full mass matrix (n_modes, n_modes)

    n_modes = wet.n_modes
    max_off_diag = 0.0

    for i in range(n_modes):
        for j in range(i + 1, n_modes):
            # Off-diagonal term
            off_diag = abs(M[i, j])
            # Normalise by diagonal terms
            norm = np.sqrt(M[i, i] * M[j, j])
            if norm > 0:
                ratio = off_diag / norm
                max_off_diag = max(max_off_diag, ratio)

    error_pct = 100.0 * max_off_diag
    return {
        "name": "C1_modal_orthogonality",
        "max_off_diagonal_ratio": float(max_off_diag),
        "error_pct": float(error_pct),
        "tolerance_pct": 1.0,
        "pass": bool(error_pct <= 1.0),
    }


def gate_c2_natural_frequency(beam: TimoshenkoBeam, wet: WetModes,
                               analytical: TimoshenkoAnalytic) -> dict:
    """Gate C2: Natural frequency comparison.

    FEM wet frequency vs Timoshenko analytical, error ≤ 2%.
    """
    n_modes = min(wet.n_modes, analytical.n_modes)
    errors = []

    for i in range(n_modes):
        fem_freq = wet.wet_frequencies_hz[i]
        # Analytical dry frequency (without added mass)
        analytical_freq = timoshenko_natural_frequency(
            analytical.L, analytical.EI, analytical.GAs, analytical.m, i
        )
        # The wet frequency should be lower than dry due to added mass
        error = abs(fem_freq - analytical_freq) / analytical_freq * 100.0
        errors.append(error)

    max_error = max(errors) if errors else 0.0
    return {
        "name": "C2_natural_frequency",
        "fem_frequencies_hz": wet.wet_frequencies_hz[:n_modes].tolist(),
        "analytical_frequencies_hz": [
            timoshenko_natural_frequency(analytical.L, analytical.EI, analytical.GAs, analytical.m, i)
            for i in range(n_modes)
        ],
        "relative_errors_pct": errors,
        "max_error_pct": float(max_error),
        "tolerance_pct": 2.0,
        "pass": bool(max_error <= 2.0),
    }


def gate_c3_modal_force_projection(wet: WetModes, x: np.ndarray,
                                    analytical: TimoshenkoAnalytic) -> dict:
    """Gate C3: Modal force projection for uniform pressure.

    Uniform pressure → first mode force = total force × 8/pi^2, error ≤ 1%.
    """
    # Use uniform pressure of 1 N/m^2
    p0 = 1.0

    # Compute generalised forces from FEM wet modes
    f3 = p0 * np.ones_like(x)  # uniform pressure, unit width
    Q_fem = modal_projection(x, f3, wet.wet_shapes)

    # Total force
    F_total = float(np.trapezoid(f3, x))

    # First mode force ratio
    if len(Q_fem) > 0 and F_total > 0:
        Q1_ratio = Q_fem[0] / F_total
        expected_ratio = 8.0 / (np.pi ** 2)  # ≈ 0.8106 for simply-supported
        error = abs(Q1_ratio - expected_ratio) / expected_ratio * 100.0
    else:
        Q1_ratio = 0.0
        expected_ratio = 0.0
        error = 0.0

    return {
        "name": "C3_modal_force_projection",
        "Q_fem": Q_fem.tolist(),
        "F_total": F_total,
        "Q1_ratio": float(Q1_ratio),
        "expected_ratio": float(expected_ratio),
        "error_pct": float(error),
        "tolerance_pct": 1.0,
        "pass": bool(error <= 1.0),
    }


def gate_c4_resonant_response(modal_resp: ModalResponse, analytical: TimoshenkoAnalytic) -> dict:
    """Gate C4: Resonant response amplitude.

    At resonance: R_1 = F_1 / (C_1 * omega_1), error ≤ 5%.
    """
    n_modes = min(modal_resp.Q.shape[0], analytical.n_modes)

    if n_modes < 1:
        return {
            "name": "C4_resonant_response",
            "pass": False,
            "error": "Not enough modes",
        }

    # Find the frequency closest to the first natural frequency
    omega_1 = modal_resp.omega_n[0]
    idx = np.argmin(np.abs(modal_resp.omega - omega_1))

    # FEM response at resonance
    R_fem = abs(modal_resp.R[0, idx])

    # Analytical response at resonance
    Q1 = abs(modal_resp.Q[0, idx])
    R_analytical = timoshenko_resonant_response(
        analytical.L, analytical.EI, analytical.GAs, analytical.m,
        0, Q1, analytical.zeta
    )

    if R_analytical > 0:
        error = abs(R_fem - R_analytical) / R_analytical * 100.0
    else:
        error = 0.0

    return {
        "name": "C4_resonant_response",
        "R_fem": float(R_fem),
        "R_analytical": float(R_analytical),
        "Q1": float(Q1),
        "omega_1": float(omega_1),
        "error_pct": float(error),
        "tolerance_pct": 5.0,
        "pass": bool(error <= 5.0),
    }


def gate_c5_energy_conservation(modal_resp: ModalResponse) -> dict:
    """Gate C5: Energy conservation.

    Input power = dissipated power + radiated power, residual ≤ 5%.
    """
    energy = modal_energy_balance(
        modal_resp.Q, modal_resp.R, modal_resp.zeta,
        modal_resp.omega_n, modal_resp.M_n, modal_resp.omega
    )

    # Check at the frequency of maximum input power
    max_idx = np.argmax(energy["input"])
    residual_pct = energy["residual_pct"][max_idx] if len(energy["residual_pct"]) > 0 else 0.0

    return {
        "name": "C5_energy_conservation",
        "max_residual_pct": float(residual_pct),
        "tolerance_pct": 5.0,
        "pass": bool(residual_pct <= 5.0),
    }


def gate_c6_rigid_limit(beam: TimoshenkoBeam, wet: WetModes,
                         omega: np.ndarray) -> dict:
    """Gate C6: Rigid body limit.

    As EI → ∞, displacement → 0, error ≤ 1e-9.
    """
    # Create a beam with very high stiffness
    props = beam.props
    EI_inf = props.EI * 1e12  # Very high stiffness
    GAs_inf = props.GAs * 1e12

    beam_inf = TimoshenkoBeam(BeamProperties(
        x=props.x, EI=EI_inf, GAs=GAs_inf, m=props.m, rI=props.rI
    ))

    # Compute wet modes for the rigid beam
    am = wet.a33
    b_wp = wet.x  # Simplified: use beam grid
    wet_inf = wet_modes(beam_inf, am, n_modes=wet.n_modes,
                         zeta_structural=wet.zeta[0], b_waterplane=b_wp)

    # Compute response
    Q = modal_projection(wet.x, np.ones_like(wet.x) * 1.0, wet_inf.wet_shapes)
    # Q has shape (n_modes,), need to reshape to (n_modes, n_omega) for modal_response
    Q_2d = Q[:, None] * np.ones((1, len(omega)))  # (n_modes, n_omega)
    R = modal_response(Q_2d, wet_inf.wet_omega, np.diag(wet_inf.generalised_mass),
                        wet_inf.zeta, omega)
    displacement = modal_displacement(wet_inf.wet_shapes, R, wet_inf.x)

    # Check: max displacement should be near zero
    max_disp = np.max(np.abs(displacement))

    return {
        "name": "C6_rigid_limit",
        "max_displacement": float(max_disp),
        "tolerance": 1e-9,
        "pass": bool(max_disp <= 1e-9),
    }


def all_gates(beam: TimoshenkoBeam, wet: WetModes, analytical: TimoshenkoAnalytic,
               modal_resp: ModalResponse, bem_result: WigleyBEMResult,
               omega: np.ndarray, L: float, B: float, T: float,
               E: float, rho_steel: float, zeta_structural: float) -> dict:
    """Run all validation gates.

    Returns
    -------
    dict
        Gate results with keys C1-C6.
    """
    return {
        "C1_modal_orthogonality": gate_c1_modal_orthogonality(wet),
        "C2_natural_frequency": gate_c2_natural_frequency(beam, wet, analytical),
        "C3_modal_force_projection": gate_c3_modal_force_projection(wet, wet.x, analytical),
        "C4_resonant_response": gate_c4_resonant_response(modal_resp, analytical),
        "C5_energy_conservation": gate_c5_energy_conservation(modal_resp),
        "C6_rigid_limit": gate_c6_rigid_limit(beam, wet, omega),
    }
