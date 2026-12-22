"""BEM potential flow wave force calculation for Wigley hull.

This module computes the frequency-domain wave excitation forces on a Wigley III
hull using a simplified panel-method approach based on Michell's thin-ship theory
and the Froude-Krylov force approximation.

Method
------
The wave excitation force on each panel is computed as the integral of the
incident wave pressure over the panel area:

    F_i = -i * omega * rho * integral_{S_i} phi_incident * n_i dS

where phi_incident = (g * A / omega) * exp(k*z) * cos(k*x) is the incident
wave velocity potential (deep water, head seas).

For the Wigley hull, we use:
1. Froude-Kylov force: pressure from incident wave only (no diffraction)
2. Diffraction correction: optional, using the sectional added mass from
   the 2-D strip theory (same as in hull_hydroelastic/sections.py)

The generalised modal force is then:
    Q_n(omega) = integral_{-L/2}^{L/2} f3(x, omega) * phi_n(x) dx

where f3 is the sectional vertical force per unit length and phi_n is the
n-th dry mode shape.

Evidence grade: APPROXIMATE (Froude-Kylov + strip diffraction, no 3-D
radiation/diffraction Green function).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from ...hullgirder.model import RHO_WATER, GRAVITY
from .geometry import WigleyHull, wigley_iii_geometry

__all__ = [
    "WigleyBEMResult",
    "wigley_fk_forces",
    "wigley_fk_sectional_force",
    "wigley_generalised_force",
    "wigley_excitation_matrix",
    "wigley_heave_excitation_RAO",
    "wigley_pitch_excitation_RAO",
]


@dataclass
class WigleyBEMResult:
    """Results from the BEM wave force calculation."""
    omega: np.ndarray           # wave frequency (rad/s)
    Q_heave: np.ndarray         # generalised heave force (N)
    Q_pitch: np.ndarray         # generalised pitch force (N*m)
    Q_modes: np.ndarray         # generalised forces for all modes (N_modes, n_omega)
    sectional_force: np.ndarray # sectional force per unit length (n_x, n_omega)
    x: np.ndarray               # longitudinal stations
    phi_incident: np.ndarray    # incident wave potential at waterline (n_x, n_omega)
    wave_amplitude: float       # incident wave amplitude (m)
    encounter_omega: np.ndarray # encounter frequency (rad/s)
    speed: float                # ship speed (m/s)
    heading_deg: float          # wave heading (deg)


def wigley_fk_sectional_force(x: np.ndarray, omega: float, wave_amplitude: float,
                               L: float = 3.0, B: float = 0.5, T: float = 0.3125,
                               speed: float = 0.0, heading_deg: float = 180.0,
                               include_diffraction: bool = True,
                               a33_nd: np.ndarray | None = None) -> np.ndarray:
    """Froude-Krylov sectional vertical force per unit length (N/m).

    The sectional force is the integral of the incident wave pressure over the
    local cross-section wetted area. For deep water head seas:

        f3(x, omega) = rho * g * A * exp(-k*T) * b(x) * cos(k*x)
                     + rho * omega^2 * A * exp(-k*T) * a33_nd(x) * cos(k*x)

    where the second term is the diffraction correction from sectional added mass.

    Parameters
    ----------
    x : np.ndarray
        Longitudinal stations (m).
    omega : float
        Wave frequency (rad/s).
    wave_amplitude : float
        Incident wave amplitude (m).
    L, B, T : float
        Hull dimensions.
    speed : float
        Ship speed (m/s).
    heading_deg : float
        Wave heading (deg), 180 = head seas.
    include_diffraction : bool
        Whether to include the diffraction correction.
    a33_nd : np.ndarray, optional
        Non-dimensional sectional added mass (a33/rho, m^2).

    Returns
    -------
    np.ndarray
        Sectional force per unit length (N/m).
    """
    x = np.asarray(x, dtype=float)
    k = omega ** 2 / GRAVITY  # wave number
    c = np.cos(np.deg2rad(heading_deg))

    # Encounter frequency
    omega_e = omega - k * speed * c

    # Waterplane width
    b = B * (1.0 - (2.0 * x / L) ** 2) * (1.0 + 0.2 * (2.0 * x / L) ** 2)
    b = np.clip(b, 0.0, None)

    # Incident wave potential at waterline
    phi_inc = (GRAVITY * wave_amplitude / omega) * np.exp(-k * T) * np.cos(k * x)

    # Froude-Krylov force: pressure * wetted area
    # p = -rho * d(phi)/dt = i * omega * rho * phi
    # Vertical force = integral of p * n_z dS ≈ p * b(x) for small angles
    f_fk = RHO_WATER * GRAVITY * wave_amplitude * np.exp(-k * T) * b * np.cos(k * x)

    # Diffraction correction (if requested)
    f_diff = np.zeros_like(x)
    if include_diffraction and a33_nd is not None:
        a33_nd = np.asarray(a33_nd, dtype=float)
        f_diff = RHO_WATER * omega_e ** 2 * wave_amplitude * np.exp(-k * T) * a33_nd * np.cos(k * x)

    return f_fk + f_diff


def wigley_fk_forces(wigley: WigleyHull, omega: np.ndarray, wave_amplitude: float = 1.0,
                      speed: float = 0.0, heading_deg: float = 180.0,
                      include_diffraction: bool = True,
                      a33_nd: np.ndarray | None = None) -> WigleyBEMResult:
    """Compute Froude-Kylov wave forces on the Wigley hull.

    Parameters
    ----------
    wigley : WigleyHull
        Wigley hull geometry.
    omega : np.ndarray
        Wave frequencies (rad/s).
    wave_amplitude : float
        Incident wave amplitude (m).
    speed : float
        Ship speed (m/s).
    heading_deg : float
        Wave heading (deg).
    include_diffraction : bool
        Whether to include diffraction correction.
    a33_nd : np.ndarray, optional
        Non-dimensional sectional added mass.

    Returns
    -------
    WigleyBEMResult
        Wave force results.
    """
    x = wigley.girder_grid()
    b = wigley.waterplane_width(x)

    n_x = x.size
    n_omega = omega.size

    # Compute sectional forces for all frequencies
    sectional_force = np.zeros((n_x, n_omega))
    phi_incident = np.zeros((n_x, n_omega))

    for j, om in enumerate(omega):
        sectional_force[:, j] = wigley_fk_sectional_force(
            x, om, wave_amplitude, wigley.L, wigley.B, wigley.T,
            speed, heading_deg, include_diffraction, a33_nd
        )
        k = om ** 2 / GRAVITY
        c = np.cos(np.deg2rad(heading_deg))
        omega_e = om - k * speed * c
        phi_incident[:, j] = (GRAVITY * wave_amplitude / om) * np.exp(-k * wigley.T) * np.cos(k * x)

    # Encounter frequency
    k_grid = omega ** 2 / GRAVITY
    encounter_omega = omega - k_grid * speed * np.cos(np.deg2rad(heading_deg))

    return WigleyBEMResult(
        omega=omega,
        Q_heave=np.zeros(n_omega),  # computed via modal projection
        Q_pitch=np.zeros(n_omega),
        Q_modes=np.zeros((0, n_omega)),
        sectional_force=sectional_force,
        x=x,
        phi_incident=phi_incident,
        wave_amplitude=wave_amplitude,
        encounter_omega=encounter_omega,
        speed=speed,
        heading_deg=heading_deg,
    )


def wigley_generalised_force(x: np.ndarray, omega: float, sectional_force: np.ndarray,
                              shapes: np.ndarray) -> np.ndarray:
    """Compute generalised modal forces from sectional forces.

    Q_n(omega) = integral_{-L/2}^{L/2} f3(x, omega) * phi_n(x) dx

    Parameters
    ----------
    x : np.ndarray
        Longitudinal stations (m).
    omega : float
        Wave frequency (rad/s).
    sectional_force : np.ndarray
        Sectional force per unit length (N/m), shape (n_x,).
    shapes : np.ndarray
        Mode shapes, shape (n_modes, n_x).

    Returns
    -------
    np.ndarray
        Generalised forces (N or N*m depending on mode), shape (n_modes,).
    """
    x = np.asarray(x, dtype=float)
    sectional_force = np.asarray(sectional_force, dtype=float)
    shapes = np.asarray(shapes, dtype=float)

    weights = np.gradient(x)
    Q = np.array([float(np.trapezoid(sectional_force * phi, x)) for phi in shapes])
    return Q


def wigley_excitation_matrix(x: np.ndarray, omega: np.ndarray, wigley: WigleyHull,
                              shapes: np.ndarray, wave_amplitude: float = 1.0,
                              speed: float = 0.0, heading_deg: float = 180.0,
                              a33_nd: np.ndarray | None = None) -> np.ndarray:
    """Compute the full excitation matrix Q[n, k].

    Parameters
    ----------
    x : np.ndarray
        Longitudinal stations (m).
    omega : np.ndarray
        Wave frequencies (rad/s).
    wigley : WigleyHull
        Wigley hull geometry.
    shapes : np.ndarray
        Mode shapes, shape (n_modes, n_x).
    wave_amplitude : float
        Incident wave amplitude (m).
    speed : float
        Ship speed (m/s).
    heading_deg : float
        Wave heading (deg).
    a33_nd : np.ndarray, optional
        Non-dimensional sectional added mass.

    Returns
    -------
    np.ndarray
        Generalised force matrix, shape (n_modes, n_omega).
    """
    n_modes = shapes.shape[0]
    n_omega = omega.size
    Q = np.zeros((n_modes, n_omega))

    for j, om in enumerate(omega):
        f3 = wigley_fk_sectional_force(
            x, om, wave_amplitude, wigley.L, wigley.B, wigley.T,
            speed, heading_deg, True, a33_nd
        )
        Q[:, j] = wigley_generalised_force(x, om, f3, shapes)

    return Q


def wigley_heave_excitation_RAO(omega: np.ndarray, wigley: WigleyHull,
                                 wave_amplitude: float = 1.0,
                                 speed: float = 0.0, heading_deg: float = 180.0) -> np.ndarray:
    """Heave excitation RAO (transfer function) for the Wigley hull.

    The heave RAO is the generalised heave force divided by the wave amplitude.

    Parameters
    ----------
    omega : np.ndarray
        Wave frequencies (rad/s).
    wigley : WigleyHull
        Wigley hull geometry.
    wave_amplitude : float
        Incident wave amplitude (m).
    speed : float
        Ship speed (m/s).
    heading_deg : float
        Wave heading (deg).

    Returns
    -------
    np.ndarray
        Heave excitation RAO (N/m), shape (n_omega,).
    """
    x = wigley.girder_grid()
    b = wigley.waterplane_width(x)

    RAO = np.zeros_like(omega)
    for j, om in enumerate(omega):
        f3 = wigley_fk_sectional_force(
            x, om, wave_amplitude, wigley.L, wigley.B, wigley.T,
            speed, heading_deg, False  # no diffraction for pure FK
        )
        # Heave generalised force = integral of f3 * phi_0 dx
        # For heave, phi_0 ≈ 1 (rigid body mode)
        RAO[j] = float(np.trapezoid(f3, x)) / wave_amplitude

    return RAO


def wigley_pitch_excitation_RAO(omega: np.ndarray, wigley: WigleyHull,
                                 wave_amplitude: float = 1.0,
                                 speed: float = 0.0, heading_deg: float = 180.0) -> np.ndarray:
    """Pitch excitation RAO (transfer function) for the Wigley hull.

    Parameters
    ----------
    omega : np.ndarray
        Wave frequencies (rad/s).
    wigley : WigleyHull
        Wigley hull geometry.
    wave_amplitude : float
        Incident wave amplitude (m).
    speed : float
        Ship speed (m/s).
    heading_deg : float
        Wave heading (deg).

    Returns
    -------
    np.ndarray
        Pitch excitation RAO (N*m/m), shape (n_omega,).
    """
    x = wigley.girder_grid()
    b = wigley.waterplane_width(x)

    RAO = np.zeros_like(omega)
    for j, om in enumerate(omega):
        f3 = wigley_fk_sectional_force(
            x, om, wave_amplitude, wigley.L, wigley.B, wigley.T,
            speed, heading_deg, False
        )
        # Pitch generalised force = integral of f3 * x dx
        RAO[j] = float(np.trapezoid(f3 * x, x)) / wave_amplitude

    return RAO
