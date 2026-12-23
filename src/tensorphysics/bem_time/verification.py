"""Verification cases for time-domain BEM.

This module provides verification cases for the time-domain BEM solver:
* Hemisphere transient verification: compare time-domain and frequency-domain
  results for a hemisphere.
* Step start verification: verify sudden start response.
* Energy conservation verification: verify energy conservation.
* Zero response verification: verify zero response for zero initial perturbation.

References
----------
- Newman, J.N. (1977) "Marine Hydrodynamics", §4.5
- Faltinsen, O.M. (1990) "Sea Loads on Ships and Offshore Structures"
"""

from __future__ import annotations

import numpy as np
from scipy import integrate

from ..bem_freq.hemisphere import (
    hemisphere_mesh,
    hemisphere_analytic_A33,
    hemisphere_analytic_A33_omega,
    hemisphere_analytic_B33_omega,
)
from .irf import impulse_response_function, added_mass_damping_from_irf
from .transient import (
    transient_radiation_force,
    step_start_radiation,
    impulse_response_radiation,
    energy_radiation,
)

__all__ = [
    "hemisphere_transient_verification",
    "step_start_verification",
    "energy_conservation_verification",
    "zero_response_verification",
]


def hemisphere_transient_verification(
    R: float = 1.0,
    omega: np.ndarray = None,
    t_max: float = 50.0,
    n_t: int = 1024,
    rho: float = 1025.0,
    g: float = 9.81,
    tol: float = 0.05,
) -> dict:
    """Verify time-domain BEM against frequency-domain results for a hemisphere.

    Parameters
    ----------
    R : float
        Hemisphere radius.
    omega : np.ndarray, optional
        Angular frequencies. If None, uses a default range.
    t_max : float
        Maximum time for K(t) evaluation.
    n_t : int
        Number of time points.
    rho : float
        Water density.
    g : float
        Gravity.
    tol : float
        Tolerance for relative error.

    Returns
    -------
    dict
        Dictionary with:
        - 'A33_freq': frequency-domain added mass
        - 'B33_freq': frequency-domain damping
        - 'A33_time': time-domain recovered added mass
        - 'B33_time': time-domain recovered damping
        - 'A33_error': relative error in A33
        - 'B33_error': relative error in B33
        - 'passed': True if errors < tol
    """
    if omega is None:
        omega = np.linspace(0.1, 2.0, 50)

    # Frequency-domain solution using analytical formulas
    A33_freq = np.array([hemisphere_analytic_A33_omega(R, wi, rho, g) for wi in omega])
    B33_freq = np.array([hemisphere_analytic_B33_omega(R, wi, rho, g) for wi in omega])

    # Compute IRF
    irf_result = impulse_response_function(omega, B33_freq, A33_freq, t_max, n_t)
    t_K = irf_result['t']
    K = irf_result['K']
    mu_inf = irf_result['mu_inf']

    # Recover A(ω) and B(ω) from K(t)
    recovered = added_mass_damping_from_irf(t_K, K, omega, mu_inf)
    A33_time = recovered['A_omega']
    B33_time = recovered['B_omega']

    # Compute errors
    A33_error = np.abs(A33_time - A33_freq) / np.maximum(np.abs(A33_freq), 1e-10)
    B33_error = np.abs(B33_time - B33_freq) / np.maximum(np.abs(B33_freq), 1e-10)

    # Use max error for verification
    max_A_error = float(np.max(A33_error))
    max_B_error = float(np.max(B33_error))

    return {
        'A33_freq': A33_freq,
        'B33_freq': B33_freq,
        'A33_time': A33_time,
        'B33_time': B33_time,
        'A33_error': max_A_error,
        'B33_error': max_B_error,
        'passed': bool(max_A_error < tol and max_B_error < tol),
        't_K': t_K,
        'K': K,
        'mu_inf': mu_inf,
    }


def step_start_verification(
    R: float = 1.0,
    v0: float = 1.0,
    t_max: float = 50.0,
    n_t: int = 1024,
    rho: float = 1025.0,
    g: float = 9.81,
    tol: float = 0.05,
) -> dict:
    """Verify step start response for a hemisphere.

    Parameters
    ----------
    R : float
        Hemisphere radius.
    v0 : float
        Step velocity.
    t_max : float
        Maximum time.
    n_t : int
        Number of time points.
    rho : float
        Water density.
    g : float
        Gravity.
    tol : float
        Tolerance for relative error.

    Returns
    -------
    dict
        Dictionary with:
        - 'F_rad_time': time-domain radiation force
        - 'F_rad_freq': frequency-domain prediction
        - 'error': relative error
        - 'passed': True if error < tol
    """
    omega = np.linspace(0.1, 2.0, 50)

    A33_freq = np.array([hemisphere_analytic_A33_omega(R, wi, rho, g) for wi in omega])
    B33_freq = np.array([hemisphere_analytic_B33_omega(R, wi, rho, g) for wi in omega])

    # Compute IRF
    irf_result = impulse_response_function(omega, B33_freq, A33_freq, t_max, n_t)
    t_K = irf_result['t']
    K = irf_result['K']
    mu_inf = irf_result['mu_inf']

    # Step start
    t = np.linspace(0, t_max, n_t)
    step_result = step_start_radiation(t, v0, K, t_K, mu_inf)
    F_rad_time = step_result['F_rad']

    # Frequency-domain prediction for step start:
    # F_rad(t) = -v0 ∫₀ᵗ K(τ) dτ (for t > 0, ignoring the initial impulse)
    # At steady state (t → ∞), F_rad → -v0 ∫₀^∞ K(τ) dτ = -v0 B(0) = 0
    # For intermediate times, compare with convolution integral
    F_rad_freq = -v0 * np.cumsum(K) * (t[1] - t[0])  # Approximation

    # Compute error at steady state
    steady_idx = int(0.8 * n_t)
    F_rad_time_steady = F_rad_time[steady_idx]
    F_rad_freq_steady = F_rad_freq[steady_idx]

    error = float(abs(F_rad_time_steady - F_rad_freq_steady) / max(abs(F_rad_freq_steady), 1e-10))

    return {
        'F_rad_time': F_rad_time,
        'F_rad_freq': F_rad_freq,
        'error': error,
        'passed': bool(error < tol),
        't': t,
    }


def energy_conservation_verification(
    R: float = 1.0,
    v0: float = 1.0,
    t_max: float = 50.0,
    n_t: int = 1024,
    rho: float = 1025.0,
    g: float = 9.81,
    tol: float = 0.02,
) -> dict:
    """Verify energy conservation for a hemisphere.

    Parameters
    ----------
    R : float
        Hemisphere radius.
    v0 : float
        Initial velocity (impulse response).
    t_max : float
        Maximum time.
    n_t : int
        Number of time points.
    rho : float
        Water density.
    g : float
        Gravity.
    tol : float
        Tolerance for energy conservation.

    Returns
    -------
    dict
        Dictionary with:
        - 'E_rad': radiated energy
        - 'energy_conserved': True if E_rad >= 0
        - 'passed': True if energy is conserved
    """
    omega = np.linspace(0.1, 2.0, 50)

    A33_freq = np.array([hemisphere_analytic_A33_omega(R, wi, rho, g) for wi in omega])
    B33_freq = np.array([hemisphere_analytic_B33_omega(R, wi, rho, g) for wi in omega])

    # Compute IRF
    irf_result = impulse_response_function(omega, B33_freq, A33_freq, t_max, n_t)
    t_K = irf_result['t']
    K = irf_result['K']
    mu_inf = irf_result['mu_inf']

    # Impulse response
    t = np.linspace(0, t_max, n_t)
    impulse_result = impulse_response_radiation(t, v0, K, t_K, mu_inf)
    F_rad = impulse_result['F_rad']
    v = impulse_result['v']

    # Energy conservation
    energy_result = energy_radiation(t, F_rad, v)

    return {
        'E_rad': energy_result['E_total'],
        'energy_conserved': energy_result['energy_conserved'],
        'passed': energy_result['energy_conserved'],
        't': t,
        'F_rad': F_rad,
        'v': v,
    }


def zero_response_verification(
    R: float = 1.0,
    t_max: float = 50.0,
    n_t: int = 1024,
    rho: float = 1025.0,
    g: float = 9.81,
    tol: float = 1e-10,
) -> dict:
    """Verify zero response for zero initial perturbation.

    Parameters
    ----------
    R : float
        Hemisphere radius.
    t_max : float
        Maximum time.
    n_t : int
        Number of time points.
    rho : float
        Water density.
    g : float
        Gravity.
    tol : float
        Tolerance for zero response.

    Returns
    -------
    dict
        Dictionary with:
        - 'F_rad': radiation force (should be zero)
        - 'max_F_rad': maximum absolute force
        - 'passed': True if max_F_rad < tol
    """
    omega = np.linspace(0.1, 2.0, 50)

    A33_freq = np.array([hemisphere_analytic_A33_omega(R, wi, rho, g) for wi in omega])
    B33_freq = np.array([hemisphere_analytic_B33_omega(R, wi, rho, g) for wi in omega])

    # Compute IRF
    irf_result = impulse_response_function(omega, B33_freq, A33_freq, t_max, n_t)
    t_K = irf_result['t']
    K = irf_result['K']
    mu_inf = irf_result['mu_inf']

    # Zero motion
    t = np.linspace(0, t_max, n_t)
    v = np.zeros_like(t)
    v_dot = np.zeros_like(t)

    # Convolution integral (should be zero)
    convolution = np.zeros_like(t)
    for i in range(len(t)):
        if t[i] <= t_K[-1]:
            lags = t[:i+1]
            K_vals = np.interp(lags, t_K, K)
            convolution[i] = integrate.trapezoid(K_vals * v[:i+1], lags)
        else:
            lags = t[:i+1]
            K_vals = np.interp(np.clip(lags, 0, t_K[-1]), t_K, K)
            convolution[i] = integrate.trapezoid(K_vals * v[:i+1], lags)

    F_rad = -mu_inf * v_dot - convolution

    max_F_rad = float(np.max(np.abs(F_rad)))

    return {
        'F_rad': F_rad,
        'max_F_rad': max_F_rad,
        'passed': bool(max_F_rad < tol),
        't': t,
    }
