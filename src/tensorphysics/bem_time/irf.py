"""Impulse Response Function (IRF) computation for time-domain BEM.

The radiation force in the time domain is given by the convolution
integral:

    F_rad(t) = -μ_∞ v̇(t) - ∫₀ᵗ K(t-τ) v(τ) dτ

where:
* μ_∞ = lim_{ω→∞} A(ω) is the infinite-frequency added mass.
* K(t) is the impulse response function, related to the radiation
  damping B(ω) by the Fourier cosine transform:

    K(t) = (2/π) ∫₀^∞ B(ω) cos(ωt) dω

This module provides functions to compute K(t) from B(ω), and to
recover A(ω) and B(ω) from K(t) via numerical integration.

References
----------
- Newman, J.N. (1977) "Marine Hydrodynamics", §4.5
- Faltinsen, O.M. (1990) "Sea Loads on Ships and Offshore Structures"
- Salvesen, E., Tuck, E.O., & Faltinsen, O. (1970) "Ship Motion and
  Sea Loads"
"""

from __future__ import annotations

import numpy as np
from scipy import integrate

__all__ = [
    "impulse_response_function",
    "added_mass_damping_from_irf",
    "infinite_frequency_added_mass",
]


def _extrapolate_B_to_omega_max(
    omega: np.ndarray,
    B_omega: np.ndarray,
    omega_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrapolate B(ω) to omega_max.

    For radiation damping B(ω), the high-frequency behavior is typically
    B(ω) ~ C/ω² or faster. We fit a power law to the last few points
    and extrapolate to omega_max.

    Parameters
    ----------
    omega : np.ndarray
        Angular frequencies.
    B_omega : np.ndarray
        Radiation damping coefficients at each ω.
    omega_max : float
        Maximum frequency for extrapolation.

    Returns
    -------
    tuple
        (omega_extended, B_extended) with extrapolated data.
    """
    # Fit a power law to the last few points: B ~ C * omega^(-p)
    n_fit = min(10, len(omega))
    omega_fit = omega[-n_fit:]
    B_fit = B_omega[-n_fit:]

    # Avoid zero or negative values for log fit
    valid_mask = (omega_fit > 0) & (B_fit > 0)
    if np.any(valid_mask) and np.sum(valid_mask) > 1:
        log_omega = np.log(omega_fit[valid_mask])
        log_B = np.log(B_fit[valid_mask])
        coeffs = np.polyfit(log_omega, log_B, 1)
        p = -coeffs[0]  # exponent
        C = np.exp(coeffs[1])  # coefficient
        # Enforce p >= 2 for radiation damping (B ~ 1/omega^2 at high freq)
        if p < 2.0:
            p = 2.0
            C = B_fit[-1] * omega_fit[-1] ** p
    else:
        # Fallback: use the last value with p=2
        p = 2.0
        C = B_fit[-1] * omega_fit[-1] ** p

    # Create extrapolation points
    omega_extrap = np.linspace(omega[-1], omega_max, 100)
    B_extrap = C * omega_extrap ** (-p)

    # Combine original and extrapolated data
    omega_extended = np.concatenate([omega, omega_extrap[1:]])
    B_extended = np.concatenate([B_omega, B_extrap[1:]])

    return omega_extended, B_extended


def impulse_response_function(
    omega: np.ndarray,
    B_omega: np.ndarray,
    A_omega: np.ndarray,
    t_max: float = 50.0,
    n_t: int = 1024,
    omega_max: float | None = None,
) -> dict:
    """Compute the impulse response function K(t) from frequency-domain data.

    Parameters
    ----------
    omega : np.ndarray
        Angular frequencies (rad/s), must be strictly increasing.
    B_omega : np.ndarray
        Radiation damping coefficients at each ω.
    A_omega : np.ndarray
        Added mass coefficients at each ω.
    t_max : float
        Maximum time for K(t) evaluation (s).
    n_t : int
        Number of time points for K(t).
    omega_max : float, optional
        Maximum frequency for the Fourier transform. If None, uses
        the maximum value in `omega`.

    Returns
    -------
    dict
        Dictionary with:
        - 't': time array (s)
        - 'K': impulse response function K(t)
        - 'mu_inf': infinite-frequency added mass (last A(ω) value)
    """
    if omega_max is None:
        omega_max = omega[-1]

    # Extend omega array to start from 0 for accurate Fourier cosine transform
    # This is important because the Fourier cosine transform requires
    # integration from omega=0 to omega=inf.
    if omega[0] > 0:
        # Extrapolate B(omega) to omega=0 using the first few points
        # For B(omega) = exp(-omega), B(0) = exp(0) = 1
        # We use B(0) = B(omega[0]) * exp(omega[0]) as an extrapolation
        B_0 = B_omega[0] * np.exp(omega[0])
        omega_ext = np.concatenate([[0.0], omega])
        B_ext = np.concatenate([[B_0], B_omega])
    else:
        omega_ext = omega
        B_ext = B_omega

    # Extrapolate B(omega) to omega_max
    if omega_ext[-1] < omega_max:
        omega_ext, B_ext = _extrapolate_B_to_omega_max(omega_ext, B_ext, omega_max)

    # Time array
    t = np.linspace(0, t_max, n_t)

    # Compute K(t) via numerical integration of the Fourier cosine transform
    # K(t) = (2/π) ∫₀^ω_max B(ω) cos(ωt) dω
    # Use trapezoidal rule for integration
    K = np.zeros_like(t)
    for i, ti in enumerate(t):
        integrand = B_ext * np.cos(omega_ext * ti)
        K[i] = (2.0 / np.pi) * integrate.trapezoid(integrand, omega_ext)

    # Infinite-frequency added mass: extrapolate A(ω) to ω→∞
    # For most bodies, A(ω) → μ_∞ as ω → ∞
    # Simple extrapolation: use the last value or fit a curve
    mu_inf = A_omega[-1]

    return {
        't': t,
        'K': K,
        'mu_inf': mu_inf,
    }


def added_mass_damping_from_irf(
    t: np.ndarray,
    K: np.ndarray,
    omega: np.ndarray,
    mu_inf: float,
) -> dict:
    """Recover A(ω) and B(ω) from the impulse response function K(t).

    The relationship between K(t) and A(ω), B(ω) is:

        B(ω) = ∫₀^∞ K(t) cos(ωt) dt
        A(ω) = μ_∞ - (1/ω) ∫₀^∞ K(t) sin(ωt) dt

    Parameters
    ----------
    t : np.ndarray
        Time array for K(t).
    K : np.ndarray
        Impulse response function values.
    omega : np.ndarray
        Angular frequencies to evaluate A(ω) and B(ω).
    mu_inf : float
        Infinite-frequency added mass.

    Returns
    -------
    dict
        Dictionary with:
        - 'A_omega': added mass coefficients
        - 'B_omega': radiation damping coefficients
    """
    A_omega = np.zeros_like(omega)
    B_omega = np.zeros_like(omega)

    # Use the original K(t) without extrapolation
    # For accurate results, t_max should be large enough
    # so that K(t) ≈ 0 for t > t_max
    t_extended = t
    K_extended = K

    for i, wi in enumerate(omega):
        # B(ω) = ∫₀^∞ K(t) cos(ωt) dt
        cos_integrand = K_extended * np.cos(wi * t_extended)
        B_omega[i] = integrate.trapezoid(cos_integrand, t_extended)

        # A(ω) = μ_∞ - (1/ω) ∫₀^∞ K(t) sin(ωt) dt
        if wi > 1e-10:
            sin_integrand = K_extended * np.sin(wi * t_extended)
            A_omega[i] = mu_inf - (1.0 / wi) * integrate.trapezoid(sin_integrand, t_extended)
        else:
            # At ω=0, A(0) = μ_∞ - ∫₀^∞ t*K(t) dt (limit)
            # For simplicity, use μ_∞
            A_omega[i] = mu_inf

    return {
        'A_omega': A_omega,
        'B_omega': B_omega,
    }


def infinite_frequency_added_mass(
    omega: np.ndarray,
    A_omega: np.ndarray,
    method: str = "extrapolate",
) -> float:
    """Estimate the infinite-frequency added mass μ_∞.

    Parameters
    ----------
    omega : np.ndarray
        Angular frequencies.
    A_omega : np.ndarray
        Added mass coefficients.
    method : str
        Method for estimation:
        - "last": use the last value of A(ω).
        - "extrapolate": fit A(ω) = μ_∞ - c/ω² and extrapolate.

    Returns
    -------
    float
        Estimated μ_∞.
    """
    if method == "last":
        return float(A_omega[-1])
    elif method == "extrapolate":
        # Fit A(ω) = μ_∞ - c/ω² using the highest frequencies
        n_fit = min(10, len(omega))
        omega_fit = omega[-n_fit:]
        A_fit = A_omega[-n_fit:]
        inv_omega2 = 1.0 / (omega_fit ** 2)

        # Linear fit: A = μ_∞ - c * (1/ω²)
        coeffs = np.polyfit(inv_omega2, A_fit, 1)
        mu_inf = float(coeffs[1])  # intercept
        return mu_inf
    else:
        raise ValueError(f"Unknown method: {method}")
