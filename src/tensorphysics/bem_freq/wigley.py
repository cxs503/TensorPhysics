"""Wigley III hull wave-making resistance computation.

The Wigley III hull is a standard mathematical hull form used for
validation of ship hydrodynamics codes. Its geometry is defined by:

    y(x, z) = B/2 · [1 - (2x/L)²] · [1 + 0.2(2x/L)²] · [1 - (z/T)²]

where:
- L = length
- B = beam
- T = draught
- x ∈ [-L/2, L/2] (longitudinal)
- z ∈ [-T, 0] (vertical, z=0 at waterline)

The block coefficient is Cb = 0.4444...

The wave-making resistance coefficient C_W is computed from Michell's
thin-ship theory using numerical integration.

References
----------
- Wigley, W.C.S. (1933) "The standard series of models of single-screw ships"
- Michell, J.H. (1898) "The wave resistance of a ship"
- Newman, J.N. (1977) "Marine Hydrodynamics", §5.2
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Dict
from scipy import integrate

from .green_function import RHO_WATER, GRAVITY

__all__ = [
    "wigley_iii_geometry",
    "wigley_iii_wave_resistance",
    "wigley_iii_Cw_vs_fr",
    "wigley_iii_cross_section",
    "michell_integral",
]

# Nakos (1990) experimental data for Wigley III (L/B=6, B/T=1.6)
# C_W × 1000 values
NAKOS_DATA = {
    0.25: 0.52,
    0.30: 1.15,
    0.35: 1.85,
}


def wigley_iii_y(x: np.ndarray, z: np.ndarray, L: float = 3.0, B: float = 0.5,
                 T: float = 0.3125) -> np.ndarray:
    """Wigley III hull half-breadth at given (x, z)."""
    x_norm = 2.0 * x / L
    z_norm = z / T
    y = (B / 2.0) * (1 - x_norm ** 2) * (1 + 0.2 * x_norm ** 2) * (1 - z_norm ** 2)
    return np.maximum(y, 0.0)


def wigley_iii_cross_section(x: np.ndarray, L: float = 3.0, B: float = 0.5,
                             T: float = 0.3125) -> np.ndarray:
    """Cross-sectional area S(x) of Wigley III hull.

    S(x) = 2 ∫_{-T}^0 y(x,z) dz = (B·T/3) · [1 - (2x/L)²] · [1 + 0.2(2x/L)²]
    """
    x_norm = 2.0 * x / L
    S = (B * T / 3.0) * (1 - x_norm ** 2) * (1 + 0.2 * x_norm ** 2)
    return np.maximum(S, 0.0)


def _michell_A_lambda(lam: float, L: float = 3.0, B: float = 0.5,
                      T: float = 0.3125) -> complex:
    """Fourier transform of cross-sectional area A(λ).

    A(λ) = ∫_{-L/2}^{L/2} S(x) e^{iλx} dx

    For Wigley hull:
    S(x) = (B·T/3) · [1 - (2x/L)²] · [1 + 0.2(2x/L)²]
         = (B·T/3) · [1 - 0.8(2x/L)² + 0.2(2x/L)⁴]

    The Fourier transform can be computed analytically:
    A(λ) = (B·T/3) · ∫_{-L/2}^{L/2} [1 - 0.8(2x/L)² + 0.2(2x/L)⁴] e^{iλx} dx
    """
    # Analytical Fourier transform of Wigley cross-section
    # ∫_{-a}^{a} (1 - (x/a)²) e^{ikx} dx = 4a · (sin(ka) - ka·cos(ka)) / (ka)³
    # ∫_{-a}^{a} (1 - (x/a)²)² e^{ikx} dx = 8a · (3sin(ka) - 3ka·cos(ka) - (ka)²·sin(ka)) / (ka)⁵
    
    a = L / 2.0
    ka = lam * a
    
    if abs(ka) < 1e-10:
        # Limit as ka → 0
        # ∫_{-a}^{a} 1 dx = 2a
        # ∫_{-a}^{a} (x/a)² dx = 2a/3
        # ∫_{-a}^{a} (x/a)⁴ dx = 2a/5
        S0 = B * T / 3.0
        integral = S0 * (2 * a - 0.8 * 2 * a / 3.0 + 0.2 * 2 * a / 5.0)
        return integral + 0j
    
    # Fourier transform terms
    # Term 1: ∫_{-a}^{a} 1 · e^{ikx} dx = 2 · sin(ka) / ka
    term1 = 2.0 * np.sin(ka) / ka
    
    # Term 2: ∫_{-a}^{a} (x/a)² · e^{ikx} dx = 2 · (3·sin(ka) - 3·ka·cos(ka) - (ka)²·sin(ka)) / (ka)³
    term2 = 2.0 * (3.0 * np.sin(ka) - 3.0 * ka * np.cos(ka) - ka ** 2 * np.sin(ka)) / (ka ** 3)
    
    # Term 3: ∫_{-a}^{a} (x/a)⁴ · e^{ikx} dx = 2 · (15·sin(ka) - 15·ka·cos(ka) - (9·(ka)² - (ka)⁴)·sin(ka)) / (ka)⁵
    term3 = 2.0 * (15.0 * np.sin(ka) - 15.0 * ka * np.cos(ka) - (9.0 * ka ** 2 - ka ** 4) * np.sin(ka)) / (ka ** 5)
    
    S0 = B * T / 3.0
    A = S0 * (term1 - 0.8 * term2 + 0.2 * term3)
    
    return A


def michell_integral(Fr: float, L: float = 3.0, B: float = 0.5,
                     T: float = 0.3125, rho: float = RHO_WATER,
                     g: float = GRAVITY) -> float:
    """Compute wave-making resistance using Michell's thin-ship theory.

    R_W = (ρ·g·B²/π) ∫₀^∞ [λ³/(1+λ²)²] · |A(λ)|² dλ

    where λ = K·tan²(θ/2) is the integration variable, K = g/U².

    Parameters
    ----------
    Fr : float
        Froude number.
    L : float
        Hull length.
    B : float
        Hull beam.
    T : float
        Hull draught.
    rho : float
        Water density.
    g : float
        Gravity.

    Returns
    -------
    float
        Wave-making resistance R_W (N).
    """
    U = Fr * np.sqrt(g * L)
    K = g / (U ** 2)  # K = 1/(Fr²·L)

    def integrand(lam):
        A = _michell_A_lambda(lam, L, B, T)
        return (lam ** 3 / (1 + lam ** 2) ** 2) * np.abs(A) ** 2

    # Integrate from 0 to infinity
    # Use substitution to handle infinite domain
    # ∫₀^∞ f(λ) dλ = ∫₀^1 f(t/(1-t)) / (1-t)² dt
    def integrand_transformed(t):
        if t < 1e-15 or t > 1 - 1e-15:
            return 0.0
        lam = t / (1 - t)
        return integrand(lam) / ((1 - t) ** 2)

    result, _ = integrate.quad(integrand_transformed, 0, 1, limit=200)

    R_W = (rho * g * B ** 2 / np.pi) * result
    return R_W


def wigley_iii_wave_resistance(Fr: float, L: float = 3.0, B: float = 0.5,
                               T: float = 0.3125, rho: float = RHO_WATER,
                               g: float = GRAVITY) -> dict:
    """Compute wave-making resistance for Wigley III hull.

    Parameters
    ----------
    Fr : float
        Froude number.
    L : float
        Hull length.
    B : float
        Hull beam.
    T : float
        Hull draught.
    rho : float
        Water density.
    g : float
        Gravity.

    Returns
    -------
    dict
        Dictionary with:
        - 'C_W': wave-making resistance coefficient
        - 'R_W': wave-making resistance (N)
        - 'C_W_exp': experimental value from Nakos (1990) if available
        - 'relative_error': |C_W - C_W_exp| / C_W_exp
        - 'Fr': Froude number
    """
    R_W = michell_integral(Fr, L, B, T, rho, g)

    # C_W = R_W / (0.5 · ρ · U² · L · T)
    U = Fr * np.sqrt(g * L)
    S_ref = L * T
    C_W = R_W / (0.5 * rho * U ** 2 * S_ref)

    C_W_exp = NAKOS_DATA.get(Fr, None)

    result = {
        'C_W': C_W,
        'R_W': R_W,
        'Fr': Fr,
        'L': L,
        'B': B,
        'T': T,
    }

    if C_W_exp is not None:
        result['C_W_exp'] = C_W_exp
        result['relative_error'] = abs(C_W - C_W_exp) / C_W_exp
    else:
        result['C_W_exp'] = None
        result['relative_error'] = None

    return result


def wigley_iii_geometry(L: float = 3.0, B: float = 0.5, T: float = 0.3125,
                        nx: int = 30, nz: int = 15) -> dict:
    """Generate a panel mesh for the Wigley III hull."""
    x_edges = np.linspace(-L / 2, L / 2, nx + 1)
    z_edges = np.linspace(-T, 0, nz + 1)

    centroids_x, centroids_y, centroids_z = [], [], []
    normals_x, normals_y, normals_z = [], [], []
    areas = []

    for i in range(nx):
        x1, x2 = x_edges[i], x_edges[i + 1]
        x_c = 0.5 * (x1 + x2)
        dx = x2 - x1

        for j in range(nz):
            z1, z2 = z_edges[j], z_edges[j + 1]
            z_c = 0.5 * (z1 + z2)
            dz = z2 - z1

            y11 = wigley_iii_y(np.array([x1]), np.array([z1]), L, B, T)[0]
            y12 = wigley_iii_y(np.array([x1]), np.array([z2]), L, B, T)[0]
            y21 = wigley_iii_y(np.array([x2]), np.array([z1]), L, B, T)[0]
            y22 = wigley_iii_y(np.array([x2]), np.array([z2]), L, B, T)[0]

            y_c = 0.25 * (y11 + y12 + y21 + y22)

            dy_dx = (y21 + y22 - y11 - y12) / (2 * dx) if dx > 0 else 0
            dy_dz = (y12 + y22 - y11 - y21) / (2 * dz) if dz > 0 else 0

            norm = np.sqrt(dy_dx ** 2 + 1 + dy_dz ** 2)
            nx_val = -dy_dx / norm
            ny_val = 1.0 / norm
            nz_val = -dy_dz / norm

            area = dx * dz * np.sqrt(1 + dy_dx ** 2 + dy_dz ** 2)

            centroids_x.append(x_c)
            centroids_y.append(y_c)
            centroids_z.append(z_c)
            normals_x.append(nx_val)
            normals_y.append(ny_val)
            normals_z.append(nz_val)
            areas.append(area)

    return {
        'x': np.array(centroids_x),
        'y': np.array(centroids_y),
        'z': np.array(centroids_z),
        'nx': np.array(normals_x),
        'ny': np.array(normals_y),
        'nz': np.array(normals_z),
        'area': np.array(areas),
        'n_panels': len(areas),
        'L': L,
        'B': B,
        'T': T,
    }


def wigley_iii_Cw_vs_fr(Fr_values: list = None, L: float = 3.0, B: float = 0.5,
                        T: float = 0.3125) -> list:
    """Compute C_W for multiple Froude numbers."""
    if Fr_values is None:
        Fr_values = [0.25, 0.30, 0.35]

    results = []
    for Fr in Fr_values:
        results.append(wigley_iii_wave_resistance(Fr, L, B, T))

    return results
