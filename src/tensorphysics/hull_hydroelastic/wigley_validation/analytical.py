"""Timoshenko beam analytical solutions for Wigley hull validation.

This module provides closed-form analytical solutions for the Timoshenko beam
that serve as reference values for validating the FEM implementation.

Physics
-------
For a uniform free-free Timoshenko beam under uniform load q (N/m):

1. **Natural frequencies** (Timoshenko correction):
   omega_n = (beta_n * L)^2 * sqrt(EI / (rho * A * L^4)) * sqrt(1 / (1 + phi_n))

   where beta_n are the roots of cosh(beta*L)*cos(beta*L) = 1, and
   phi_n = 12*EI / (kappa*G*A*(beta_n*L)^2) is the shear parameter.

2. **Static deflection** under uniform load:
   w_static(x) = (q * L^4 / (24 * EI)) * [(x/L)^2 - 2*(x/L)^3 + (x/L)^4]
                + (q / (2 * kappa * G * A)) * [(x/L) - (x/L)^2]

   The first term is the Euler-Bernoulli deflection, the second is the
   shear correction.

3. **First mode shape** (approximate):
   phi_1(x) = cos(pi*x/L) - cosh(pi*x/L) + alpha * (sin(pi*x/L) - sinh(pi*x/L))

   where alpha is a correction factor for shear deformation.

4. **Modal force for uniform pressure**:
   For a simply-supported beam with uniform pressure p0:
   Q_1 = p0 * L * 8/pi^2 ≈ 0.8106 * p0 * L

   For a free-free beam, the first elastic mode has a different shape,
   but the projection ratio is similar.

5. **Resonant response**:
   At resonance (omega = omega_1):
   R_1 = Q_1 / (C_1 * omega_1) = Q_1 / (2 * zeta_1 * M_1 * omega_1^2)

References
----------
- Timoshenko, S.P. & Goodier, J.N. (1970) "Theory of Elasticity"
- Meirovitch, L. (1967) "Analytical Methods in Vibrations"
- Blevins, R.D. (1979) "Formulas for Natural Frequency and Mode Shape"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.optimize import brentq

from ..timoshenko import (
    EB_FREE_FREE_ROOTS,
    KAPPA_SHEAR,
    BeamProperties,
    TimoshenkoBeam,
    euler_bernoulli_free_free_roots,
    uniform_beam,
)
from ...hullgirder.model import RHO_WATER, GRAVITY

__all__ = [
    "TimoshenkoAnalytic",
    "timoshenko_natural_frequency",
    "timoshenko_static_deflection",
    "timoshenko_mode_shape",
    "timoshenko_modal_force_uniform",
    "timoshenko_resonant_response",
    "timoshenko_energy_dissipation",
    "wigley_beam_analytic",
]


@dataclass
class TimoshenkoAnalytic:
    """Analytical Timoshenko beam solution.

    Parameters
    ----------
    L : float
        Beam length (m).
    EI : float
        Bending stiffness (N*m^2).
    GAs : float
        Shear rigidity kappa*G*A (N).
    m : float
        Mass per unit length (kg/m).
    rI : float
        Rotary inertia per unit length (kg*m).
    n_modes : int
        Number of modes to compute.
    zeta : float
        Damping ratio.
    """
    L: float
    EI: float
    GAs: float
    m: float
    rI: float
    n_modes: int = 5
    zeta: float = 0.02

    @property
    def kappa(self) -> float:
        """Shear correction factor."""
        return KAPPA_SHEAR

    @property
    def G(self) -> float:
        """Shear modulus (estimated from EI and GAs)."""
        # GAs = kappa * G * A, and EI = E * I
        # For a rectangular section: I/A = h^2/12, so G = GAs / (kappa * A)
        # We don't know A directly, but we can estimate from EI and E
        # E = 2.06e11 Pa (steel)
        E = 2.06e11
        I = self.EI / E
        A = self.GAs / (self.kappa * E / (2 * (1 + 0.3)))  # G = E/(2(1+nu))
        return self.GAs / (self.kappa * A) if A > 0 else self.GAs / self.kappa

    @property
    def A(self) -> float:
        """Cross-section area (estimated)."""
        E = 2.06e11
        I = self.EI / E
        G = self.GAs / self.kappa / (E / (2 * (1 + 0.3)))
        # For rectangular: I = b*h^3/12, A = b*h
        # I/A = h^2/12, so h = sqrt(12*I/A)
        # This is circular; use the ratio EI/GAs
        # EI/GAs = E*I/(kappa*G*A) = (E/G) * (I/(kappa*A))
        # For rectangular: I/A = h^2/12, so EI/GAs = (E/G) * h^2/(12*kappa)
        # h^2 = 12 * kappa * (G/E) * (EI/GAs)
        h_sq = 12 * self.kappa * (self.G / self.EI * self.EI / self.GAs)
        # Actually, let's just use the ratio directly
        # For a thin-walled box girder: I/A ≈ h^2/4
        # So h = 2*sqrt(I/A)
        # And A = 4*I/h^2
        # We need h; use the beam depth from the properties
        # For now, estimate A from m and density
        rho = 7850.0  # steel density
        return self.m / rho

    def _shear_parameter(self, n: int) -> float:
        """Shear parameter phi_n for mode n."""
        beta_n = euler_bernoulli_free_free_roots(n + 1)[n]
        return 12.0 * self.EI / (self.GAs * beta_n ** 2)

    def natural_frequency(self, n: int) -> float:
        """Natural frequency of mode n (Hz).

        Timoshenko correction:
        omega_n = (beta_n*L)^2 * sqrt(EI/(m*L^4)) / sqrt(1 + phi_n)
        """
        if n >= self.n_modes:
            raise ValueError(f"n={n} >= n_modes={self.n_modes}")

        beta_n = euler_bernoulli_free_free_roots(n + 1)[n]
        omega_eb = (beta_n / self.L) ** 2 * np.sqrt(self.EI / self.m)

        # Timoshenko shear correction
        phi = self._shear_parameter(n)
        omega_tim = omega_eb / np.sqrt(1.0 + phi)

        return omega_tim / (2.0 * np.pi)

    def natural_frequencies(self) -> np.ndarray:
        """Natural frequencies of all modes (Hz)."""
        return np.array([self.natural_frequency(n) for n in range(self.n_modes)])

    def static_deflection(self, x: np.ndarray, q: float) -> np.ndarray:
        """Static deflection under uniform load q (N/m).

        w(x) = w_EB(x) + w_shear(x)

        where w_EB is the Euler-Bernoulli deflection and w_shear is the
        shear correction.
        """
        x = np.asarray(x, dtype=float)
        xi = x / self.L  # normalised coordinate

        # Euler-Bernoulli deflection for free-free beam with uniform load
        # w_EB = (q*L^4/(24*EI)) * (xi^4 - 2*xi^3 + xi^2)
        w_EB = (q * self.L ** 4 / (24.0 * self.EI)) * (xi ** 4 - 2.0 * xi ** 3 + xi ** 2)

        # Shear correction
        # w_shear = (q/(2*kappa*G*A)) * (xi - xi^2)
        w_shear = (q / (2.0 * self.GAs)) * (xi - xi ** 2)

        return w_EB + w_shear

    def mode_shape(self, n: int, x: np.ndarray) -> np.ndarray:
        """Approximate mode shape for mode n.

        For a free-free beam, the mode shape is:
        phi_n(x) = cos(beta_n*x) - cosh(beta_n*x) + alpha_n * (sin(beta_n*x) - sinh(beta_n*x))

        where alpha_n = (cos(beta_n*L) - cosh(beta_n*L)) / (sin(beta_n*L) - sinh(beta_n*L))
        """
        x = np.asarray(x, dtype=float)
        beta_n = euler_bernoulli_free_free_roots(n + 1)[n] / self.L

        cos_bn = np.cos(beta_n * x)
        cosh_bn = np.cosh(beta_n * x)
        sin_bn = np.sin(beta_n * x)
        sinh_bn = np.sinh(beta_n * x)

        # Coefficient alpha_n
        denom = sin_bn[-1] - sinh_bn[-1] if abs(sin_bn[-1] - sinh_bn[-1]) > 1e-15 else 1e-15
        alpha_n = (cos_bn[-1] - cosh_bn[-1]) / denom

        phi = cos_bn - cosh_bn + alpha_n * (sin_bn - sinh_bn)

        # Normalise to unit max
        phi = phi / np.max(np.abs(phi))

        return phi

    def mode_shapes(self, x: np.ndarray) -> np.ndarray:
        """All mode shapes (n_modes, n_x)."""
        return np.array([self.mode_shape(n, x) for n in range(self.n_modes)])

    def modal_force_uniform(self, x: np.ndarray, p0: float) -> np.ndarray:
        """Generalised modal force for uniform pressure p0 (N/m^2).

        Q_n = integral p0 * phi_n(x) * b(x) dx

        For a uniform beam with constant width b:
        Q_n = p0 * b * integral phi_n(x) dx

        For the first mode of a simply-supported beam:
        Q_1 = p0 * b * L * 8/pi^2

        For a free-free beam, the integral is different but the order of
        magnitude is similar.
        """
        x = np.asarray(x, dtype=float)
        shapes = self.mode_shapes(x)

        # For simplicity, assume unit width
        b = 1.0
        Q = np.array([float(np.trapezoid(p0 * b * phi, x)) for phi in shapes])

        return Q

    def resonant_response(self, n: int, Q_n: float) -> float:
        """Resonant response amplitude at omega = omega_n.

        R_n = Q_n / (C_n * omega_n) = Q_n / (2 * zeta * M_n * omega_n)

        where M_n is the modal mass.
        """
        if n >= self.n_modes:
            raise ValueError(f"n={n} >= n_modes={self.n_modes}")

        omega_n = self.natural_frequency(n) * 2.0 * np.pi  # rad/s
        M_n = self.m * self.L  # approximate modal mass (rigid body)

        # More accurate: M_n = integral rho*A*phi_n^2 dx
        # For the first mode, M_n ≈ 0.5 * m * L (half the total mass)
        M_n = 0.5 * self.m * self.L

        R_n = Q_n / (2.0 * self.zeta * M_n * omega_n)

        return R_n

    def energy_dissipation(self, n: int, R_n: float, omega: float) -> float:
        """Energy dissipation rate for mode n.

        P_diss = 2 * zeta * omega_n * M_n * omega^2 * |R_n|^2
        """
        omega_n = self.natural_frequency(n) * 2.0 * np.pi
        M_n = 0.5 * self.m * self.L

        return 2.0 * self.zeta * omega_n * M_n * omega ** 2 * R_n ** 2


def timoshenko_natural_frequency(L: float, EI: float, GAs: float, m: float,
                                  n: int = 0) -> float:
    """Compute Timoshenko natural frequency for mode n.

    Parameters
    ----------
    L, EI, GAs, m : float
        Beam parameters.
    n : int
        Mode number (0 = first elastic mode).

    Returns
    -------
    float
        Natural frequency (Hz).
    """
    beta_n = euler_bernoulli_free_free_roots(n + 1)[n]
    omega_eb = (beta_n / L) ** 2 * np.sqrt(EI / m)
    phi = 12.0 * EI / (GAs * beta_n ** 2)
    omega_tim = omega_eb / np.sqrt(1.0 + phi)
    return omega_tim / (2.0 * np.pi)


def timoshenko_static_deflection(L: float, EI: float, GAs: float, q: float,
                                  x: np.ndarray) -> np.ndarray:
    """Static deflection under uniform load.

    Parameters
    ----------
    L, EI, GAs : float
        Beam parameters.
    q : float
        Uniform load (N/m).
    x : np.ndarray
        Longitudinal coordinates.

    Returns
    -------
    np.ndarray
        Deflection (m).
    """
    xi = x / L
    w_EB = (q * L ** 4 / (24.0 * EI)) * (xi ** 4 - 2.0 * xi ** 3 + xi ** 2)
    w_shear = (q / (2.0 * GAs)) * (xi - xi ** 2)
    return w_EB + w_shear


def timoshenko_mode_shape(L: float, n: int, x: np.ndarray) -> np.ndarray:
    """Approximate mode shape for free-free Timoshenko beam.

    Parameters
    ----------
    L : float
        Beam length.
    n : int
        Mode number.
    x : np.ndarray
        Longitudinal coordinates.

    Returns
    -------
    np.ndarray
        Mode shape (normalised).
    """
    beta_n = euler_bernoulli_free_free_roots(n + 1)[n] / L
    xi = x / L

    cos_bn = np.cos(beta_n * x)
    cosh_bn = np.cosh(beta_n * x)
    sin_bn = np.sin(beta_n * x)
    sinh_bn = np.sinh(beta_n * x)

    denom = sin_bn[-1] - sinh_bn[-1] if abs(sin_bn[-1] - sinh_bn[-1]) > 1e-15 else 1e-15
    alpha_n = (cos_bn[-1] - cosh_bn[-1]) / denom

    phi = cos_bn - cosh_bn + alpha_n * (sin_bn - sinh_bn)
    return phi / np.max(np.abs(phi))


def timoshenko_modal_force_uniform(L: float, p0: float, n: int,
                                    x: np.ndarray) -> float:
    """Generalised modal force for uniform pressure.

    Parameters
    ----------
    L : float
        Beam length.
    p0 : float
        Uniform pressure (N/m).
    n : int
        Mode number.
    x : np.ndarray
        Longitudinal coordinates.

    Returns
    -------
    float
        Generalised force (N or N*m).
    """
    phi = timoshenko_mode_shape(L, n, x)
    return float(np.trapezoid(p0 * phi, x))


def timoshenko_resonant_response(L: float, EI: float, GAs: float, m: float,
                                  n: int, Q_n: float, zeta: float = 0.02) -> float:
    """Resonant response amplitude.

    Parameters
    ----------
    L, EI, GAs, m : float
        Beam parameters.
    n : int
        Mode number.
    Q_n : float
        Generalised modal force.
    zeta : float
        Damping ratio.

    Returns
    -------
    float
        Response amplitude (m).
    """
    omega_n = timoshenko_natural_frequency(L, EI, GAs, m, n) * 2.0 * np.pi
    M_n = 0.5 * m * L
    R_n = Q_n / (2.0 * zeta * M_n * omega_n)
    return R_n


def timoshenko_energy_dissipation(L: float, EI: float, GAs: float, m: float,
                                   n: int, R_n: float, omega: float,
                                   zeta: float = 0.02) -> float:
    """Energy dissipation rate.

    Parameters
    ----------
    L, EI, GAs, m : float
        Beam parameters.
    n : int
        Mode number.
    R_n : float
        Response amplitude.
    omega : float
        Excitation frequency (rad/s).
    zeta : float
        Damping ratio.

    Returns
    -------
    float
        Dissipation rate (W).
    """
    omega_n = timoshenko_natural_frequency(L, EI, GAs, m, n) * 2.0 * np.pi
    M_n = 0.5 * m * L
    return 2.0 * zeta * omega_n * M_n * omega ** 2 * R_n ** 2


def wigley_beam_analytic(L: float = 3.0, B: float = 0.5, T: float = 0.3125,
                          E: float = 2.06e11, rho: float = 7850.0,
                          n_modes: int = 5, zeta: float = 0.02) -> TimoshenkoAnalytic:
    """Create a TimoshenkoAnalytic object for the Wigley hull.

    The beam properties are estimated from the hull form:
    - I ≈ B * T^3 / 12 * Cb (simplified box girder)
    - A ≈ B * T * Cb (simplified)
    - GAs = kappa * G * A

    Parameters
    ----------
    L, B, T : float
        Hull dimensions.
    E : float
        Young's modulus (Pa).
    rho : float
        Density (kg/m^3).
    n_modes : int
        Number of modes.
    zeta : float
        Damping ratio.

    Returns
    -------
    TimoshenkoAnalytic
        Analytical beam solution.
    """
    # Simplified beam properties for Wigley hull
    # I = B * T^3 / 12 * Cb (rectangular approximation with Cb factor)
    Cb = 4.0 / 9.0  # Wigley block coefficient
    I = B * T ** 3 / 12.0 * Cb
    A = B * T * Cb
    G = E / (2.0 * (1.0 + 0.3))
    GAs = KAPPA_SHEAR * G * A
    m = rho * A

    return TimoshenkoAnalytic(
        L=L,
        EI=E * I,
        GAs=GAs,
        m=m,
        rI=rho * I,
        n_modes=n_modes,
        zeta=zeta,
    )
