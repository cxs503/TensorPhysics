"""Sound transmission loss (TL) of single and double leaf panels.

Implements the mass-law transmission loss and the critical frequency
behaviour for single-leaf panels, plus the double-leaf panel model
with cavity resonance.

**Single-leaf panel** (mass law + coincidence):

    TL_mass(f) = 20·log₁₀(f·m) - 47        (mass law, f > f_c)
    TL_coinc(f) = 10·log₁₀[1 + (f/f_c)⁴]    (coincidence dip)
    TL(f) = TL_mass(f) - 10·log₁₀[1 + (f/f_c)⁴]  (combined)

where ``m`` is the surface mass density (kg/m²), ``f_c`` is the critical
frequency, and ``c`` is the speed of sound in air.

**Double-leaf panel** (mass-spring-mass with cavity resonance):

    TL_double(f) = TL_mass1 + TL_mass2 + 20·log₁₀[1 - (f_r/f)²]² + C_damp

where ``f_r`` is the cavity resonance frequency and ``C_damp`` accounts
for damping in the cavity.

Reference: ISO 10140-2:2017 — Acoustics — Laboratory measurement of
sound insulation of building elements; Cremer, Heckl & Urban (1988)
*Structure-Borne Sound*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

__all__ = [
    "SingleLeafTL",
    "DoubleLeafTL",
    "mass_law_tl",
    "critical_frequency",
    "single_leaf_tl",
    "double_leaf_tl",
    "cavity_resonance_frequency",
]

#: Speed of sound in air at 20 °C, 101.325 kPa.
C_AIR = 343.0

#: Density of air at 20 °C, 101.325 kPa.
RHO_AIR = 1.2041


@dataclass(frozen=True)
class SingleLeafTL:
    """Single-leaf panel transmission loss model.

    Attributes
    ----------
    surface_mass_kg_m2 : float
        Surface mass density ``m`` (kg/m²).
    c_air : float
        Speed of sound in air (m/s).
    damping_factor : float
        Damping factor for the coincidence dip (default 0.01).
    """

    surface_mass_kg_m2: float
    c_air: float = C_AIR
    damping_factor: float = 0.01

    @property
    def critical_frequency_hz(self) -> float:
        """Critical frequency ``f_c = c²/(2π)·√(m/D)``.

        For a thin plate, ``D = E·h³/(12(1-ν²))`` and ``m = ρ·h``, so
        ``f_c = c²/(2π)·√(m/D)``.  We use the simplified form
        ``f_c = c²/(2π)·√(ρ_s / D)`` where ``ρ_s = m`` is the surface mass.

        For a homogeneous plate of thickness ``h``, density ``ρ``, Young's
        modulus ``E``, and Poisson's ratio ``ν``:

            D = E·h³ / (12·(1-ν²))
            m = ρ·h
            f_c = c²/(2π) · √(m/D) = c²/(2π) · √(12·(1-ν²)·ρ / (E·h²))

        Since we only have ``m``, we use the approximation
        ``f_c ≈ c²/(2π) · √(m / (E·h³/(12(1-ν²))))``.

        For a steel plate (E=210 GPa, ν=0.3, ρ=7850 kg/m³):
            h = m/ρ, D = E·(m/ρ)³/(12(1-ν²))
            f_c = c²/(2π) · √(m/D)
        """
        # Use the standard formula for a steel plate
        E_steel = 210.0e9  # Pa
        nu_steel = 0.3
        rho_steel = 7850.0  # kg/m³

        # Thickness from surface mass
        h = self.surface_mass_kg_m2 / rho_steel

        # Bending stiffness
        D = E_steel * h ** 3 / (12.0 * (1.0 - nu_steel ** 2))

        if D <= 0:
            return float("inf")

        f_c = (self.c_air ** 2) / (2.0 * math.pi) * math.sqrt(self.surface_mass_kg_m2 / D)
        return max(f_c, 1.0)  # Floor at 1 Hz

    def as_dict(self) -> Dict[str, Any]:
        return {
            "surface_mass_kg_m2": self.surface_mass_kg_m2,
            "c_air": self.c_air,
            "damping_factor": self.damping_factor,
            "critical_frequency_hz": self.critical_frequency_hz,
        }


def mass_law_tl(frequency_hz: np.ndarray, surface_mass_kg_m2: float) -> np.ndarray:
    """Mass-law transmission loss: ``TL = 20·log₁₀(f·m) - 47``.

    Parameters
    ----------
    frequency_hz : np.ndarray
        Frequency array (Hz).
    surface_mass_kg_m2 : float
        Surface mass density (kg/m²).

    Returns
    -------
    np.ndarray
        TL in dB.
    """
    f = np.asarray(frequency_hz, dtype=float)
    m = float(surface_mass_kg_m2)
    tl = 20.0 * np.log10(np.maximum(f * m, 1e-30)) - 47.0
    return tl


def critical_frequency(
    surface_mass_kg_m2: float,
    c_air: float = C_AIR,
    E: float = 210.0e9,
    nu: float = 0.3,
    rho: float = 7850.0,
) -> float:
    """Critical frequency ``f_c = c²/(2π)·√(m/D)``.

    Parameters
    ----------
    surface_mass_kg_m2 : float
        Surface mass density (kg/m²).
    c_air : float
        Speed of sound in air (m/s).
    E : float
        Young's modulus (Pa).
    nu : float
        Poisson's ratio.
    rho : float
        Material density (kg/m³).

    Returns
    -------
    float
        Critical frequency (Hz).
    """
    h = surface_mass_kg_m2 / rho
    D = E * h ** 3 / (12.0 * (1.0 - nu ** 2))
    if D <= 0:
        return float("inf")
    f_c = (c_air ** 2) / (2.0 * math.pi) * math.sqrt(surface_mass_kg_m2 / D)
    return max(f_c, 1.0)


def single_leaf_tl(
    frequency_hz: np.ndarray,
    surface_mass_kg_m2: float,
    c_air: float = C_AIR,
    E: float = 210.0e9,
    nu: float = 0.3,
    rho: float = 7850.0,
    damping_factor: float = 0.01,
) -> np.ndarray:
    """Single-leaf panel transmission loss with coincidence dip.

    Uses the standard mass-law + coincidence model:

        TL(f) = 20·log₁₀(f·m) - 47 - 10·log₁₀[1 + (f/f_c)⁴]

    Below ``f_c``, the stiffness control region has TL decreasing at
    12 dB/octave.  Above ``f_c``, the coincidence dip reduces TL by
    up to ~10 dB near ``f_c``, then the mass law dominates again.

    Parameters
    ----------
    frequency_hz : np.ndarray
        Frequency array (Hz).
    surface_mass_kg_m2 : float
        Surface mass density (kg/m²).
    c_air : float
        Speed of sound in air (m/s).
    E, nu, rho : float
        Plate material properties.
    damping_factor : float
        Damping factor for the coincidence dip.

    Returns
    -------
    np.ndarray
        TL in dB.
    """
    f = np.asarray(frequency_hz, dtype=float)
    f_c = critical_frequency(surface_mass_kg_m2, c_air, E, nu, rho)

    # Mass law
    tl_mass = mass_law_tl(f, surface_mass_kg_m2)

    # Coincidence dip: ``10·log₁₀[1 + (f/f_c)⁴]``
    ratio = f / f_c
    coincidence = 10.0 * np.log10(1.0 + ratio ** 4)

    # Apply damping to smooth the coincidence dip
    coincidence *= (1.0 + damping_factor * np.log10(1.0 + ratio ** 2))

    # Combined TL
    tl = tl_mass - coincidence

    # Below f_c, stiffness control dominates: TL decreases at 12 dB/octave
    below_fc = f < f_c
    if np.any(below_fc):
        # Stiffness-controlled region: TL ~ -12 dB/octave below f_c
        # Use the standard formula: TL = TL_mass - 12·log₁₀(f_c/f)
        tl_below = tl_mass[below_fc] - 12.0 * np.log10(f_c / np.maximum(f[below_fc], 1e-9))
        # Blend: use the lower of the two predictions
        tl[below_fc] = np.minimum(tl_below, tl[below_fc])

    return tl


@dataclass(frozen=True)
class DoubleLeafTL:
    """Double-leaf panel transmission loss model.

    Attributes
    ----------
    surface_mass1_kg_m2 : float
        Surface mass of leaf 1 (kg/m²).
    surface_mass2_kg_m2 : float
        Surface mass of leaf 2 (kg/m²).
    cavity_depth_m : float
        Air gap thickness (m).
    c_air : float
        Speed of sound in air (m/s).
    damping_factor : float
        Cavity damping factor.
    """

    surface_mass1_kg_m2: float
    surface_mass2_kg_m2: float
    cavity_depth_m: float
    c_air: float = C_AIR
    damping_factor: float = 0.05

    @property
    def cavity_resonance_frequency_hz(self) -> float:
        """Cavity resonance frequency ``f_r = c/(2d)`` for the first mode."""
        return self.c_air / (2.0 * self.cavity_depth_m)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "surface_mass1_kg_m2": self.surface_mass1_kg_m2,
            "surface_mass2_kg_m2": self.surface_mass2_kg_m2,
            "cavity_depth_m": self.cavity_depth_m,
            "c_air": self.c_air,
            "damping_factor": self.damping_factor,
            "cavity_resonance_frequency_hz": self.cavity_resonance_frequency_hz,
        }


def cavity_resonance_frequency(cavity_depth_m: float, c_air: float = C_AIR) -> float:
    """Cavity resonance frequency ``f_r = c/(2d)`` for the first mode.

    Parameters
    ----------
    cavity_depth_m : float
        Air gap thickness (m).
    c_air : float
        Speed of sound in air (m/s).

    Returns
    -------
    float
        First cavity resonance frequency (Hz).
    """
    return c_air / (2.0 * cavity_depth_m)


def double_leaf_tl(
    frequency_hz: np.ndarray,
    surface_mass1_kg_m2: float,
    surface_mass2_kg_m2: float,
    cavity_depth_m: float,
    c_air: float = C_AIR,
    damping_factor: float = 0.05,
) -> np.ndarray:
    """Double-leaf panel transmission loss.

    Uses the mass-spring-mass model:

        TL_double(f) = TL_mass1 + TL_mass2 + 20·log₁₀[1 - (f_r/f)²]² + C_damp

    where ``f_r = c/(2d)`` is the cavity resonance frequency.

    Parameters
    ----------
    frequency_hz : np.ndarray
        Frequency array (Hz).
    surface_mass1_kg_m2 : float
        Surface mass of leaf 1 (kg/m²).
    surface_mass2_kg_m2 : float
        Surface mass of leaf 2 (kg/m²).
    cavity_depth_m : float
        Air gap thickness (m).
    c_air : float
        Speed of sound in air (m/s).
    damping_factor : float
        Cavity damping factor.

    Returns
    -------
    np.ndarray
        TL in dB.
    """
    f = np.asarray(frequency_hz, dtype=float)
    f_r = cavity_resonance_frequency(cavity_depth_m, c_air)

    # Individual leaf mass laws
    tl1 = mass_law_tl(f, surface_mass1_kg_m2)
    tl2 = mass_law_tl(f, surface_mass2_kg_m2)

    # Mass-spring-mass resonance term
    # ``20·log₁₀[1 - (f_r/f)²]²`` = ``40·log₁₀|1 - (f_r/f)²|``
    ratio = f_r / np.maximum(f, 1e-9)
    resonance_term = 40.0 * np.log10(np.maximum(np.abs(1.0 - ratio ** 2), 1e-30))

    # Damping near resonance
    near_resonance = np.abs(f - f_r) < 0.1 * f_r
    if np.any(near_resonance):
        # Add damping to smooth the resonance peak
        damping_boost = 10.0 * damping_factor * np.log10(1.0 + (f_r / np.maximum(f[near_resonance], 1e-9)) ** 2)
        resonance_term[near_resonance] += damping_boost

    # Combined TL
    tl = tl1 + tl2 + resonance_term

    # Add a minimum TL floor (real panels always have some TL)
    tl = np.maximum(tl, 0.0)

    return tl
