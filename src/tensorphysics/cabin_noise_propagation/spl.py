"""Sound pressure level (SPL) computation for cabin noise.

Computes the sound pressure level in a cabin from:

1. **SEA energy** — using the SEA energy balance to get the acoustic
   energy in the cabin, then converting to SPL.
2. **Direct transmission** — using the transmission loss and incident
   sound power to compute the transmitted sound power and SPL.
3. **Modal summation** — for low frequencies, using room mode summation
   to compute the SPL from the panel vibration velocity.

Reference: ISO 3740:2010 — Acoustics — Determination of sound power levels
and sound energy levels of noise sources using sound pressure;
Beranek (1993) *Noise and Vibration Control*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .sea import SeaSubsystem, SeaSystem, energy_from_spl, spl_from_energy, P_REF_PA, C_AIR, RHO_AIR
from .transmission_loss import single_leaf_tl, double_leaf_tl, mass_law_tl

__all__ = [
    "SPL_COMPUTER",
    "spl_from_sea_energy",
    "spl_from_transmitted_power",
    "spl_from_panel_velocity",
    "room_mode_spl",
    "sound_power_level",
    "sound_pressure_level",
]


@dataclass(frozen=True)
class SPLComputer:
    """SPL computation engine for cabin noise.

    Attributes
    ----------
    room_volume_m3 : float
        Cabin volume (m³).
    room_dimensions : tuple of float
        Room dimensions (Lx, Ly, Lz) in meters.
    c_air : float
        Speed of sound in air (m/s).
    rho_air : float
        Density of air (kg/m³).
    p_ref_pa : float
        Reference sound pressure (Pa).
    background_spl_db : float
        Background noise level (dB re 20 μPa).
    """

    room_volume_m3: float
    room_dimensions: Tuple[float, float, float] = (5.0, 3.0, 2.5)
    c_air: float = C_AIR
    rho_air: float = RHO_AIR
    p_ref_pa: float = P_REF_PA
    background_spl_db: float = 30.0  # Typical quiet cabin background

    @property
    def room_area_m2(self) -> float:
        """Total room surface area (m²)."""
        Lx, Ly, Lz = self.room_dimensions
        return 2.0 * (Lx * Ly + Ly * Lz + Lz * Lx)

    @property
    def modal_density_hz(self) -> float:
        """Modal density (modes/Hz) at high frequencies (Cremer's formula)."""
        Lx, Ly, Lz = self.room_dimensions
        vol = self.room_volume_m3
        # Cremer's high-frequency modal density
        return 4.0 * math.pi * vol * (self.c_air ** (-3)) / 6.0 + \
               math.pi * self.room_area_m2 / (4.0 * self.c_air ** 2) + \
               Lx + Ly + Lz / (8.0 * self.c_air)


def spl_from_sea_energy(
    energy_j: float,
    volume_m3: float,
    c_air: float = C_AIR,
    rho_air: float = RHO_AIR,
    p_ref_pa: float = P_REF_PA,
) -> float:
    """SPL from SEA acoustic energy.

    ``SPL = 10 · log₁₀(p² / p_ref²)`` where ``p² = ρ · c² · E / V``.

    Parameters
    ----------
    energy_j : float
        Acoustic energy in the cavity (J).
    volume_m3 : float
        Cavity volume (m³).
    c_air : float
        Speed of sound in air (m/s).
    rho_air : float
        Density of air (kg/m³).
    p_ref_pa : float
        Reference sound pressure (Pa).

    Returns
    -------
    float
        Sound pressure level (dB re 20 μPa).
    """
    if energy_j <= 0 or volume_m3 <= 0:
        return -float("inf")
    p_sq = rho_air * c_air ** 2 * energy_j / volume_m3
    spl = 10.0 * math.log10(max(p_sq / p_ref_pa ** 2, 1e-300))
    return spl


def spl_from_transmitted_power(
    power_w: float,
    room_volume_m3: float,
    room_surface_area_m2: float,
    c_air: float = C_AIR,
    rho_air: float = RHO_AIR,
    p_ref_pa: float = P_REF_PA,
    absorption_coefficient: float = 0.1,
) -> float:
    """SPL from transmitted sound power.

    Uses the diffuse field relation:

        p² = 4 · ρ · c · W / S · (1 / (1 - ᾱ))

    where ``W`` is the sound power, ``S`` is the room surface area,
    and ``ᾱ`` is the average absorption coefficient.

    Parameters
    ----------
    power_w : float
        Transmitted sound power (W).
    room_volume_m3 : float
        Room volume (m³).
    room_surface_area_m2 : float
        Room surface area (m²).
    c_air : float
        Speed of sound in air (m/s).
    rho_air : float
        Density of air (kg/m³).
    p_ref_pa : float
        Reference sound pressure (Pa).
    absorption_coefficient : float
        Average absorption coefficient (0 < ᾱ < 1).

    Returns
    -------
    float
        Sound pressure level (dB re 20 μPa).
    """
    if power_w <= 0 or room_surface_area_m2 <= 0:
        return -float("inf")
    if absorption_coefficient >= 1.0:
        return -float("inf")

    # Diffuse field sound pressure squared
    p_sq = 4.0 * rho_air * c_air * power_w / room_surface_area_m2 * (1.0 / (1.0 - absorption_coefficient))

    spl = 10.0 * math.log10(max(p_sq / p_ref_pa ** 2, 1e-300))
    return spl


def spl_from_panel_velocity(
    velocity_rms_m_s: float,
    panel_area_m2: float,
    room_volume_m3: float,
    room_surface_area_m2: float,
    frequency_hz: float,
    c_air: float = C_AIR,
    rho_air: float = RHO_AIR,
    p_ref_pa: float = P_REF_PA,
    radiation_efficiency: float = 1.0,
    absorption_coefficient: float = 0.1,
) -> float:
    """SPL from panel vibration velocity.

    The radiated sound power from a vibrating panel is:

        W = ρ · c · σ · S_panel · v²

    where ``σ`` is the radiation efficiency (≈ 1 for ``f > f_c``).

    The SPL in the room is then computed from the sound power using
    the diffuse field relation.

    Parameters
    ----------
    velocity_rms_m_s : float
        RMS panel velocity (m/s).
    panel_area_m2 : float
        Panel area (m²).
    room_volume_m3 : float
        Room volume (m³).
    room_surface_area_m2 : float
        Room surface area (m²).
    frequency_hz : float
        Frequency (Hz).
    c_air : float
        Speed of sound in air (m/s).
    rho_air : float
        Density of air (kg/m³).
    p_ref_pa : float
        Reference sound pressure (Pa).
    radiation_efficiency : float
        Radiation efficiency (0 < σ ≤ 1).
    absorption_coefficient : float
        Average absorption coefficient.

    Returns
    -------
    float
        Sound pressure level (dB re 20 μPa).
    """
    # Radiated sound power
    power_w = rho_air * c_air * radiation_efficiency * panel_area_m2 * velocity_rms_m_s ** 2

    return spl_from_transmitted_power(
        power_w, room_volume_m3, room_surface_area_m2,
        c_air, rho_air, p_ref_pa, absorption_coefficient
    )


def room_mode_spl(
    velocity_rms_m_s: float,
    panel_area_m2: float,
    room_dimensions: Tuple[float, float, float],
    frequency_hz: float,
    n_modes: int = 50,
    c_air: float = C_AIR,
    rho_air: float = RHO_AIR,
    p_ref_pa: float = P_REF_PA,
    damping_ratio: float = 0.01,
) -> float:
    """SPL from room mode summation (low-frequency regime).

    For a rectangular room with rigid walls, the natural frequencies are:

        f_mnp = (c/2) · √((m/Lx)² + (n/Ly)² + (p/Lz)²)

    The SPL is computed by summing the contribution of each mode,
    weighted by the mode shape at the panel location and the damping.

    Parameters
    ----------
    velocity_rms_m_s : float
        RMS panel velocity (m/s).
    panel_area_m2 : float
        Panel area (m²).
    room_dimensions : tuple of float
        Room dimensions (Lx, Ly, Lz) in meters.
    frequency_hz : float
        Frequency (Hz).
    n_modes : int
        Number of modes to include.
    c_air : float
        Speed of sound in air (m/s).
    rho_air : float
        Density of air (kg/m³).
    p_ref_pa : float
        Reference sound pressure (Pa).
    damping_ratio : float
        Modal damping ratio.

    Returns
    -------
    float
        Sound pressure level (dB re 20 μPa).
    """
    Lx, Ly, Lz = room_dimensions
    vol = Lx * Ly * Lz

    # Generate mode indices
    modes = []
    for m in range(n_modes + 1):
        for n in range(n_modes + 1):
            for p in range(n_modes + 1):
                if (m, n, p) == (0, 0, 0):
                    continue
                f_mnp = 0.5 * c_air * math.sqrt((m / Lx) ** 2 + (n / Ly) ** 2 + (p / Lz) ** 2)
                if f_mnp <= frequency_hz * 1.5:  # Include modes up to 1.5x the frequency
                    modes.append((m, n, p, f_mnp))

    # Sort by frequency
    modes.sort(key=lambda x: x[3])
    modes = modes[:n_modes]

    # Sum mode contributions
    total_p_sq = 0.0
    omega = 2.0 * math.pi * frequency_hz

    for m, n, p, f_mnp in modes:
        # Mode shape at panel center (assuming panel is at room center)
        x_panel, y_panel, z_panel = Lx / 2, Ly / 2, Lz / 2
        phi_mnp = math.cos(m * math.pi * x_panel / Lx) * \
                  math.cos(n * math.pi * y_panel / Ly) * \
                  math.cos(p * math.pi * z_panel / Lz)

        # Mode mass
        mode_mass = rho_air * vol / 8.0 * (1 + (m > 0) + (n > 0) + (p > 0))

        # Mode stiffness
        omega_mnp = 2.0 * math.pi * f_mnp
        mode_stiffness = mode_mass * omega_mnp ** 2

        # Damping
        damping = 2.0 * damping_ratio * omega_mnp

        # Force from panel velocity (simplified: F = ρ·c·S·v·φ)
        force = rho_air * c_air * panel_area_m2 * velocity_rms_m_s * abs(phi_mnp)

        # Mode response
        response = force / math.sqrt((mode_stiffness - mode_mass * omega ** 2) ** 2 + (damping * mode_mass * omega) ** 2)

        # Pressure contribution
        p_mnp = response * omega_mnp / (c_air * math.sqrt(mode_mass))
        total_p_sq += p_mnp ** 2

    if total_p_sq <= 0:
        return -float("inf")

    spl = 10.0 * math.log10(total_p_sq / p_ref_pa ** 2)
    return spl


def sound_power_level(
    power_w: float,
    reference_power: float = 1e-12,
) -> float:
    """Sound power level ``L_W = 10 · log₁₀(W / W_ref)``.

    Parameters
    ----------
    power_w : float
        Sound power (W).
    reference_power : float
        Reference sound power (W), default 1 pW.

    Returns
    -------
    float
        Sound power level (dB re 1 pW).
    """
    return 10.0 * math.log10(max(power_w / reference_power, 1e-300))


def sound_pressure_level(
    pressure_pa: float,
    reference_pressure: float = P_REF_PA,
) -> float:
    """Sound pressure level ``L_p = 20 · log₁₀(p / p_ref)``.

    Parameters
    ----------
    pressure_pa : float
        Sound pressure (Pa).
    reference_pressure : float
        Reference sound pressure (Pa), default 20 μPa.

    Returns
    -------
    float
        Sound pressure level (dB re 20 μPa).
    """
    return 20.0 * math.log10(max(pressure_pa / reference_pressure, 1e-300))
