"""Statistical Energy Analysis (SEA) for cabin noise propagation.

Implements the SEA energy balance equations for a multi-subsystem cabin
model. The SEA model consists of:

1. **Structural subsystem** — the vibrating panel(s) that receive power
   from the vibration source.
2. **Acoustic subsystem** — the cabin air volume that receives power
   through the panel transmission.

The SEA energy balance for each subsystem ``i`` is:

    η_i · ω · E_i = Π_in,i + Σ_j ω · η_ij · (E_j - E_i)

where:
- ``E_i`` is the energy in subsystem ``i`` (J)
- ``η_i`` is the internal loss factor of subsystem ``i``
- ``η_ij`` is the coupling loss factor between subsystems ``i`` and ``j``
- ``Π_in,i`` is the external power input to subsystem ``i``
- ``ω = 2πf`` is the angular frequency

For a two-subsystem model (structure + acoustic cavity):

    η_s · ω · E_s = Π_in + ω · η_sa · (E_a - E_s)
    η_a · ω · E_a = ω · η_sa · (E_s - E_a)

Solving for the steady-state energies:

    E_s = Π_in / [ω · (η_s + η_sa)]
    E_a = Π_in · η_sa / [ω · η_a · (η_s + η_sa)]

The sound pressure level in the cabin is then:

    p² = ρ · c² · E_a / V_room
    SPL = 10 · log₁₀(p² / p_ref²)

Reference: Lyon & DeJong (1995) *Statistical Energy Analysis for Engineers*;
Bies & Hansen (2009) *Engineering Control of Noise*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

__all__ = [
    "SeaSubsystem",
    "SeaSystem",
    "two_subsystem_sea",
    "energy_from_spl",
    "spl_from_energy",
    "coupling_loss_factor",
    "internal_loss_factor",
]

#: Reference sound pressure, 20 μPa.
P_REF_PA = 20.0e-6

#: Density of air at 20 °C, 101.325 kPa.
RHO_AIR = 1.2041

#: Speed of sound in air at 20 °C, 101.325 kPa.
C_AIR = 343.0


@dataclass(frozen=True)
class SeaSubsystem:
    """A single SEA subsystem.

    Attributes
    ----------
    name : str
        Subsystem identifier.
    volume_m3 : float
        Volume (m³) for acoustic subsystems; area (m²) for structural.
    surface_area_m2 : float
        Surface area (m²) for structural subsystems; 0 for acoustic.
    density_kg_m3 : float
        Density (kg/m³).
    internal_loss_factor : float
        Internal loss factor ``η_i`` (dimensionless).
    is_acoustic : bool
        True if this is an acoustic subsystem.
    """

    name: str
    volume_m3: float = 0.0
    surface_area_m2: float = 0.0
    density_kg_m3: float = RHO_AIR
    internal_loss_factor: float = 0.01
    is_acoustic: bool = False

    @property
    def mass_kg(self) -> float:
        """Mass of the subsystem (kg)."""
        if self.is_acoustic:
            return self.density_kg_m3 * self.volume_m3
        return self.density_kg_m3 * self.surface_area_m2  # per unit thickness


def internal_loss_factor(
    material: str = "steel",
    frequency_hz: Optional[float] = None,
) -> float:
    """Internal loss factor for common materials.

    Parameters
    ----------
    material : str
        Material name. Supported: "steel", "aluminum", "concrete", "air".
    frequency_hz : float, optional
        Frequency for frequency-dependent loss factors.

    Returns
    -------
    float
        Internal loss factor (dimensionless).
    """
    loss_factors = {
        "steel": 0.01,
        "aluminum": 0.005,
        "concrete": 0.02,
        "air": 0.001,
        "wood": 0.01,
    }
    return loss_factors.get(material, 0.01)


def coupling_loss_factor(
    f1_area_m2: float,
    f2_area_m2: float,
    c_air: float = C_AIR,
    eta1: float = 0.01,
    eta2: float = 0.01,
) -> float:
    """Coupling loss factor between two subsystems.

    Uses the power flow reciprocity relation:

        η_12 · S_1 = η_21 · S_2

    where ``S_i`` is the interface area. For a panel-cavity coupling:

        η_sa = c_air / (4 · f · S_panel) · τ

    where ``τ`` is the transmission coefficient (≈ 1 for ``f > f_c``).

    Parameters
    ----------
    f1_area_m2 : float
        Area of subsystem 1 (m²).
    f2_area_m2 : float
        Area of subsystem 2 (m²).
    c_air : float
        Speed of sound in air (m/s).
    eta1 : float
        Internal loss factor of subsystem 1.
    eta2 : float
        Internal loss factor of subsystem 2.

    Returns
    -------
    float
        Coupling loss factor ``η_12`` (dimensionless).
    """
    # Reciprocity: η_12 · S_1 = η_21 · S_2
    # For panel-cavity: η_sa = c / (4fS) · τ
    # We use a frequency-independent approximation for the base value
    if f1_area_m2 <= 0 or f2_area_m2 <= 0:
        return 0.0
    # Base coupling loss factor (frequency-dependent, evaluated at 1 Hz)
    return c_air / (4.0 * 1.0 * f1_area_m2)


@dataclass(frozen=True)
class SeaSystem:
    """A multi-subsystem SEA model.

    Attributes
    ----------
    subsystems : list of SeaSubsystem
        List of subsystems in the model.
    coupling_factors : dict of (i, j) -> float
        Coupling loss factors ``η_ij`` between subsystems.
    power_inputs : dict of str -> float
        External power input to each subsystem (W).
    """

    subsystems: List[SeaSubsystem] = field(default_factory=list)
    coupling_factors: Dict[Tuple[int, int], float] = field(default_factory=dict)
    power_inputs: Dict[str, float] = field(default_factory=dict)

    def add_subsystem(self, subsystem: SeaSubsystem) -> int:
        """Add a subsystem and return its index."""
        idx = len(self.subsystems)
        self.subsystems.append(subsystem)
        return idx

    def add_coupling(self, i: int, j: int, eta_ij: float) -> None:
        """Add a coupling loss factor between subsystems i and j."""
        self.coupling_factors[(i, j)] = eta_ij
        # Reciprocity: η_ji · S_j = η_ij · S_i
        si = self.subsystems[i].surface_area_m2 if not self.subsystems[i].is_acoustic else self.subsystems[i].volume_m3
        sj = self.subsystems[j].surface_area_m2 if not self.subsystems[j].is_acoustic else self.subsystems[j].volume_m3
        if sj > 0:
            self.coupling_factors[(j, i)] = eta_ij * si / sj

    def set_power_input(self, subsystem_name: str, power_w: float) -> None:
        """Set the external power input to a subsystem."""
        self.power_inputs[subsystem_name] = power_w

    def solve(
        self,
        frequency_hz: float,
    ) -> Dict[str, Any]:
        """Solve the SEA energy balance at a single frequency.

        Parameters
        ----------
        frequency_hz : float
            Frequency (Hz).

        Returns
        -------
        dict
            ``energies_j``: energy in each subsystem (J)
            ``power_balance``: power balance residual for each subsystem (W)
            ``total_input``: total external power input (W)
            ``total_dissipated``: total dissipated power (W)
            ``total_coupled``: total coupled power (W)
        """
        n = len(self.subsystems)
        if n == 0:
            return {"energies_j": [], "power_balance": [], "total_input": 0.0}

        omega = 2.0 * math.pi * frequency_hz

        # Build the linear system: A · E = b
        # For each subsystem i:
        #   (η_i + Σ_j η_ij) · ω · E_i - Σ_j η_ij · ω · E_j = Π_in,i
        A = np.zeros((n, n))
        b = np.zeros(n)

        for i, sub in enumerate(self.subsystems):
            # Diagonal: internal loss + coupling loss to all neighbors
            A[i, i] = (sub.internal_loss_factor + sum(
                self.coupling_factors.get((i, j), 0.0) for j in range(n) if j != i
            )) * omega

            # Off-diagonal: coupling loss from other subsystems
            for j in range(n):
                if i != j:
                    eta_ij = self.coupling_factors.get((i, j), 0.0)
                    A[i, j] -= eta_ij * omega

            # Power input
            b[i] = self.power_inputs.get(sub.name, 0.0)

        # Solve the linear system
        try:
            E = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            # Singular matrix: use least squares
            E, _, _, _ = np.linalg.lstsq(A, b, rcond=None)

        # Ensure non-negative energies
        E = np.maximum(E, 0.0)

        # Compute power balance residuals
        power_balance = np.zeros(n)
        total_input = 0.0
        total_dissipated = 0.0
        total_coupled = 0.0

        for i, sub in enumerate(self.subsystems):
            pi_in = self.power_inputs.get(sub.name, 0.0)
            total_input += pi_in

            # Dissipated power: η_i · ω · E_i
            p_diss = sub.internal_loss_factor * omega * E[i]
            total_dissipated += p_diss

            # Coupled power: Σ_j η_ij · ω · (E_j - E_i)
            p_coupled = 0.0
            for j in range(n):
                if i != j:
                    eta_ij = self.coupling_factors.get((i, j), 0.0)
                    p_coupled += eta_ij * omega * (E[j] - E[i])
            total_coupled += abs(p_coupled)

            power_balance[i] = pi_in + p_coupled - p_diss

        return {
            "energies_j": E.tolist(),
            "power_balance": power_balance.tolist(),
            "total_input_w": float(total_input),
            "total_dissipated_w": float(total_dissipated),
            "total_coupled_w": float(total_coupled),
            "frequency_hz": frequency_hz,
        }


def two_subsystem_sea(
    frequency_hz: float,
    panel_area_m2: float,
    panel_mass_kg: float,
    panel_eta: float = 0.01,
    cavity_volume_m3: float = 10.0,
    cavity_eta: float = 0.001,
    power_input_w: float = 1.0,
    c_air: float = C_AIR,
    rho_air: float = RHO_AIR,
) -> Dict[str, Any]:
    """Two-subsystem SEA model: panel + cabin cavity.

    Parameters
    ----------
    frequency_hz : float
        Frequency (Hz).
    panel_area_m2 : float
        Panel area (m²).
    panel_mass_kg : float
        Panel mass (kg).
    panel_eta : float
        Panel internal loss factor.
    cavity_volume_m3 : float
        Cabin volume (m³).
    cavity_eta : float
        Cavity internal loss factor.
    power_input_w : float
        Power input to the panel (W).
    c_air : float
        Speed of sound in air (m/s).
    rho_air : float
        Density of air (kg/m³).

    Returns
    -------
    dict
        SEA solution with energies, power balance, and SPL.
    """
    system = SeaSystem()

    # Structural subsystem (panel)
    panel = SeaSubsystem(
        name="panel",
        surface_area_m2=panel_area_m2,
        density_kg_m3=panel_mass_kg / panel_area_m2 if panel_area_m2 > 0 else 7850.0,
        internal_loss_factor=panel_eta,
        is_acoustic=False,
    )
    system.add_subsystem(panel)

    # Acoustic subsystem (cabin)
    cavity = SeaSubsystem(
        name="cavity",
        volume_m3=cavity_volume_m3,
        density_kg_m3=rho_air,
        internal_loss_factor=cavity_eta,
        is_acoustic=True,
    )
    system.add_subsystem(cavity)

    # Coupling: panel -> cavity
    eta_sa = coupling_loss_factor(panel_area_m2, cavity_volume_m3, c_air, panel_eta, cavity_eta)
    system.add_coupling(0, 1, eta_sa)

    # Power input
    system.set_power_input("panel", power_input_w)

    # Solve
    result = system.solve(frequency_hz)

    # Compute SPL from cavity energy
    E_a = result["energies_j"][1] if len(result["energies_j"]) > 1 else 0.0
    spl = spl_from_energy(E_a, cavity_volume_m3, c_air, rho_air)

    result["spl_db"] = spl
    result["cavity_energy_j"] = E_a
    result["panel_energy_j"] = result["energies_j"][0] if len(result["energies_j"]) > 0 else 0.0

    return result


def energy_from_spl(
    spl_db: float,
    volume_m3: float,
    c_air: float = C_AIR,
    rho_air: float = RHO_AIR,
) -> float:
    """Energy in an acoustic cavity from SPL.

    ``p² = ρ · c² · E / V``
    ``SPL = 10 · log₁₀(p² / p_ref²)``

    Therefore:
    ``E = V · p_ref² · 10^(SPL/10) / (ρ · c²)``

    Parameters
    ----------
    spl_db : float
        Sound pressure level (dB re 20 μPa).
    volume_m3 : float
        Cavity volume (m³).
    c_air : float
        Speed of sound in air (m/s).
    rho_air : float
        Density of air (kg/m³).

    Returns
    -------
    float
        Acoustic energy (J).
    """
    p_ref_sq = P_REF_PA ** 2
    p_sq = p_ref_sq * 10.0 ** (spl_db / 10.0)
    E = volume_m3 * p_sq / (rho_air * c_air ** 2)
    return max(E, 0.0)


def spl_from_energy(
    energy_j: float,
    volume_m3: float,
    c_air: float = C_AIR,
    rho_air: float = RHO_AIR,
) -> float:
    """SPL from acoustic energy in a cavity.

    ``SPL = 10 · log₁₀(p² / p_ref²)`` where ``p² = ρ · c² · E / V``.

    Parameters
    ----------
    energy_j : float
        Acoustic energy (J).
    volume_m3 : float
        Cavity volume (m³).
    c_air : float
        Speed of sound in air (m/s).
    rho_air : float
        Density of air (kg/m³).

    Returns
    -------
    float
        Sound pressure level (dB re 20 μPa).
    """
    if energy_j <= 0 or volume_m3 <= 0:
        return -float("inf")
    p_sq = rho_air * c_air ** 2 * energy_j / volume_m3
    spl = 10.0 * math.log10(max(p_sq / P_REF_PA ** 2, 1e-300))
    return spl
