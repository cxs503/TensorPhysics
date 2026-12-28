"""Thermal Crack Initiation in Ice Sheets.

Implements models for predicting when and where thermal cracks initiate in
ice sheets due to thermal stress from surface cooling.

Physical Model:
  Thermal cracks initiate when the thermal stress exceeds the tensile strength
  of ice. For a cooling ice sheet:
  
  1. Surface cooling creates temperature gradient
  2. Thermal stress develops: σ(z,t) = -E*α_T/(1-ν) * [T(z,t) - <T>]
  3. Maximum tensile stress occurs at surface (coldest region)
  4. Crack initiates when σ_max(t) ≥ σ_tensile
  
  Critical Time:
    The time t_c when crack initiates is found by solving:
      σ_max(t_c) = σ_tensile
    
    For early times (semi-infinite approximation):
      σ_max(t) ≈ E*α_T/(1-ν) * (T_init - T_surface) * [1 - 2*sqrt(alpha*t)/(sqrt(pi)*H)]
    
    This decays after a sudden cooling step; the positive equality root is
    a downward crossing, not onset. A supercritical step initiates at t=0+.

Validation:
  Crack initiation time validated against analytical estimates for simple cases.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .thermal_conduction import IceThermalConduction, ALPHA_ICE
from .thermal_stress import ThermalStressSolver, SIGMA_T_ICE, E_ICE, NU_ICE, ALPHA_T_ICE


@dataclass
class CrackInitiationSolver:
    """Solver for thermal crack initiation time and location.
    
    Parameters
    ----------
    thermal_solver : IceThermalConduction
        Thermal conduction solver.
    sigma_tensile : float
        Tensile strength of ice (Pa).
    E : float
        Young's modulus (Pa).
    nu : float
        Poisson's ratio.
    alpha_T : float
        Thermal expansion coefficient (1/K).
    """
    
    thermal_solver: IceThermalConduction
    sigma_tensile: float = SIGMA_T_ICE
    E: float = E_ICE
    nu: float = NU_ICE
    alpha_T: float = ALPHA_T_ICE
    
    def __post_init__(self):
        self.stress_solver = ThermalStressSolver(
            self.thermal_solver,
            E=self.E,
            nu=self.nu,
            alpha_T=self.alpha_T,
        )
    
    def crack_initiation_time(self, tol: float = 1e-3, *, max_time: float = 86400.0) -> float:
        """Return first sampled threshold crossing from the initial boundary state.

        Infinity means no crossing was observed within max_time, not a proof
        of no future cracking. Time resolution is dt; tol is retained for API
        compatibility. The thermal state is left at the crossing or final sample.
        """
        solver = self.thermal_solver
        if not math.isfinite(max_time) or max_time < 0 or not math.isfinite(solver.dt) or solver.dt <= 0:
            raise ValueError("max_time must be finite and nonnegative; dt must be finite and positive")
        solver.T = np.full(solver.nz, solver.T_init, dtype=float)
        solver.time = 0.0
        solver.T[0] = solver._surface_T(0.0)
        if solver.bc_bottom == 'fixed':
            solver.T[-1] = solver.T_bottom
        if self.stress_solver.max_tensile_stress() >= self.sigma_tensile:
            return 0.0
        for _ in range(int(math.floor(max_time / solver.dt))):
            solver.step(1)
            if self.stress_solver.max_tensile_stress() >= self.sigma_tensile:
                return solver.time
        return float('inf')

    def crack_initiation_location(self) -> float:
        """Find depth where crack initiates (typically surface).
        
        Returns
        -------
        z_c : float
            Crack initiation depth (m).
        """
        sigma = self.stress_solver.thermal_stress_profile()
        idx_max = np.argmax(sigma)
        return self.thermal_solver.z[idx_max]
    
    def is_cracked(self) -> bool:
        """Check if thermal stress has exceeded tensile strength."""
        sigma_max = self.stress_solver.max_tensile_stress()
        return sigma_max >= self.sigma_tensile


def crack_initiation_time(
    H: float,
    T_surface: float,
    T_init: float,
    sigma_tensile: float = SIGMA_T_ICE,
    E: float = E_ICE,
    nu: float = NU_ICE,
    alpha_T: float = ALPHA_T_ICE,
    alpha: float = ALPHA_ICE,
) -> float:
    """First onset for a sudden constant surface cooling step.

    In the continuum cooling-step model, the initial surface stress is
    E*alpha_T*(T_init-T_surface)/(1-nu) and subsequently decays.
    A supercritical step therefore cracks at t=0+, and a subcritical
    step has no onset. The old positive root was a downward crossing,
    not initiation. H and alpha are retained for API compatibility.
    """
    return 0.0 if E*alpha_T*(T_init-T_surface)/(1-nu)>=sigma_tensile else float('inf')


def critical_temperature_difference(
    H: float,
    sigma_tensile: float = SIGMA_T_ICE,
    E: float = E_ICE,
    nu: float = NU_ICE,
    alpha_T: float = ALPHA_T_ICE,
) -> float:
    """Minimum temperature difference to cause cracking.
    
    For instantaneous cooling:
      ΔT_crit = σ_tensile * (1-ν) / (E*α_T)
    
    Parameters
    ----------
    H : float
        Ice thickness (m) - not used in this simple estimate.
    sigma_tensile : float
        Tensile strength (Pa).
    E : float
        Young's modulus (Pa).
    nu : float
        Poisson's ratio.
    alpha_T : float
        Thermal expansion coefficient (1/K).
    
    Returns
    -------
    delta_T_crit : float
        Critical temperature difference (°C).
    """
    return sigma_tensile * (1.0 - nu) / (E * alpha_T)
