"""
Hydroelastic RAO calculation for ship structural response.

This module implements:
1. Wave excitation force calculation.
2. Modal coordinate calculation.
3. Structural response (RAO) calculation.
"""

import numpy as np
from typing import Tuple, Optional
from .wet_modal import HydroelasticBeam


class HydroelasticRAO:
    """
    Hydroelastic RAO calculator for ship structural response.
    """
    
    def __init__(
        self,
        beam_model: HydroelasticBeam,
        modal_result: dict,
        rho_water: float = 1025.0,
        g: float = 9.81,
        damping_ratio: float = 0.02
    ):
        """
        Initialize the hydroelastic RAO calculator.
        
        Parameters:
            beam_model: HydroelasticBeam instance
            modal_result: Wet modal analysis result
            rho_water: Water density (kg/m^3)
            g: Gravity (m/s^2)
            damping_ratio: Modal damping ratio
        """
        self.beam_model = beam_model
        self.modal_result = modal_result
        self.rho_water = rho_water
        self.g = g
        self.damping_ratio = damping_ratio
        
        # Extract modal properties
        self.f_n = modal_result["frequencies_hz"]
        self.omega_n = modal_result["angular_frequencies_rad_s"]
        self.phi_n_full = modal_result["mode_shapes"]
        
        # Extract displacement DOFs from mode shapes
        # In reduced DOF ordering: Node 0: rot(0), Node 1: disp(1), rot(2), ...
        # Displacement DOFs are at odd indices: 1, 3, 5, ...
        n = beam_model.num_elements
        disp_dofs = list(range(1, 2 * n, 2))
        self.phi_n = self.phi_n_full[np.ix_(disp_dofs, range(len(self.f_n)))]
        
        # Calculate modal properties
        self.M_n = self._calculate_modal_mass()
        self.K_n = self._calculate_modal_stiffness()
        self.C_n = self._calculate_modal_damping()
        
    def _calculate_modal_mass(self) -> np.ndarray:
        """Calculate modal mass for each mode."""
        M_n = np.zeros(len(self.f_n))
        for i in range(len(self.f_n)):
            phi = self.phi_n[:, i]
            # Reconstruct full reduced DOF vector
            phi_full = np.zeros(self.phi_n_full.shape[0])
            phi_full[1::2] = phi
            M_n[i] = phi_full.T @ self.beam_model.M @ phi_full
        return M_n

    def _calculate_modal_stiffness(self) -> np.ndarray:
        """Calculate modal stiffness for each mode."""
        K_n = np.zeros(len(self.f_n))
        for i in range(len(self.f_n)):
            phi = self.phi_n[:, i]
            phi_full = np.zeros(self.phi_n_full.shape[0])
            phi_full[1::2] = phi
            K_n[i] = phi_full.T @ self.beam_model.K @ phi_full
        return K_n

    def _calculate_modal_damping(self) -> np.ndarray:
        """Calculate modal damping for each mode."""
        C_n = np.zeros(len(self.f_n))
        for i in range(len(self.f_n)):
            C_n[i] = 2.0 * self.damping_ratio * self.omega_n[i] * self.M_n[i]
        return C_n
    
    def wave_excitation_force(
        self,
        omega: np.ndarray,
        wave_height: float = 2.0,
        wave_direction: float = 0.0
    ) -> np.ndarray:
        """Calculate wave excitation force for each mode."""
        n_modes = len(self.f_n)
        n_freq = len(omega)
        F_wave = np.zeros((n_modes, n_freq))
        
        for i in range(n_modes):
            phi = self.phi_n[:, i]
            for j, w in enumerate(omega):
                k = w**2 / self.g
                phi_mean = np.mean(phi)
                F_wave[i, j] = self.rho_water * self.g * wave_height * self.beam_model.L * phi_mean * np.exp(-k * self.beam_model.T)
        
        return F_wave
    
    def modal_coordinate(
        self,
        omega: np.ndarray,
        F_wave: np.ndarray
    ) -> np.ndarray:
        """Calculate modal coordinates."""
        n_modes = len(self.f_n)
        n_freq = len(omega)
        q = np.zeros((n_modes, n_freq), dtype=complex)
        
        for i in range(n_modes):
            for j, w in enumerate(omega):
                denom = self.K_n[i] - w**2 * self.M_n[i] + 1j * w * self.C_n[i]
                q[i, j] = F_wave[i, j] / denom
        
        return q
    
    def structural_response(
        self,
        omega: np.ndarray,
        wave_height: float = 2.0,
        wave_direction: float = 0.0
    ) -> dict:
        """Calculate structural response RAO."""
        F_wave = self.wave_excitation_force(omega, wave_height, wave_direction)
        q = self.modal_coordinate(omega, F_wave)
        
        n_modes = len(self.f_n)
        n_nodes = self.phi_n.shape[0]
        n_freq = len(omega)
        
        u = np.zeros((n_nodes, n_freq), dtype=complex)
        for j in range(n_freq):
            for i in range(n_modes):
                u[:, j] += self.phi_n[:, i] * q[i, j]
        
        a = -omega**2 * u
        rao_acceleration = a / wave_height
        
        return {
            "displacement": u,
            "acceleration": a,
            "rao_acceleration": rao_acceleration,
            "modal_coordinates": q,
            "wave_excitation_force": F_wave,
        }
    
    def rigid_assumption_error(
        self,
        omega: np.ndarray,
        rao_struct: dict,
        rao_rigid: dict
    ) -> np.ndarray:
        """Calculate rigid assumption error."""
        rao_struct_val = rao_struct["rao_acceleration"]
        rao_rigid_val = rao_rigid["rao_acceleration"]
        
        denom = np.abs(rao_rigid_val)
        denom[denom < 1e-10] = 1e-10
        
        error = np.abs(rao_struct_val - rao_rigid_val) / denom
        
        return error
