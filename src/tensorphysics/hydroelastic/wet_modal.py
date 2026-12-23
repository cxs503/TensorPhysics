"""
Wet modal analysis for hydroelastic response.

This module implements:
1. Euler-Bernoulli beam model for the hull (stiffness K, mass M).
2. Coupled eigenvalue problem [K - ω²(M + M_added)]φ = 0.
3. Iterative solver for wet frequencies.
"""

import numpy as np
from scipy.linalg import eig
from typing import Tuple, Optional, Dict
from .added_mass import strip_theory_added_mass_2d


class HydroelasticBeam:
    """
    Hydroelastic beam model for ship hull vibration.
    
    Combines structural beam model with hydrodynamic added mass.
    Uses Euler-Bernoulli beam theory with 2 DOFs per node (vertical displacement and rotation).
    """
    
    def __init__(
        self,
        L: float,
        B: float,
        T: float,
        E: float = 2.1e11,
        rho_struct: float = 7850.0,
        rho_water: float = 1025.0,
        num_elements: int = 40,
        Cb: float = 0.8
    ):
        """
        Initialize the hydroelastic beam model.
        
        Parameters:
            L: Ship length (m)
            B: Ship beam (m)
            T: Ship draft (m)
            E: Young's modulus (Pa)
            rho_struct: Structural density (kg/m^3)
            rho_water: Water density (kg/m^3)
            num_elements: Number of beam elements
            Cb: Block coefficient
        """
        self.L = L
        self.B = B
        self.T = T
        self.E = E
        self.rho_struct = rho_struct
        self.rho_water = rho_water
        self.num_elements = num_elements
        self.Cb = Cb
        
        # Cross-sectional properties (simplified)
        self.A = self._calculate_cross_sectional_area()
        self.I = self._calculate_moment_of_inertia()
        
        # Calculate EI and rhoA
        self.EI = E * self.I
        self.rhoA_struct = rho_struct * self.A
        self.rhoA_water = rho_water * self.A  # For added mass calculation
        
        # Discretization
        self.x = np.linspace(0, L, num_elements + 1)
        self.dx = L / num_elements
        
        # Build stiffness and mass matrices
        self.K, self.M = self._build_matrices()
        
    def _calculate_cross_sectional_area(self) -> float:
        """Calculate equivalent cross-sectional area."""
        return self.Cb * self.B * self.T
    
    def _calculate_moment_of_inertia(self) -> float:
        """Calculate equivalent area moment of inertia."""
        return self.Cb * self.B * self.T**3 / 12.0
    
    def _build_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        """Build stiffness and mass matrices for the beam."""
        n = self.num_elements
        EI = self.EI
        rhoA = self.rhoA_struct
        
        n_dof = 2 * (n + 1)
        K = np.zeros((n_dof, n_dof))
        M = np.zeros((n_dof, n_dof))
        
        for i in range(n):
            L_e = self.dx
            k_e = EI / L_e**3
            
            K_e = k_e * np.array([
                [12, 6*L_e, -12, 6*L_e],
                [6*L_e, 4*L_e**2, -6*L_e, 2*L_e**2],
                [-12, -6*L_e, 12, -6*L_e],
                [6*L_e, 2*L_e**2, -6*L_e, 4*L_e**2],
            ])
            
            m_e = rhoA * L_e / 420.0
            M_e = m_e * np.array([
                [156, 22*L_e, 54, -13*L_e],
                [22*L_e, 4*L_e**2, 13*L_e, -3*L_e**2],
                [54, 13*L_e, 156, -22*L_e],
                [-13*L_e, -3*L_e**2, -22*L_e, 4*L_e**2],
            ])
            
            for r in range(4):
                for c in range(4):
                    row = 2 * i + r
                    col = 2 * i + c
                    K[row, col] += K_e[r, c]
                    M[row, col] += M_e[r, c]
        
        # Apply boundary conditions (simply supported: w=0 at ends)
        keep_dofs = []
        for i in range(n + 1):
            if i == 0 or i == n:
                keep_dofs.append(2 * i + 1)
            else:
                keep_dofs.append(2 * i)
                keep_dofs.append(2 * i + 1)
        
        K = K[np.ix_(keep_dofs, keep_dofs)]
        M = M[np.ix_(keep_dofs, keep_dofs)]
        
        return K, M
    
    def dry_modal_analysis(self, num_modes: int = 5) -> dict:
        """Calculate dry modal frequencies and mode shapes."""
        eigenvalues, eigenvectors = eig(self.K, self.M)
        eigenvalues = np.real(eigenvalues)
        eigenvectors = np.real(eigenvectors)
        
        idx = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        omega_dry = np.sqrt(np.maximum(eigenvalues, 0))
        f_dry = omega_dry / (2.0 * np.pi)
        
        for i in range(num_modes):
            norm = np.linalg.norm(eigenvectors[:, i])
            if norm > 1e-12:
                eigenvectors[:, i] /= norm
        
        return {
            "frequencies_hz": f_dry[:num_modes],
            "angular_frequencies_rad_s": omega_dry[:num_modes],
            "mode_shapes": eigenvectors[:, :num_modes],
            "eigenvalues": eigenvalues[:num_modes],
        }
    
    def wet_modal_analysis(
        self,
        num_modes: int = 5,
        max_iterations: int = 10,
        tolerance: float = 1e-6
    ) -> dict:
        """Calculate wet modal frequencies and mode shapes."""
        dry_result = self.dry_modal_analysis(num_modes)
        f_wet = dry_result["frequencies_hz"].copy()
        phi_wet = dry_result["mode_shapes"].copy()
        
        for iteration in range(max_iterations):
            omega_wet = 2.0 * np.pi * f_wet
            M_added = self._calculate_added_mass_matrix(omega_wet)
            
            M_total = self.M + M_added
            eigenvalues, eigenvectors = eig(self.K, M_total)
            
            eigenvalues = np.real(eigenvalues)
            eigenvectors = np.real(eigenvectors)
            
            idx = np.argsort(eigenvalues)
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx]
            
            # Take only the first num_modes
            eigenvalues = eigenvalues[:num_modes]
            eigenvectors = eigenvectors[:, :num_modes]
            
            omega_new = np.sqrt(np.maximum(eigenvalues, 0))
            f_new = omega_new / (2.0 * np.pi)
            
            freq_change = np.max(np.abs(f_new - f_wet) / (f_wet + 1e-12))
            f_wet = f_new
            phi_wet = eigenvectors
            
            if freq_change < tolerance:
                break
        
        for i in range(num_modes):
            norm = np.linalg.norm(phi_wet[:, i])
            if norm > 1e-12:
                phi_wet[:, i] /= norm
        
        return {
            "frequencies_hz": f_wet,
            "angular_frequencies_rad_s": 2.0 * np.pi * f_wet,
            "mode_shapes": phi_wet,
            "eigenvalues": eigenvalues,
            "iterations": iteration + 1,
            "converged": freq_change < tolerance,
        }
    
    def _calculate_added_mass_matrix(self, omega: np.ndarray) -> np.ndarray:
        """Calculate added mass matrix for given frequencies."""
        m_added_per_length = np.zeros(self.num_elements)
        for i in range(self.num_elements):
            z_center = (self.x[i] + self.x[i+1]) / 2.0
            B_local = self.B
            m_added_per_length[i] = self.rho_water * np.pi * (B_local / 2.0)**2
        
        n = self.num_elements
        n_dof_full = 2 * (n + 1)
        M_added = np.zeros((n_dof_full, n_dof_full))
        
        for i in range(self.num_elements):
            L_e = self.dx
            m_added = m_added_per_length[i]
            
            M_added_e = (m_added * L_e / 420.0) * np.array([
                [156, 22*L_e, 54, -13*L_e],
                [22*L_e, 4*L_e**2, 13*L_e, -3*L_e**2],
                [54, 13*L_e, 156, -22*L_e],
                [-13*L_e, -3*L_e**2, -22*L_e, 4*L_e**2],
            ])
            
            for r in range(4):
                for c in range(4):
                    row = 2 * i + r
                    col = 2 * i + c
                    M_added[row, col] += M_added_e[r, c]
        
        # Apply same boundary conditions
        keep_dofs = []
        for i in range(n + 1):
            if i == 0 or i == n:
                keep_dofs.append(2 * i + 1)
            else:
                keep_dofs.append(2 * i)
                keep_dofs.append(2 * i + 1)
        
        M_added = M_added[np.ix_(keep_dofs, keep_dofs)]
        
        return M_added

    def frequency_drift(self, dry_result: dict, wet_result: dict) -> list:
        """Calculate frequency drift percentage for each mode."""
        drifts = []
        for i in range(len(dry_result["frequencies_hz"])):
            f_dry = dry_result["frequencies_hz"][i]
            f_wet = wet_result["frequencies_hz"][i]
            delta_f_percent = (f_wet - f_dry) / f_dry * 100.0
            drifts.append({
                "mode": i,
                "f_dry": f_dry,
                "f_wet": f_wet,
                "delta_f_percent": delta_f_percent
            })
        return drifts
