"""
Modal interface and coupling logic for hydroelasticity verification.

This module implements the modal projection of wave forces to structural modes
and calculates modal responses.
"""

import numpy as np
from .analytical import TimoshenkoBeam, get_wigley_dimensions


class ModalInterface:
    """
    Modal interface for hydroelasticity coupling.
    """
    
    def __init__(self, L: float = None, num_modes: int = 5):
        """
        Initialize the modal interface.
        
        Parameters:
            L: Length (m)
            num_modes: Number of modes
        """
        if L is None:
            dims = get_wigley_dimensions()
            L = dims["L"]
        
        self.L = L
        self.num_modes = num_modes
        
        # Create Timoshenko beam for analytical solutions
        self.beam = TimoshenkoBeam(L=L)
        
        # Calculate analytical natural frequencies
        self.analytical_frequencies = {}
        for n in range(1, num_modes + 1):
            self.analytical_frequencies[n] = self.beam.natural_frequency(n)
        
        # Damping coefficients (assumed proportional damping)
        # C_i = 2 * zeta_i * sqrt(K_i * M_i)
        # For simplicity, assume constant damping ratio zeta = 0.01
        self.damping_ratio = 0.01
        
    def calculate_modal_force(self, pressure_distribution: np.ndarray, 
                             x_coords: np.ndarray, 
                             mode_index: int) -> float:
        """
        Calculate modal force for a given mode.
        
        Parameters:
            pressure_distribution: Pressure distribution on the hull surface (Pa)
            x_coords: x coordinates of pressure distribution points (m)
            mode_index: Mode index (0-based)
            
        Returns:
            float: Modal force (N)
        """
        # Modal force: F_i = integral(phi_i * p dS)
        # For a 1D beam approximation: F_i = integral(phi_i(x) * p(x) * B(x) dx)
        # where B(x) is the local beam width
        
        n = mode_index + 1  # Convert to 1-based mode number
        
        # Calculate mode shape values
        mode_shape_values = self.beam.mode_shape(n, x_coords)
        
        # Calculate local beam width (Wigley ship width varies with x)
        # B(x) = B * sqrt(1 - (2x/L)^2)
        dims = get_wigley_dimensions()
        B = dims["B"]
        local_width = B * np.sqrt(np.maximum(0, 1 - (2 * x_coords / self.L)**2))
        
        # Calculate modal force using numerical integration (trapezoidal rule)
        # F_i = integral(phi_i(x) * p(x) * B(x) dx)
        integrand = mode_shape_values * pressure_distribution * local_width
        modal_force = np.trapezoid(integrand, x_coords)
        
        return modal_force
    
    def calculate_modal_response(self, modal_force: float, mode_index: int, 
                                omega: float) -> float:
        """
        Calculate modal response for a given mode.
        
        Parameters:
            modal_force: Modal force (N)
            mode_index: Mode index (0-based)
            omega: Wave frequency (rad/s)
            
        Returns:
            float: Modal response (m)
        """
        n = mode_index + 1  # Convert to 1-based mode number
        
        # Natural frequency (rad/s)
        omega_n = 2 * np.pi * self.analytical_frequencies[n]
        
        # Modal mass (assumed to be 1 for normalized mode shapes)
        modal_mass = 1.0
        
        # Modal stiffness
        modal_stiffness = modal_mass * omega_n**2
        
        # Modal damping
        modal_damping = 2 * self.damping_ratio * modal_mass * omega_n
        
        # Modal response: R_i = F_i / (K_i - M_i * omega^2 + i * C_i * omega)
        # For simplicity, we calculate the magnitude
        denominator = np.sqrt((modal_stiffness - modal_mass * omega**2)**2 + 
                             (modal_damping * omega)**2)
        
        if denominator > 0:
            modal_response = modal_force / denominator
        else:
            modal_response = 0.0
        
        return modal_response
    
    def calculate_total_response(self, pressure_distribution: np.ndarray, 
                                x_coords: np.ndarray, 
                                omega: float) -> float:
        """
        Calculate total structural response.
        
        Parameters:
            pressure_distribution: Pressure distribution on the hull surface (Pa)
            x_coords: x coordinates of pressure distribution points (m)
            omega: Wave frequency (rad/s)
            
        Returns:
            float: Total structural response (m)
        """
        total_response = 0.0
        
        for mode_index in range(self.num_modes):
            # Calculate modal force
            modal_force = self.calculate_modal_force(pressure_distribution, x_coords, mode_index)
            
            # Calculate modal response
            modal_response = self.calculate_modal_response(modal_force, mode_index, omega)
            
            # Add to total response
            total_response += modal_response
        
        return total_response
    
    def check_modal_orthogonality(self, mode_shapes: list) -> float:
        """
        Check modal orthogonality.
        
        Parameters:
            mode_shapes: List of mode shape arrays
            
        Returns:
            float: Orthogonality error (should be close to 0 for orthogonal modes)
        """
        # Modal orthogonality: integral(phi_i * phi_j dx) = 0 for i != j
        # For discrete mode shapes: sum(phi_i * phi_j * dx) = 0 for i != j
        
        num_modes = len(mode_shapes)
        max_error = 0.0
        
        for i in range(num_modes):
            for j in range(i+1, num_modes):
                # Calculate cross-term
                cross_term = np.sum(mode_shapes[i] * mode_shapes[j])
                
                # Normalize by product of norms
                norm_i = np.linalg.norm(mode_shapes[i])
                norm_j = np.linalg.norm(mode_shapes[j])
                
                if norm_i > 0 and norm_j > 0:
                    error = abs(cross_term) / (norm_i * norm_j)
                    max_error = max(max_error, error)
        
        return max_error
