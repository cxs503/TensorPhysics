"""
FEM structural solver for Wigley ship using TensorFEM.

This module calculates bending modes of the ship hull beam.
"""

import numpy as np
import tensorfem as tfem
from tensorfem.modal import simply_supported_beam_modes, simply_supported_exact_angular_frequency

from .wigley_geometry import get_wigley_dimensions


class WigleyFEMSolver:
    """
    FEM solver for Wigley ship structural modes.
    """
    
    def __init__(self, L: float = None, B: float = None, T: float = None, 
                 E: float = None, rho: float = None, I: float = None, A: float = None):
        """
        Initialize the FEM solver.
        
        Parameters:
            L: Length between perpendiculars (m)
            B: Beam (width) (m)
            T: Draft (m)
            E: Young's modulus (Pa)
            rho: Material density (kg/m^3)
            I: Area moment of inertia (m^4)
            A: Cross-sectional area (m^2)
        """
        if L is None:
            dims = get_wigley_dimensions()
            L = dims["L"]
            B = dims["B"]
            T = dims["T"]
        
        self.L = L
        self.B = B if B is not None else get_wigley_dimensions()["B"]
        self.T = T if T is not None else get_wigley_dimensions()["T"]
        
        # Material properties (steel)
        if E is None:
            E = 2.1e11  # Young's modulus for steel (Pa)
        if rho is None:
            rho = 7850.0  # Density for steel (kg/m^3)
        
        self.E = E
        self.rho = rho
        
        # Cross-sectional properties
        # For a Wigley ship, the cross-section varies along the length
        # For simplicity, we'll use an equivalent constant cross-section
        if I is None:
            # Equivalent moment of inertia for a rectangular section
            # B_eff and T_eff are effective dimensions
            B_eff = self.B * 0.8  # Effective beam
            T_eff = self.T * 0.8  # Effective draft
            I = B_eff * T_eff**3 / 12.0
        if A is None:
            B_eff = self.B * 0.8
            T_eff = self.T * 0.8
            A = B_eff * T_eff
        
        self.I = I
        self.A = A
        
        # Calculate EI and rhoA
        self.EI = E * I
        self.rhoA = rho * A
        
    def calculate_modes(self, num_modes: int = 5) -> dict:
        """
        Calculate natural frequencies and mode shapes.
        
        Parameters:
            num_modes: Number of modes to calculate
            
        Returns:
            dict: Dictionary containing natural frequencies and mode shapes
        """
        # Use TensorFEM's simply_supported_beam_modes function
        # This uses Euler-Bernoulli beam theory
        result = simply_supported_beam_modes(
            length=self.L,
            elements=20,  # Number of elements
            EI=self.EI,
            rho_a=self.rhoA,
            modes=num_modes,
        )
        
        # Extract natural frequencies (Hz)
        natural_frequencies = result.frequencies_hz
        
        # Extract mode shapes
        mode_shapes = {}
        for i in range(num_modes):
            mode_shapes[i] = {
                "frequency": natural_frequencies[i],
                "mode_shape": result.modes[:, i],
                "eigenvalue": result.angular_frequencies[i]**2,
            }
        
        return mode_shapes
    
    def get_analytical_frequencies(self, num_modes: int = 5) -> dict:
        """
        Calculate analytical natural frequencies using Euler-Bernoulli beam theory.
        
        Parameters:
            num_modes: Number of modes to calculate
            
        Returns:
            dict: Dictionary containing analytical natural frequencies
        """
        analytical_frequencies = {}
        for n in range(1, num_modes + 1):
            omega_n = simply_supported_exact_angular_frequency(n, self.L, self.EI, self.rhoA)
            f_n = omega_n / (2 * np.pi)
            analytical_frequencies[n] = f_n
        
        return analytical_frequencies
    
    def get_mode_shape_at_x(self, mode_index: int, x: float) -> float:
        """
        Get mode shape value at a specific x coordinate.
        
        Parameters:
            mode_index: Mode index
            x: x coordinate
            
        Returns:
            float: Mode shape value
        """
        # For a simply supported beam, mode shape is sin(n*pi*x/L)
        n = mode_index + 1
        mode_value = np.sin(n * np.pi * x / self.L)
        
        return mode_value
