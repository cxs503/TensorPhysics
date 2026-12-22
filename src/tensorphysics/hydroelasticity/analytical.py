"""
Timoshenko beam analytical solution for Wigley ship bending.

This module provides analytical solutions for natural frequencies and mode shapes
of a simply supported Timoshenko beam.
"""

import numpy as np


class TimoshenkoBeam:
    """
    Timoshenko beam analytical solution.
    """
    
    def __init__(self, L: float = None, E: float = None, G: float = None, 
                 I: float = None, A: float = None, rho: float = None, 
                 kappa: float = None):
        """
        Initialize the Timoshenko beam.
        
        Parameters:
            L: Length (m)
            E: Young's modulus (Pa)
            G: Shear modulus (Pa)
            I: Area moment of inertia (m^4)
            A: Cross-sectional area (m^2)
            rho: Material density (kg/m^3)
            kappa: Shear correction factor (typically 5/6 for rectangular section)
        """
        if L is None:
            dims = get_wigley_dimensions()
            L = dims["L"]
        
        if E is None:
            E = 2.1e11  # Young's modulus for steel (Pa)
        if G is None:
            G = E / (2 * (1 + 0.3))  # Shear modulus (Poisson's ratio = 0.3)
        if I is None:
            dims = get_wigley_dimensions()
            B = dims["B"]
            T = dims["T"]
            B_eff = B * 0.8
            T_eff = T * 0.8
            I = B_eff * T_eff**3 / 12.0
        if A is None:
            dims = get_wigley_dimensions()
            B = dims["B"]
            T = dims["T"]
            B_eff = B * 0.8
            T_eff = T * 0.8
            A = B_eff * T_eff
        if rho is None:
            rho = 7850.0  # Density for steel (kg/m^3)
        if kappa is None:
            kappa = 5.0 / 6.0  # Shear correction factor for rectangular section
        
        self.L = L
        self.E = E
        self.G = G
        self.I = I
        self.A = A
        self.rho = rho
        self.kappa = kappa
        
    def natural_frequency(self, n: int = 1) -> float:
        """
        Calculate natural frequency for mode n.
        
        Parameters:
            n: Mode number (1, 2, 3, ...)
            
        Returns:
            float: Natural frequency (Hz)
        """
        # Timoshenko beam natural frequency equation:
        # omega_n^2 = (n*pi/L)^2 * (EI/rho*A) / (1 + (n*pi/L)^2 * EI/(kappa*G*A))
        # This is an approximation; the exact solution requires solving a transcendental equation
        
        # For simply supported Timoshenko beam, the natural frequency is:
        # omega_n = (n*pi/L)^2 * sqrt(EI/rho/A) * sqrt(1 / (1 + (n*pi/L)^2 * EI/(kappa*G*A)))
        
        k_n = n * np.pi / self.L
        EI_over_rhoA = self.E * self.I / (self.rho * self.A)
        shear_term = (k_n**2) * (self.E * self.I) / (self.kappa * self.G * self.A)
        
        omega_n = k_n**2 * np.sqrt(EI_over_rhoA / (1 + shear_term))
        
        # Convert to Hz
        f_n = omega_n / (2 * np.pi)
        
        return f_n
    
    def mode_shape(self, n: int, x: float) -> float:
        """
        Calculate mode shape value at position x.
        
        Parameters:
            n: Mode number (1, 2, 3, ...)
            x: Position along the beam (m)
            
        Returns:
            float: Mode shape value
        """
        # For simply supported Timoshenko beam, the mode shape is:
        # phi_n(x) = sin(n*pi*x/L)
        # Note: This is the same as Euler-Bernoulli beam for simply supported boundary conditions
        
        return np.sin(n * np.pi * x / self.L)
    
    def mode_shape_derivative(self, n: int, x: float) -> float:
        """
        Calculate mode shape derivative at position x.
        
        Parameters:
            n: Mode number (1, 2, 3, ...)
            x: Position along the beam (m)
            
        Returns:
            float: Mode shape derivative
        """
        # d/dx[sin(n*pi*x/L)] = (n*pi/L) * cos(n*pi*x/L)
        return (n * np.pi / self.L) * np.cos(n * np.pi * x / self.L)


def get_wigley_dimensions() -> dict:
    """
    Get standard Wigley ship dimensions for verification.
    
    Returns:
        dict: Dictionary containing ship dimensions
    """
    return {
        "L": 1.0,  # Length (m)
        "B": 0.16,  # Beam (m)
        "T": 0.08,  # Draft (m)
        "Cb": 0.5,  # Block coefficient (approximate for Wigley)
    }
