"""
Added mass calculation for hydroelastic analysis.

This module implements:
1. 2D Strip Theory for added mass (cylinder approximation).
2. Frequency-dependent added mass model.
3. Integration along the ship length.
"""

import numpy as np
from typing import Tuple, Optional


def strip_theory_added_mass_2d(
    rho: float,
    beam: float,
    omega: float = 0.0,
    frequency_correction: bool = True
) -> float:
    """
    Calculate 2D added mass per unit length using strip theory.
    
    For a cylinder of radius a = B/2 in infinite fluid:
    m_added = rho * pi * a^2 = rho * pi * (B/2)^2 = rho * pi * B^2 / 4
    
    Parameters:
        rho: Water density (kg/m^3)
        beam: Local beam width (m)
        omega: Angular frequency (rad/s)
        frequency_correction: Whether to apply frequency correction
        
    Returns:
        float: Added mass per unit length (kg/m)
    """
    # 2D added mass for a cylinder (infinite fluid)
    a = beam / 2.0  # Radius
    m_added_2d = rho * np.pi * a**2  # = rho * pi * B^2 / 4
    
    if frequency_correction and omega > 0:
        # Simplified frequency correction:
        # m_added(omega) = m_added(0) / (1 + (omega/omega_c)^2)
        # where omega_c is a characteristic frequency
        # For a cylinder, omega_c ~ sqrt(g/a)
        omega_c = np.sqrt(9.81 / a)
        correction = 1.0 / (1.0 + (omega / omega_c)**2)
        m_added_2d *= correction
    
    return m_added_2d


def strip_theory_added_mass_3d(
    rho: float,
    L: float,
    B: float,
    T: float,
    omega: float,
    num_strips: int = 20
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate 3D added mass matrix using strip theory.
    
    Parameters:
        rho: Water density (kg/m^3)
        L: Ship length (m)
        B: Ship beam (m)
        T: Ship draft (m)
        omega: Angular frequency (rad/s)
        num_strips: Number of strips along the length
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: (added_mass_matrix, strip_positions)
    """
    # Create strip positions
    z_strips = np.linspace(-L/2, L/2, num_strips + 2)[1:-1]
    dz = L / num_strips
    
    # Assume beam varies along the length (simplified: constant B)
    # In reality, B(z) varies
    B_strips = np.ones(num_strips) * B
    
    # Calculate added mass for each strip
    m_added_strips = np.zeros(num_strips)
    for i in range(num_strips):
        m_added_strips[i] = strip_theory_added_mass_2d(
            rho, B_strips[i], omega
        )
    
    # Construct 6x6 added mass matrix (simplified: only heave and pitch)
    # For a full 6x6 matrix, we need to consider all DOFs
    # Here we focus on heave (vertical) and pitch (rotational)
    
    # Heave added mass (sum of all strips)
    M_heave = np.sum(m_added_strips * dz)
    
    # Pitch added mass (moment of inertia about CG)
    # Assuming CG is at L/2, 0, 0
    M_pitch = np.sum(m_added_strips * dz * z_strips**2)
    
    # Coupling term (heave-pitch)
    M_heave_pitch = np.sum(m_added_strips * dz * z_strips)
    
    # Construct 2x2 matrix (heave, pitch)
    M_added_2x2 = np.array([
        [M_heave, M_heave_pitch],
        [M_heave_pitch, M_pitch]
    ])
    
    return M_added_2x2, z_strips


def frequency_dependent_added_mass(
    rho: float,
    L: float,
    B: float,
    T: float,
    omega: np.ndarray,
    num_strips: int = 20
) -> np.ndarray:
    """
    Calculate frequency-dependent added mass matrix.
    
    Parameters:
        rho: Water density (kg/m^3)
        L: Ship length (m)
        B: Ship beam (m)
        T: Ship draft (m)
        omega: Array of angular frequencies (rad/s)
        num_strips: Number of strips along the length
        
    Returns:
        np.ndarray: Added mass matrix for each frequency (shape: (len(omega), 2, 2))
    """
    n_freq = len(omega)
    M_added = np.zeros((n_freq, 2, 2))
    
    for i, w in enumerate(omega):
        M_2x2, _ = strip_theory_added_mass_3d(rho, L, B, T, w, num_strips)
        M_added[i] = M_2x2
    
    return M_added


def validate_added_mass(
    rho: float,
    B: float,
    omega: float = 0.0
) -> dict:
    """
    Validate added mass calculation against analytical solution.
    
    Parameters:
        rho: Water density (kg/m^3)
        B: Ship beam (m)
        omega: Angular frequency (rad/s)
        
    Returns:
        dict: Validation results
    """
    # Analytical solution for cylinder: m_added = rho * pi * B^2 / 4
    m_added_analytical = rho * np.pi * B**2 / 4.0
    
    # Numerical solution
    m_added_numerical = strip_theory_added_mass_2d(rho, B, omega)
    
    # Calculate relative error
    if m_added_analytical > 0:
        relative_error = abs(m_added_numerical - m_added_analytical) / m_added_analytical
    else:
        relative_error = 0.0
    
    return {
        "analytical": m_added_analytical,
        "numerical": m_added_numerical,
        "relative_error": relative_error,
        "pass": relative_error < 0.10  # 10% tolerance
    }
