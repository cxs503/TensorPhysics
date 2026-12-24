"""
Hydroelastic response analysis module for TensorPhysics.

This module provides tools for hydroelastic response analysis of ship structures,
including:
1. Added mass calculation (Strip theory / BEM).
2. Wet modal analysis (coupled eigenvalue problem).
3. Hydroelastic RAO calculation.
"""

from .added_mass import (
    strip_theory_added_mass_2d,
    strip_theory_added_mass_3d,
    frequency_dependent_added_mass,
    validate_added_mass,
)
from .wet_modal import HydroelasticBeam
from .rao_struct import HydroelasticRAO

__all__ = [
    "strip_theory_added_mass_2d",
    "strip_theory_added_mass_3d",
    "frequency_dependent_added_mass",
    "validate_added_mass",
    "HydroelasticBeam",
    "HydroelasticRAO",
]
