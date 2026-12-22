"""
Hydroelasticity verification module for TensorPhysics.

This module provides tools for hydroelasticity verification of Wigley ship
using BEM potential flow, FEM structural analysis, and analytical solutions.
"""

from .wigley_geometry import wigley_hull, get_wigley_dimensions
from .bem_solver import WigleyBEMSolver
from .fem_solver import WigleyFEMSolver
from .analytical import TimoshenkoBeam
from .coupling import ModalInterface
from .verification import HydroelasticityVerifier

__all__ = [
    "wigley_hull",
    "get_wigley_dimensions",
    "WigleyBEMSolver",
    "WigleyFEMSolver",
    "TimoshenkoBeam",
    "ModalInterface",
    "HydroelasticityVerifier",
]
