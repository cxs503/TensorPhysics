"""Mortar contact (Lagrange multiplier, no-penetration) + ice indentation.

Campaign node **P364W3-N01**.  Provides:

* :mod:`~tensorphysics.mortar_contact.fem2d` -- the 2-D plane-strain
  quadrilateral FEM kernel (stiffness, Winkler foundation);
* :mod:`~tensorphysics.mortar_contact.mortar` -- the mortar contact
  (Lagrange multiplier, saddle-point ``[K B^T; B 0]``, Uzawa iteration)
  between a deformable ice plate and a rigid cylindrical indenter;
* :mod:`~tensorphysics.mortar_contact.indentation` -- the ice-structure
  indentation benchmark (rigid cylinder into an ice plate on a Winkler
  foundation) with the Hertz closed-form comparison and the
  machine-checkable acceptance driver (C1..C4).
"""

from .fem2d import (
    PlaneStrainMesh,
    Quad2D,
    assemble_stiffness,
    plane_strain_C,
    winkler_foundation,
)
from .mortar import (
    ActiveSetSolver,
    CylindricalIndenter,
    MortarContact,
    UzawaSolver,
    mortar_matrix,
    solve_mortar_contact,
)
from .indentation import (
    IndentationBenchmark,
    IndentationResult,
    hertz_indentation,
    run_indentation_benchmark,
    simulate_indentation,
)

__all__ = [
    "PlaneStrainMesh",
    "Quad2D",
    "assemble_stiffness",
    "plane_strain_C",
    "winkler_foundation",
    "ActiveSetSolver",
    "CylindricalIndenter",
    "MortarContact",
    "UzawaSolver",
    "mortar_matrix",
    "solve_mortar_contact",
    "IndentationBenchmark",
    "IndentationResult",
    "hertz_indentation",
    "run_indentation_benchmark",
    "simulate_indentation",
]
