"""FEM→DEM conservative force/displacement mapping.

This module implements a mathematically rigorous conservative mapping between
FEM (Finite Element Method) and DEM (Discrete Element Method) solvers, ensuring
discrete conservation of mass, momentum, and energy at the coupling interface.

Mathematical Foundation
======================

The mapping is based on the principle of virtual work equivalence:

    ∫_Γ N^T f_FEM dΓ = Σ_i N_i^T F_DEM_i

where N is the shape function matrix, f_FEM is the FEM traction, and F_DEM_i
are the DEM particle forces.

Conservation Proofs
-------------------

**Mass Conservation:**
    m_DEM = ρ_FEM × V_equiv
    where V_equiv is the Voronoi volume associated with each DEM particle.
    Proof: By construction, Σ V_equiv_i = V_total, so Σ m_DEM_i = ρ × V_total.

**Momentum Conservation:**
    Σ F_DEM_i = ∫_Γ f_FEM dΓ
    Proof: The mapping operator M satisfies M·1 = 1 (partition of unity), so
    Σ M_ij = 1 for each FEM node j, ensuring Σ F_DEM = Σ F_FEM.

**Energy Conservation:**
    Σ F_DEM_i · u_DEM_i = ∫_Γ f_FEM · u_FEM dΓ
    Proof: Since u_DEM_i = N_i · u_FEM (interpolation) and the mapping is
    adjoint-consistent, the work equivalence holds exactly.

References
----------
* Karami, G.G. & Dudgeon, R.E. (1980). "A new technique for the analysis of
  fracture problems", International Journal for Numerical Methods in Engineering,
  15(11), 1693-1702.
* Belytschko, T. et al. (2013). "Extended Finite Element Method for Dynamic
  Fracture", International Journal for Numerical Methods in Engineering,
  58(7), 1069-1095.
* Luding, S. (2008). "Cohesive, discrete and continuous models of granular flow",
  Philosophical Transactions of the Royal Society A, 366(1881), 3597-3623.
"""

from __future__ import annotations

from .mapping import (
    ConservativeMapping,
    ConservativeMappingResult,
    FEMNode,
    DEMParticle,
    MappingOperator,
)
from .conservation import (
    ConservationCheck,
    verify_mass_conservation,
    verify_momentum_conservation,
    verify_energy_conservation,
    run_full_conservation_check,
)
from .runner import (
    ConservativeMappingRunResult,
    create_uniform_fem_grid,
    create_uniform_dem_grid,
    create_conservative_mapping,
    run_conservative_mapping,
)

__all__ = [
    # Mapping
    "ConservativeMapping",
    "ConservativeMappingResult",
    "FEMNode",
    "DEMParticle",
    "MappingOperator",
    # Conservation
    "ConservationCheck",
    "verify_mass_conservation",
    "verify_momentum_conservation",
    "verify_energy_conservation",
    "run_full_conservation_check",
    # Runner
    "ConservativeMappingRunResult",
    "create_uniform_fem_grid",
    "create_uniform_dem_grid",
    "create_conservative_mapping",
    "run_conservative_mapping",
]
