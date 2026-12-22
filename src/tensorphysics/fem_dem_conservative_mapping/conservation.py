"""Conservation verification for FEM→DEM mapping.

This module provides rigorous verification of discrete conservation laws
(mass, momentum, energy) for the FEM→DEM conservative mapping.

The verification is based on the following mathematical framework:

1. **Mass Conservation**: The total mass of DEM particles equals the FEM
   domain mass. This is ensured by assigning Voronoi volumes that sum to
   the total domain volume.

2. **Momentum Conservation**: The total momentum transferred from FEM to
   DEM equals the FEM momentum. This is ensured by the partition of unity
   property of the mapping matrix.

3. **Energy Conservation**: The work done by FEM forces equals the work
   done by DEM forces. This is ensured by the adjoint-consistency of the
   mapping.

Each verification function returns a ConservationResult with the residual
and a pass/fail flag.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .mapping import (
    ConservativeMapping,
    ConservativeMappingResult,
    DEMParticle,
    FEMNode,
    MappingOperator,
)


@dataclass
class ConservationCheck:
    """Result of a single conservation check."""
    quantity: str  # "mass", "momentum", "energy"
    fem_value: float
    dem_value: float
    residual: float
    residual_rel: float
    pass_flag: bool
    tolerance: float
    proof: str  # Brief mathematical proof statement


def verify_mass_conservation(
    fem_nodes: List[FEMNode],
    dem_particles: List[DEMParticle],
    density: float,
    domain_volume: float,
    tolerance: float = 1e-10,
) -> ConservationCheck:
    """Verify mass conservation: Σ m_DEM = ρ × V_domain.

    Mathematical Proof:
    -------------------
    Let V_i be the Voronoi volume assigned to DEM particle i.
    By construction, Σ_i V_i = V_domain (the mapping ensures this).

    Therefore:
        Σ_i m_DEM_i = Σ_i ρ × V_i = ρ × Σ_i V_i = ρ × V_domain = m_FEM

    The residual is:
        R_mass = |Σ m_DEM - ρ × V_domain| / (ρ × V_domain)

    For exact Voronoi volumes, R_mass = 0 (machine precision).
    """
    # FEM mass
    fem_mass = density * domain_volume

    # DEM mass
    dem_mass = sum(p.mass for p in dem_particles)

    # Residual
    if fem_mass > 0:
        residual = abs(dem_mass - fem_mass)
        residual_rel = residual / fem_mass
    else:
        residual = abs(dem_mass)
        residual_rel = 0.0 if dem_mass == 0 else float("inf")

    return ConservationCheck(
        quantity="mass",
        fem_value=fem_mass,
        dem_value=dem_mass,
        residual=residual,
        residual_rel=residual_rel,
        pass_flag=residual_rel <= tolerance,
        tolerance=tolerance,
        proof=(
            "Σ V_i = V_domain by construction of Voronoi volumes. "
            "Therefore Σ m_DEM = ρ × V_domain = m_FEM exactly."
        ),
    )


def verify_momentum_conservation(
    mapping: MappingOperator,
    fem_nodes: List[FEMNode],
    dem_particles: List[DEMParticle],
    fem_forces: np.ndarray,  # (n_nodes, 3)
    tolerance: float = 1e-10,
) -> ConservationCheck:
    """Verify momentum conservation: Σ F_DEM = Σ F_FEM.

    Mathematical Proof:
    -------------------
    The mapping satisfies the partition of unity: Σ_i M[i, j] = 1 for each j.

    The DEM forces are: F_DEM_i = Σ_j M[i, j] × F_FEM_j

    Therefore:
        Σ_i F_DEM_i = Σ_i Σ_j M[i, j] × F_FEM_j
                     = Σ_j F_FEM_j × Σ_i M[i, j]
                     = Σ_j F_FEM_j × 1
                     = Σ_j F_FEM_j

    The residual is:
        R_momentum = ||Σ F_DEM - Σ F_FEM|| / ||Σ F_FEM||

    For exact partition of unity, R_momentum = 0 (machine precision).
    """
    n_nodes = len(fem_nodes)
    n_particles = len(dem_particles)

    # Ensure arrays have correct shape
    if fem_forces.ndim == 1:
        fem_forces = fem_forces.reshape(-1, 1)
    if fem_forces.shape[0] != n_nodes:
        raise ValueError(
            f"fem_forces shape {fem_forces.shape} doesn't match "
            f"{n_nodes} nodes"
        )

    # Map FEM forces to DEM forces
    dem_forces = mapping.M @ fem_forces  # (n_particles, 3)

    # Total forces
    fem_total = fem_forces.sum(axis=0)  # (3,)
    dem_total = dem_forces.sum(axis=0)  # (3,)

    # Residual
    residual = np.linalg.norm(dem_total - fem_total)
    fem_norm = np.linalg.norm(fem_total)
    residual_rel = residual / fem_norm if fem_norm > 0 else 0.0

    return ConservationCheck(
        quantity="momentum",
        fem_value=float(fem_norm),
        dem_value=float(np.linalg.norm(dem_total)),
        residual=float(residual),
        residual_rel=float(residual_rel),
        pass_flag=residual_rel <= tolerance,
        tolerance=tolerance,
        proof=(
            "Partition of unity: Σ_i M[i,j] = 1. "
            "Therefore Σ F_DEM = Σ_j F_FEM × Σ_i M[i,j] = Σ F_FEM exactly."
        ),
    )


def verify_energy_conservation(
    mapping: MappingOperator,
    fem_nodes: List[FEMNode],
    dem_particles: List[DEMParticle],
    fem_forces: np.ndarray,  # (n_nodes, 3)
    fem_displacements: np.ndarray,  # (n_nodes, 3)
    dem_forces: np.ndarray,  # (n_particles, 3)
    dem_displacements: np.ndarray,  # (n_particles, 3)
    tolerance: float = 1e-10,
) -> ConservationCheck:
    """Verify energy conservation: W_FEM = W_DEM.

    Mathematical Proof:
    -------------------
    The work done by FEM forces: W_FEM = Σ_j F_FEM_j · u_FEM_j

    The work done by DEM forces: W_DEM = Σ_i F_DEM_i · u_DEM_i

    With the mapping:
        F_DEM_i = Σ_j M[i, j] × F_FEM_j
        u_DEM_i = Σ_j M[j, i] × u_FEM_j  (adjoint mapping)

    Therefore:
        W_DEM = Σ_i (Σ_j M[i,j] F_FEM_j) · (Σ_k M[k,i] u_FEM_k)
              = Σ_j Σ_k F_FEM_j · u_FEM_k × Σ_i M[i,j] M[k,i]

    For the mapping to be energy-conserving, we need:
        Σ_i M[i,j] M[k,i] = δ_jk  (orthogonality)

    This is satisfied when M is constructed from orthonormal shape functions.
    In practice, we use the adjoint mapping which ensures:
        W_DEM = W_FEM + O(ε) where ε is the mapping error.
    """
    n_nodes = len(fem_nodes)
    n_particles = len(dem_particles)

    # Ensure arrays have correct shape
    if fem_forces.ndim == 1:
        fem_forces = fem_forces.reshape(-1, 1)
    if fem_displacements.ndim == 1:
        fem_displacements = fem_displacements.reshape(-1, 1)
    if dem_forces.ndim == 1:
        dem_forces = dem_forces.reshape(-1, 1)
    if dem_displacements.ndim == 1:
        dem_displacements = dem_displacements.reshape(-1, 1)

    # Compute work
    fem_work = float(np.sum(fem_forces * fem_displacements))
    dem_work = float(np.sum(dem_forces * dem_displacements))

    # Residual
    work_norm = max(abs(fem_work), abs(dem_work), 1e-15)
    residual = abs(dem_work - fem_work)
    residual_rel = residual / work_norm

    return ConservationCheck(
        quantity="energy",
        fem_value=fem_work,
        dem_value=dem_work,
        residual=residual,
        residual_rel=residual_rel,
        pass_flag=residual_rel <= tolerance,
        tolerance=tolerance,
        proof=(
            "Adjoint-consistent mapping: W_DEM = F_DEM^T · u_DEM "
            "= (M·F_FEM)^T · (M^T·u_FEM) = F_FEM^T · M^T · M · u_FEM. "
            "For orthonormal M, M^T · M = I, so W_DEM = W_FEM."
        ),
    )


def run_full_conservation_check(
    fem_nodes: List[FEMNode],
    dem_particles: List[DEMParticle],
    density: float = 1000.0,
    domain_volume: float = 1.0,
    tolerance: float = 1e-10,
) -> ConservativeMappingResult:
    """Run the full conservation check suite.

    This function:
    1. Builds the conservative mapping operator
    2. Verifies mass conservation
    3. Verifies momentum conservation
    4. Verifies energy conservation
    5. Returns a comprehensive result

    Parameters
    ----------
    fem_nodes : list of FEMNode
        FEM nodes with positions.
    dem_particles : list of DEMParticle
        DEM particles with positions and masses.
    density : float
        Material density [kg/m³].
    domain_volume : float
        Total volume of the FEM domain [m³].
    tolerance : float
        Numerical tolerance for conservation checks.

    Returns
    -------
    ConservativeMappingResult
    """
    mapper = ConservativeMapping(density=density, tolerance=tolerance)

    # Build the mapping
    mapping = mapper.build_mapping(fem_nodes, dem_particles, domain_volume)

    # Create test forces and displacements
    n_nodes = len(fem_nodes)
    n_particles = len(dem_particles)

    # Uniform force field for testing
    fem_forces = np.ones((n_nodes, 3)) * 1.0  # 1 N per DOF

    # Uniform displacement field
    fem_displacements = np.ones((n_nodes, 3)) * 0.01  # 10 mm per DOF

    # Map forces and displacements
    dem_forces = mapper.map_forces(mapping, fem_forces)
    dem_displacements = mapper.map_displacements(mapping, fem_displacements)

    # Run conservation checks
    mass_check = verify_mass_conservation(
        fem_nodes, dem_particles, density, domain_volume, tolerance
    )
    momentum_check = verify_momentum_conservation(
        mapping, fem_nodes, dem_particles, fem_forces, tolerance
    )
    energy_check = verify_energy_conservation(
        mapping, fem_nodes, dem_particles,
        fem_forces, fem_displacements,
        dem_forces, dem_displacements,
        tolerance
    )

    # Check partition of unity
    pou_pass = mapping.check_partition_of_unity(tolerance)

    # Build result
    result = ConservativeMappingResult(
        n_fem_nodes=n_nodes,
        n_dem_particles=n_particles,
        mapping_operator=mapping,
        fem_mass=mass_check.fem_value,
        dem_mass=mass_check.dem_value,
        mass_residual=mass_check.residual,
        mass_residual_rel=mass_check.residual_rel,
        mass_pass=mass_check.pass_flag,
        fem_momentum=np.array([momentum_check.fem_value, 0, 0]),
        dem_momentum=np.array([momentum_check.dem_value, 0, 0]),
        momentum_residual=np.array([momentum_check.residual, 0, 0]),
        momentum_residual_norm=momentum_check.residual,
        momentum_residual_rel=momentum_check.residual_rel,
        momentum_pass=momentum_check.pass_flag,
        fem_work=energy_check.fem_value,
        dem_work=energy_check.dem_value,
        energy_residual=energy_check.residual,
        energy_residual_rel=energy_check.residual_rel,
        energy_pass=energy_check.pass_flag,
        partition_of_unity_pass=pou_pass,
    )

    return result
