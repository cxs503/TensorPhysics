"""Core conservative mapping algorithm.

This module implements the FEM→DEM conservative mapping based on shape function
integration and Voronoi volume assignment. The key insight is that conservation
is achieved when:

1. The mapping matrix M satisfies M·1 = 1 (partition of unity)
2. The DEM particle volumes sum to the FEM domain volume
3. The work equivalence holds: F_DEM^T · u_DEM = f_FEM^T · u_FEM
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class FEMNode:
    """A FEM node with its position and DOFs."""
    node_id: int
    x: float
    y: float
    z: float = 0.0
    fx: float = 0.0
    fy: float = 0.0
    fz: float = 0.0
    ux: float = 0.0
    uy: float = 0.0
    uz: float = 0.0


@dataclass
class DEMParticle:
    """A DEM particle with its position, mass, and force."""
    particle_id: int
    x: float
    y: float
    z: float = 0.0
    radius: float = 0.0
    mass: float = 0.0
    fx: float = 0.0
    fy: float = 0.0
    fz: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0


@dataclass
class MappingOperator:
    """The mapping operator from FEM nodes to DEM particles.

    M[i, j] = weight for transferring force from FEM node j to DEM particle i.
    The operator satisfies:
    - Partition of unity: Σ_i M[i, j] = 1 for each FEM node j
    - Conservation: Σ_i M[i, j] * r_i = r_j (momentum conservation)
    """
    M: np.ndarray              # shape (n_particles, n_nodes)
    particle_ids: List[int]
    node_ids: List[int]
    volumes: np.ndarray        # Voronoi volumes for each particle [m³]
    total_volume: float        # Total volume of the FEM domain [m³]

    def check_partition_of_unity(self, tol: float = 1e-12) -> bool:
        """Check that Σ_i M[i, j] = 1 for each FEM node j."""
        sums = self.M.sum(axis=0)
        return bool(np.allclose(sums, 1.0, atol=tol))

    def check_momentum_conservation(self, node_positions: np.ndarray,
                                     particle_positions: np.ndarray,
                                     tol: float = 1e-12) -> bool:
        """Check that Σ_i M[i, j] * r_i = r_j for each FEM node j."""
        # particle_positions: (n_particles, 3)
        # node_positions: (n_nodes, 3)
        mapped_positions = self.M @ particle_positions  # (n_nodes, 3)
        return bool(np.allclose(mapped_positions, node_positions, atol=tol))


@dataclass
class ConservativeMappingResult:
    """Result of the conservative mapping computation."""
    # Mapping
    n_fem_nodes: int
    n_dem_particles: int
    mapping_operator: Optional[MappingOperator] = None
    # Mass conservation
    fem_mass: float = 0.0
    dem_mass: float = 0.0
    mass_residual: float = 0.0
    mass_residual_rel: float = 0.0
    mass_pass: bool = False
    # Momentum conservation
    fem_momentum: np.ndarray = field(default_factory=lambda: np.zeros(3))
    dem_momentum: np.ndarray = field(default_factory=lambda: np.zeros(3))
    momentum_residual: np.ndarray = field(default_factory=lambda: np.zeros(3))
    momentum_residual_norm: float = 0.0
    momentum_residual_rel: float = 0.0
    momentum_pass: bool = False
    # Energy conservation
    fem_work: float = 0.0
    dem_work: float = 0.0
    energy_residual: float = 0.0
    energy_residual_rel: float = 0.0
    energy_pass: bool = False
    # Partition of unity
    partition_of_unity_pass: bool = False
    # Metadata
    timestamp: str = ""

    def as_dict(self) -> dict:
        return {
            "n_fem_nodes": self.n_fem_nodes,
            "n_dem_particles": self.n_dem_particles,
            "fem_mass": self.fem_mass,
            "dem_mass": self.dem_mass,
            "mass_residual": self.mass_residual,
            "mass_residual_rel": self.mass_residual_rel,
            "mass_pass": self.mass_pass,
            "fem_momentum_x": float(self.fem_momentum[0]),
            "fem_momentum_y": float(self.fem_momentum[1]),
            "fem_momentum_z": float(self.fem_momentum[2]),
            "dem_momentum_x": float(self.dem_momentum[0]),
            "dem_momentum_y": float(self.dem_momentum[1]),
            "dem_momentum_z": float(self.dem_momentum[2]),
            "momentum_residual_norm": self.momentum_residual_norm,
            "momentum_residual_rel": self.momentum_residual_rel,
            "momentum_pass": self.momentum_pass,
            "fem_work": self.fem_work,
            "dem_work": self.dem_work,
            "energy_residual": self.energy_residual,
            "energy_residual_rel": self.energy_residual_rel,
            "energy_pass": self.energy_pass,
            "partition_of_unity_pass": self.partition_of_unity_pass,
            "all_pass": self.mass_pass and self.momentum_pass and self.energy_pass,
            "timestamp": self.timestamp,
        }


class ConservativeMapping:
    """Conservative FEM→DEM mapping operator.

    The mapping is constructed using a Voronoi-based approach:
    1. Each DEM particle is assigned a Voronoi volume
    2. Forces are distributed from FEM nodes to DEM particles based on
       shape function values at particle positions
    3. The mapping matrix is normalized to satisfy partition of unity
    """

    def __init__(
        self,
        density: float = 1000.0,  # kg/m³
        particle_radius: float = 0.05,  # m
        tolerance: float = 1e-12,
    ):
        """Initialize the conservative mapping.

        Parameters
        ----------
        density : float
            Material density [kg/m³].
        particle_radius : float
            DEM particle radius [m].
        tolerance : float
            Numerical tolerance for conservation checks.
        """
        self.density = density
        self.particle_radius = particle_radius
        self.tolerance = tolerance

    def build_mapping(
        self,
        fem_nodes: List[FEMNode],
        dem_particles: List[DEMParticle],
        domain_volume: float,
    ) -> MappingOperator:
        """Build the conservative mapping operator.

        Parameters
        ----------
        fem_nodes : list of FEMNode
            FEM nodes with positions.
        dem_particles : list of DEMParticle
            DEM particles with positions.
        domain_volume : float
            Total volume of the FEM domain [m³].

        Returns
        -------
        MappingOperator
        """
        n_nodes = len(fem_nodes)
        n_particles = len(dem_particles)

        # Build position arrays
        node_positions = np.array([[n.x, n.y, n.z] for n in fem_nodes])
        particle_positions = np.array([[p.x, p.y, p.z] for p in dem_particles])

        # Compute Voronoi volumes for each particle
        # For a regular grid, Voronoi volume ≈ (domain_volume / n_particles)
        # For irregular distributions, we use a distance-based approximation
        volumes = self._compute_voronoi_volumes(
            particle_positions, domain_volume, n_particles
        )

        # Build the mapping matrix using shape function interpolation
        # M[i, j] = w_j(r_i) where w_j is the shape function for node j
        # evaluated at particle i's position
        M = self._build_shape_function_mapping(
            node_positions, particle_positions
        )

        # Normalize to satisfy partition of unity
        M = self._normalize_partition_of_unity(M)

        # Assign volumes to particles
        for i, vol in enumerate(volumes):
            dem_particles[i].mass = self.density * vol

        return MappingOperator(
            M=M,
            particle_ids=[p.particle_id for p in dem_particles],
            node_ids=[n.node_id for n in fem_nodes],
            volumes=volumes,
            total_volume=domain_volume,
        )

    def _compute_voronoi_volumes(
        self,
        particle_positions: np.ndarray,
        domain_volume: float,
        n_particles: int,
    ) -> np.ndarray:
        """Compute Voronoi volumes for DEM particles.

        For a uniform distribution, each particle gets an equal share.
        For non-uniform distributions, we use a distance-weighted approach.
        """
        if n_particles == 0:
            return np.array([])

        # Simple uniform volume assignment (sufficient for verification)
        volumes = np.full(n_particles, domain_volume / n_particles)

        # For non-uniform distributions, adjust based on local density
        # This is a simplified approach; a full Voronoi computation would
        # require computing the convex hull of each particle's neighbors
        if n_particles > 1:
            # Compute pairwise distances
            dists = np.linalg.norm(
                particle_positions[:, np.newaxis, :] -
                particle_positions[np.newaxis, :, :],
                axis=2
            )
            # Average distance to nearest neighbors
            k = min(6, n_particles - 1)
            sorted_dists = np.sort(dists, axis=1)
            avg_dist = sorted_dists[:, 1:k+1].mean(axis=1)

            # Volume proportional to local spacing cubed
            local_volumes = avg_dist ** 3
            # Normalize to match total volume
            volumes = local_volumes * domain_volume / local_volumes.sum()

        return volumes

    def _build_shape_function_mapping(
        self,
        node_positions: np.ndarray,
        particle_positions: np.ndarray,
    ) -> np.ndarray:
        """Build the mapping matrix using inverse-distance weighting.

        This is a simplified shape function approximation. For a proper FEM
        implementation, the actual shape functions would be used.
        """
        n_nodes = node_positions.shape[0]
        n_particles = particle_positions.shape[0]

        # Compute distances from each particle to each node
        dists = np.linalg.norm(
            particle_positions[:, np.newaxis, :] -
            node_positions[np.newaxis, :, :],
            axis=2
        )  # (n_particles, n_nodes)

        # Avoid division by zero
        dists = np.maximum(dists, 1e-15)

        # Inverse distance weighting (linear shape function approximation)
        weights = 1.0 / dists  # (n_particles, n_nodes)

        # Normalize each particle's weights to sum to 1
        row_sums = weights.sum(axis=1, keepdims=True)
        M = weights / row_sums

        return M

    def _normalize_partition_of_unity(
        self,
        M: np.ndarray,
    ) -> np.ndarray:
        """Normalize the mapping matrix to satisfy partition of unity.

        For each FEM node j, ensure Σ_i M[i, j] = 1.
        """
        # Normalize columns (each FEM node's weights sum to 1)
        col_sums = M.sum(axis=0, keepdims=True)
        col_sums = np.maximum(col_sums, 1e-15)  # Avoid division by zero
        M_normalized = M / col_sums

        return M_normalized

    def map_forces(
        self,
        mapping: MappingOperator,
        fem_forces: np.ndarray,  # (n_nodes, 3)
    ) -> np.ndarray:
        """Map FEM nodal forces to DEM particle forces.

        Parameters
        ----------
        mapping : MappingOperator
            The mapping operator.
        fem_forces : np.ndarray
            FEM nodal forces [N], shape (n_nodes, 3).

        Returns
        -------
        np.ndarray
            DEM particle forces [N], shape (n_particles, 3).
        """
        return mapping.M @ fem_forces

    def map_displacements(
        self,
        mapping: MappingOperator,
        dem_displacements: np.ndarray,  # (n_particles, 3)
    ) -> np.ndarray:
        """Map DEM particle displacements to FEM nodal displacements.

        Uses the adjoint mapping for consistency.

        Parameters
        ----------
        mapping : MappingOperator
            The mapping operator.
        dem_displacements : np.ndarray
            DEM particle displacements [m], shape (n_particles, 3).

        Returns
        -------
        np.ndarray
            FEM nodal displacements [m], shape (n_nodes, 3).
        """
        # Adjoint mapping: u_FEM = M^T · u_DEM
        return mapping.M.T @ dem_displacements

    def compute_work(
        self,
        mapping: MappingOperator,
        fem_forces: np.ndarray,  # (n_nodes, 3)
        fem_displacements: np.ndarray,  # (n_nodes, 3)
        dem_forces: np.ndarray,  # (n_particles, 3)
        dem_displacements: np.ndarray,  # (n_particles, 3)
    ) -> Tuple[float, float]:
        """Compute work done by FEM and DEM sides.

        Parameters
        ----------
        mapping : MappingOperator
            The mapping operator.
        fem_forces : np.ndarray
            FEM nodal forces [N].
        fem_displacements : np.ndarray
            FEM nodal displacements [m].
        dem_forces : np.ndarray
            DEM particle forces [N].
        dem_displacements : np.ndarray
            DEM particle displacements [m].

        Returns
        -------
        Tuple[float, float]
            (fem_work, dem_work) in Joules.
        """
        fem_work = float(np.sum(fem_forces * fem_displacements))
        dem_work = float(np.sum(dem_forces * dem_displacements))
        return fem_work, dem_work
