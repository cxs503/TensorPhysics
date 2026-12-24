"""Runner for FEM→DEM conservative mapping verification.

This module provides the main entry point for running the conservative
mapping verification suite. It creates test cases, runs the mapping,
and returns comprehensive results.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np

from .mapping import (
    ConservativeMapping,
    ConservativeMappingResult,
    DEMParticle,
    FEMNode,
    MappingOperator,
)
from .conservation import (
    ConservationCheck,
    verify_mass_conservation,
    verify_momentum_conservation,
    verify_energy_conservation,
    run_full_conservation_check,
)


@dataclass
class ConservativeMappingRunResult:
    """Complete result of a conservative mapping run."""
    # Test case parameters
    n_fem_nodes: int
    n_dem_particles: int
    domain_volume: float
    density: float
    particle_radius: float
    # Conservation results
    mass_check: Optional[ConservationCheck] = None
    momentum_check: Optional[ConservationCheck] = None
    energy_check: Optional[ConservationCheck] = None
    # Mapping quality
    partition_of_unity_residual: float = 0.0
    mapping_condition_number: float = 0.0
    # Overall pass/fail
    all_pass: bool = False
    # Metadata
    timestamp: str = ""
    run_id: str = ""

    def as_dict(self) -> dict:
        return {
            "n_fem_nodes": self.n_fem_nodes,
            "n_dem_particles": self.n_dem_particles,
            "domain_volume_m3": self.domain_volume,
            "density_kg_m3": self.density,
            "particle_radius_m": self.particle_radius,
            "mass_residual": self.mass_check.residual if self.mass_check else None,
            "mass_residual_rel": self.mass_check.residual_rel if self.mass_check else None,
            "mass_pass": self.mass_check.pass_flag if self.mass_check else None,
            "momentum_residual": self.momentum_check.residual if self.momentum_check else None,
            "momentum_residual_rel": self.momentum_check.residual_rel if self.momentum_check else None,
            "momentum_pass": self.momentum_check.pass_flag if self.momentum_check else None,
            "energy_residual": self.energy_check.residual if self.energy_check else None,
            "energy_residual_rel": self.energy_check.residual_rel if self.energy_check else None,
            "energy_pass": self.energy_check.pass_flag if self.energy_check else None,
            "partition_of_unity_residual": self.partition_of_unity_residual,
            "mapping_condition_number": self.mapping_condition_number,
            "all_pass": self.all_pass,
            "timestamp": self.timestamp,
            "run_id": self.run_id,
        }


def create_uniform_fem_grid(
    nx: int = 10,
    ny: int = 10,
    nz: int = 1,
    lx: float = 1.0,
    ly: float = 1.0,
    lz: float = 0.1,
) -> List[FEMNode]:
    """Create a uniform FEM grid.

    Parameters
    ----------
    nx, ny, nz : int
        Number of nodes in each direction.
    lx, ly, lz : float
        Domain dimensions [m].

    Returns
    -------
    list of FEMNode
    """
    nodes = []
    node_id = 0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                x = lx * i / (nx - 1) if nx > 1 else lx / 2
                y = ly * j / (ny - 1) if ny > 1 else ly / 2
                z = lz * k / (nz - 1) if nz > 1 else lz / 2
                nodes.append(FEMNode(
                    node_id=node_id,
                    x=x, y=y, z=z,
                ))
                node_id += 1
    return nodes


def create_uniform_dem_grid(
    nx: int = 10,
    ny: int = 10,
    nz: int = 1,
    lx: float = 1.0,
    ly: float = 1.0,
    lz: float = 0.1,
    radius: float = 0.05,
    density: float = 1000.0,
) -> List[DEMParticle]:
    """Create a uniform DEM particle grid.

    Parameters
    ----------
    nx, ny, nz : int
        Number of particles in each direction.
    lx, ly, lz : float
        Domain dimensions [m].
    radius : float
        Particle radius [m].
    density : float
        Particle density [kg/m³].

    Returns
    -------
    list of DEMParticle
    """
    particles = []
    particle_id = 0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                x = lx * (i + 0.5) / nx
                y = ly * (j + 0.5) / ny
                z = lz * (k + 0.5) / nz
                # Voronoi volume for uniform grid
                vol = (lx / nx) * (ly / ny) * (lz / nz)
                mass = density * vol
                particles.append(DEMParticle(
                    particle_id=particle_id,
                    x=x, y=y, z=z,
                    radius=radius,
                    mass=mass,
                ))
                particle_id += 1
    return particles


def create_conservative_mapping(
    fem_nodes: List[FEMNode],
    dem_particles: List[DEMParticle],
    domain_volume: float,
    density: float = 1000.0,
    particle_radius: float = 0.05,
    tolerance: float = 1e-10,
) -> Tuple[ConservativeMapping, MappingOperator]:
    """Create and build the conservative mapping.

    Parameters
    ----------
    fem_nodes : list of FEMNode
        FEM nodes.
    dem_particles : list of DEMParticle
        DEM particles.
    domain_volume : float
        Total domain volume [m³].
    density : float
        Material density [kg/m³].
    particle_radius : float
        DEM particle radius [m].
    tolerance : float
        Numerical tolerance.

    Returns
    -------
    Tuple[ConservativeMapping, MappingOperator]
    """
    mapper = ConservativeMapping(
        density=density,
        particle_radius=particle_radius,
        tolerance=tolerance,
    )
    mapping = mapper.build_mapping(fem_nodes, dem_particles, domain_volume)
    return mapper, mapping


def run_conservative_mapping(
    nx: int = 10,
    ny: int = 10,
    nz: int = 1,
    lx: float = 1.0,
    ly: float = 1.0,
    lz: float = 0.1,
    density: float = 1000.0,
    particle_radius: float = 0.05,
    tolerance: float = 1e-10,
) -> ConservativeMappingRunResult:
    """Run the full conservative mapping verification.

    This function:
    1. Creates a uniform FEM grid
    2. Creates a uniform DEM particle grid
    3. Builds the conservative mapping
    4. Verifies mass, momentum, and energy conservation
    5. Returns comprehensive results

    Parameters
    ----------
    nx, ny, nz : int
        Grid resolution.
    lx, ly, lz : float
        Domain dimensions [m].
    density : float
        Material density [kg/m³].
    particle_radius : float
        DEM particle radius [m].
    tolerance : float
        Numerical tolerance for conservation checks.

    Returns
    -------
    ConservativeMappingRunResult
    """
    # Create grids
    fem_nodes = create_uniform_fem_grid(nx, ny, nz, lx, ly, lz)
    dem_particles = create_uniform_dem_grid(
        nx, ny, nz, lx, ly, lz, particle_radius, density
    )

    # Domain volume
    domain_volume = lx * ly * lz

    # Build mapping
    mapper, mapping = create_conservative_mapping(
        fem_nodes, dem_particles, domain_volume,
        density, particle_radius, tolerance
    )

    # Run conservation checks
    mass_check = verify_mass_conservation(
        fem_nodes, dem_particles, density, domain_volume, tolerance
    )
    momentum_check = verify_momentum_conservation(
        mapping, fem_nodes, dem_particles,
        np.ones((len(fem_nodes), 3)), tolerance
    )
    energy_check = verify_energy_conservation(
        mapping, fem_nodes, dem_particles,
        np.ones((len(fem_nodes), 3)),
        np.ones((len(fem_nodes), 3)) * 0.01,
        np.ones((len(dem_particles), 3)),
        np.ones((len(dem_particles), 3)) * 0.01,
        tolerance
    )

    # Mapping quality metrics
    pou_residual = 1.0 - mapping.M.sum(axis=0).mean()
    try:
        cond_number = float(np.linalg.cond(mapping.M))
    except Exception:
        cond_number = float("inf")

    # Overall pass/fail
    all_pass = (
        mass_check.pass_flag and
        momentum_check.pass_flag and
        energy_check.pass_flag and
        mapping.check_partition_of_unity(tolerance)
    )

    # Build result
    now = datetime.now(timezone.utc)
    result = ConservativeMappingRunResult(
        n_fem_nodes=len(fem_nodes),
        n_dem_particles=len(dem_particles),
        domain_volume=domain_volume,
        density=density,
        particle_radius=particle_radius,
        mass_check=mass_check,
        momentum_check=momentum_check,
        energy_check=energy_check,
        partition_of_unity_residual=pou_residual,
        mapping_condition_number=cond_number,
        all_pass=all_pass,
        timestamp=now.isoformat(),
        run_id=f"m34504_{nx}x{ny}x{nz}",
    )

    return result
