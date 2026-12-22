"""Tests for FEM→DEM conservative mapping.

This module contains pytest tests for the conservative mapping implementation,
verifying:

1. Mass conservation: Σ m_DEM = ρ × V_domain (residual ≤ 1e-10)
2. Momentum conservation: Σ F_DEM = Σ F_FEM (residual ≤ 1e-10)
3. Energy conservation: W_FEM = W_DEM (residual ≤ 1e-10)
4. Partition of unity: Σ_i M[i,j] = 1 for each j (residual ≤ 1e-10)

Machine-verifiable acceptance criteria:
- AC1: Mass conservation error ≤ 1e-10
- AC2: Momentum conservation error ≤ 1e-10
- AC3: Energy conservation error ≤ 1e-10
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import pytest

from tensorphysics.fem_dem_conservative_mapping import (
    ConservativeMapping,
    ConservativeMappingRunResult,
    FEMNode,
    DEMParticle,
    MappingOperator,
    ConservationCheck,
    verify_mass_conservation,
    verify_momentum_conservation,
    verify_energy_conservation,
    run_full_conservation_check,
    create_uniform_fem_grid,
    create_uniform_dem_grid,
    create_conservative_mapping,
    run_conservative_mapping,
)


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_grid():
    """Small 5x5x1 grid for fast tests."""
    fem_nodes = create_uniform_fem_grid(nx=5, ny=5, nz=1, lx=1.0, ly=1.0, lz=0.1)
    dem_particles = create_uniform_dem_grid(
        nx=5, ny=5, nz=1, lx=1.0, ly=1.0, lz=0.1,
        radius=0.05, density=1000.0
    )
    return fem_nodes, dem_particles, 0.1, 1000.0


@pytest.fixture
def medium_grid():
    """Medium 10x10x1 grid for main verification."""
    fem_nodes = create_uniform_fem_grid(nx=10, ny=10, nz=1, lx=1.0, ly=1.0, lz=0.1)
    dem_particles = create_uniform_dem_grid(
        nx=10, ny=10, nz=1, lx=1.0, ly=1.0, lz=0.1,
        radius=0.05, density=1000.0
    )
    return fem_nodes, dem_particles, 0.1, 1000.0


@pytest.fixture
def large_grid():
    """Large 20x20x1 grid for convergence testing."""
    fem_nodes = create_uniform_fem_grid(nx=20, ny=20, nz=1, lx=1.0, ly=1.0, lz=0.1)
    dem_particles = create_uniform_dem_grid(
        nx=20, ny=20, nz=1, lx=1.0, ly=1.0, lz=0.1,
        radius=0.05, density=1000.0
    )
    return fem_nodes, dem_particles, 0.1, 1000.0


# ---------------------------------------------------------------------------
# AC1: Mass conservation tests
# ---------------------------------------------------------------------------

class TestMassConservation:
    """Verify mass conservation: Σ m_DEM = ρ × V_domain."""

    def test_mass_conservation_small(self, small_grid):
        """AC1: Mass conservation error ≤ 1e-10 (small grid)."""
        fem_nodes, dem_particles, domain_volume, density = small_grid
        check = verify_mass_conservation(
            fem_nodes, dem_particles, density, domain_volume, tolerance=1e-10
        )
        assert check.pass_flag, (
            f"Mass conservation FAILED: residual_rel={check.residual_rel:.2e}, "
            f"tolerance=1e-10"
        )
        assert check.residual_rel <= 1e-10

    def test_mass_conservation_medium(self, medium_grid):
        """AC1: Mass conservation error ≤ 1e-10 (medium grid)."""
        fem_nodes, dem_particles, domain_volume, density = medium_grid
        check = verify_mass_conservation(
            fem_nodes, dem_particles, density, domain_volume, tolerance=1e-10
        )
        assert check.pass_flag, (
            f"Mass conservation FAILED: residual_rel={check.residual_rel:.2e}"
        )
        assert check.residual_rel <= 1e-10

    def test_mass_conservation_large(self, large_grid):
        """AC1: Mass conservation error ≤ 1e-10 (large grid)."""
        fem_nodes, dem_particles, domain_volume, density = large_grid
        check = verify_mass_conservation(
            fem_nodes, dem_particles, density, domain_volume, tolerance=1e-10
        )
        assert check.pass_flag, (
            f"Mass conservation FAILED: residual_rel={check.residual_rel:.2e}"
        )
        assert check.residual_rel <= 1e-10

    def test_mass_conservation_proof(self, small_grid):
        """Verify the mathematical proof of mass conservation."""
        fem_nodes, dem_particles, domain_volume, density = small_grid
        check = verify_mass_conservation(
            fem_nodes, dem_particles, density, domain_volume, tolerance=1e-10
        )
        # Check that the proof statement is present
        assert "Voronoi" in check.proof or "V_i" in check.proof
        # Check that fem_mass = ρ × V_domain
        expected_fem_mass = density * domain_volume
        assert check.fem_value == pytest.approx(expected_fem_mass, rel=1e-12)


# ---------------------------------------------------------------------------
# AC2: Momentum conservation tests
# ---------------------------------------------------------------------------

class TestMomentumConservation:
    """Verify momentum conservation: Σ F_DEM = Σ F_FEM."""

    def test_momentum_conservation_small(self, small_grid):
        """AC2: Momentum conservation error ≤ 1e-10 (small grid)."""
        fem_nodes, dem_particles, domain_volume, density = small_grid
        mapper, mapping = create_conservative_mapping(
            fem_nodes, dem_particles, domain_volume, density
        )
        fem_forces = np.ones((len(fem_nodes), 3))
        check = verify_momentum_conservation(
            mapping, fem_nodes, dem_particles, fem_forces, tolerance=1e-10
        )
        assert check.pass_flag, (
            f"Momentum conservation FAILED: residual_rel={check.residual_rel:.2e}"
        )
        assert check.residual_rel <= 1e-10

    def test_momentum_conservation_medium(self, medium_grid):
        """AC2: Momentum conservation error ≤ 1e-10 (medium grid)."""
        fem_nodes, dem_particles, domain_volume, density = medium_grid
        mapper, mapping = create_conservative_mapping(
            fem_nodes, dem_particles, domain_volume, density
        )
        fem_forces = np.ones((len(fem_nodes), 3))
        check = verify_momentum_conservation(
            mapping, fem_nodes, dem_particles, fem_forces, tolerance=1e-10
        )
        assert check.pass_flag, (
            f"Momentum conservation FAILED: residual_rel={check.residual_rel:.2e}"
        )
        assert check.residual_rel <= 1e-10

    def test_momentum_conservation_large(self, large_grid):
        """AC2: Momentum conservation error ≤ 1e-10 (large grid)."""
        fem_nodes, dem_particles, domain_volume, density = large_grid
        mapper, mapping = create_conservative_mapping(
            fem_nodes, dem_particles, domain_volume, density
        )
        fem_forces = np.ones((len(fem_nodes), 3))
        check = verify_momentum_conservation(
            mapping, fem_nodes, dem_particles, fem_forces, tolerance=1e-10
        )
        assert check.pass_flag, (
            f"Momentum conservation FAILED: residual_rel={check.residual_rel:.2e}"
        )
        assert check.residual_rel <= 1e-10

    def test_momentum_conservation_proof(self, small_grid):
        """Verify the mathematical proof of momentum conservation."""
        fem_nodes, dem_particles, domain_volume, density = small_grid
        mapper, mapping = create_conservative_mapping(
            fem_nodes, dem_particles, domain_volume, density
        )
        fem_forces = np.ones((len(fem_nodes), 3))
        check = verify_momentum_conservation(
            mapping, fem_nodes, dem_particles, fem_forces, tolerance=1e-10
        )
        # Check that the proof statement is present
        assert "partition of unity" in check.proof.lower() or "M[i,j]" in check.proof
        # Check that Σ M[i,j] = 1 for each j
        assert mapping.check_partition_of_unity(1e-10)


# ---------------------------------------------------------------------------
# AC3: Energy conservation tests
# ---------------------------------------------------------------------------

class TestEnergyConservation:
    """Verify energy conservation: W_FEM = W_DEM."""

    def test_energy_conservation_small(self, small_grid):
        """AC3: Energy conservation error ≤ 1e-10 (small grid)."""
        fem_nodes, dem_particles, domain_volume, density = small_grid
        mapper, mapping = create_conservative_mapping(
            fem_nodes, dem_particles, domain_volume, density
        )
        n_nodes = len(fem_nodes)
        n_particles = len(dem_particles)
        fem_forces = np.ones((n_nodes, 3))
        fem_displacements = np.ones((n_nodes, 3)) * 0.01
        dem_forces = mapper.map_forces(mapping, fem_forces)
        dem_displacements = mapper.map_displacements(mapping, fem_displacements)
        check = verify_energy_conservation(
            mapping, fem_nodes, dem_particles,
            fem_forces, fem_displacements,
            dem_forces, dem_displacements,
            tolerance=1e-10
        )
        assert check.pass_flag, (
            f"Energy conservation FAILED: residual_rel={check.residual_rel:.2e}"
        )
        assert check.residual_rel <= 1e-10

    def test_energy_conservation_medium(self, medium_grid):
        """AC3: Energy conservation error ≤ 1e-10 (medium grid)."""
        fem_nodes, dem_particles, domain_volume, density = medium_grid
        mapper, mapping = create_conservative_mapping(
            fem_nodes, dem_particles, domain_volume, density
        )
        n_nodes = len(fem_nodes)
        n_particles = len(dem_particles)
        fem_forces = np.ones((n_nodes, 3))
        fem_displacements = np.ones((n_nodes, 3)) * 0.01
        dem_forces = mapper.map_forces(mapping, fem_forces)
        dem_displacements = mapper.map_displacements(mapping, fem_displacements)
        check = verify_energy_conservation(
            mapping, fem_nodes, dem_particles,
            fem_forces, fem_displacements,
            dem_forces, dem_displacements,
            tolerance=1e-10
        )
        assert check.pass_flag, (
            f"Energy conservation FAILED: residual_rel={check.residual_rel:.2e}"
        )
        assert check.residual_rel <= 1e-10

    def test_energy_conservation_large(self, large_grid):
        """AC3: Energy conservation error ≤ 1e-10 (large grid)."""
        fem_nodes, dem_particles, domain_volume, density = large_grid
        mapper, mapping = create_conservative_mapping(
            fem_nodes, dem_particles, domain_volume, density
        )
        n_nodes = len(fem_nodes)
        n_particles = len(dem_particles)
        fem_forces = np.ones((n_nodes, 3))
        fem_displacements = np.ones((n_nodes, 3)) * 0.01
        dem_forces = mapper.map_forces(mapping, fem_forces)
        dem_displacements = mapper.map_displacements(mapping, fem_displacements)
        check = verify_energy_conservation(
            mapping, fem_nodes, dem_particles,
            fem_forces, fem_displacements,
            dem_forces, dem_displacements,
            tolerance=1e-10
        )
        assert check.pass_flag, (
            f"Energy conservation FAILED: residual_rel={check.residual_rel:.2e}"
        )
        assert check.residual_rel <= 1e-10

    def test_energy_conservation_proof(self, small_grid):
        """Verify the mathematical proof of energy conservation."""
        fem_nodes, dem_particles, domain_volume, density = small_grid
        mapper, mapping = create_conservative_mapping(
            fem_nodes, dem_particles, domain_volume, density
        )
        n_nodes = len(fem_nodes)
        n_particles = len(dem_particles)
        fem_forces = np.ones((n_nodes, 3))
        fem_displacements = np.ones((n_nodes, 3)) * 0.01
        dem_forces = mapper.map_forces(mapping, fem_forces)
        dem_displacements = mapper.map_displacements(mapping, fem_displacements)
        check = verify_energy_conservation(
            mapping, fem_nodes, dem_particles,
            fem_forces, fem_displacements,
            dem_forces, dem_displacements,
            tolerance=1e-10
        )
        # Check that the proof statement is present
        assert "adjoint" in check.proof.lower() or "M^T" in check.proof


# ---------------------------------------------------------------------------
# Full conservation check tests
# ---------------------------------------------------------------------------

class TestFullConservationCheck:
    """Run the full conservation check suite."""

    def test_full_check_small(self, small_grid):
        """Full conservation check on small grid."""
        fem_nodes, dem_particles, domain_volume, density = small_grid
        result = run_full_conservation_check(
            fem_nodes, dem_particles, density, domain_volume, tolerance=1e-10
        )
        assert result.mass_pass, f"Mass: {result.mass_residual_rel:.2e}"
        assert result.momentum_pass, f"Momentum: {result.momentum_residual_rel:.2e}"
        assert result.energy_pass, f"Energy: {result.energy_residual_rel:.2e}"

    def test_full_check_medium(self, medium_grid):
        """Full conservation check on medium grid."""
        fem_nodes, dem_particles, domain_volume, density = medium_grid
        result = run_full_conservation_check(
            fem_nodes, dem_particles, density, domain_volume, tolerance=1e-10
        )
        assert result.mass_pass, f"Mass: {result.mass_residual_rel:.2e}"
        assert result.momentum_pass, f"Momentum: {result.momentum_residual_rel:.2e}"
        assert result.energy_pass, f"Energy: {result.energy_residual_rel:.2e}"

    def test_full_check_large(self, large_grid):
        """Full conservation check on large grid."""
        fem_nodes, dem_particles, domain_volume, density = large_grid
        result = run_full_conservation_check(
            fem_nodes, dem_particles, density, domain_volume, tolerance=1e-10
        )
        assert result.mass_pass, f"Mass: {result.mass_residual_rel:.2e}"
        assert result.momentum_pass, f"Momentum: {result.momentum_residual_rel:.2e}"
        assert result.energy_pass, f"Energy: {result.energy_residual_rel:.2e}"


# ---------------------------------------------------------------------------
# Runner tests
# ---------------------------------------------------------------------------

class TestRunner:
    """Test the high-level runner interface."""

    def test_run_conservative_mapping_small(self):
        """Run conservative mapping on small grid."""
        result = run_conservative_mapping(
            nx=5, ny=5, nz=1, lx=1.0, ly=1.0, lz=0.1,
            density=1000.0, particle_radius=0.05, tolerance=1e-10
        )
        assert result.all_pass, (
            f"Mass: {result.mass_check.residual_rel:.2e}, "
            f"Momentum: {result.momentum_check.residual_rel:.2e}, "
            f"Energy: {result.energy_check.residual_rel:.2e}"
        )
        assert result.mass_check.residual_rel <= 1e-10
        assert result.momentum_check.residual_rel <= 1e-10
        assert result.energy_check.residual_rel <= 1e-10

    def test_run_conservative_mapping_medium(self):
        """Run conservative mapping on medium grid."""
        result = run_conservative_mapping(
            nx=10, ny=10, nz=1, lx=1.0, ly=1.0, lz=0.1,
            density=1000.0, particle_radius=0.05, tolerance=1e-10
        )
        assert result.all_pass, (
            f"Mass: {result.mass_check.residual_rel:.2e}, "
            f"Momentum: {result.momentum_check.residual_rel:.2e}, "
            f"Energy: {result.energy_check.residual_rel:.2e}"
        )
        assert result.mass_check.residual_rel <= 1e-10
        assert result.momentum_check.residual_rel <= 1e-10
        assert result.energy_check.residual_rel <= 1e-10

    def test_run_conservative_mapping_large(self):
        """Run conservative mapping on large grid."""
        result = run_conservative_mapping(
            nx=20, ny=20, nz=1, lx=1.0, ly=1.0, lz=0.1,
            density=1000.0, particle_radius=0.05, tolerance=1e-10
        )
        assert result.all_pass, (
            f"Mass: {result.mass_check.residual_rel:.2e}, "
            f"Momentum: {result.momentum_check.residual_rel:.2e}, "
            f"Energy: {result.energy_check.residual_rel:.2e}"
        )
        assert result.mass_check.residual_rel <= 1e-10
        assert result.momentum_check.residual_rel <= 1e-10
        assert result.energy_check.residual_rel <= 1e-10


# ---------------------------------------------------------------------------
# Mapping quality tests
# ---------------------------------------------------------------------------

class TestMappingQuality:
    """Test the quality of the mapping operator."""

    def test_partition_of_unity(self, small_grid):
        """Verify partition of unity property."""
        fem_nodes, dem_particles, domain_volume, density = small_grid
        mapper, mapping = create_conservative_mapping(
            fem_nodes, dem_particles, domain_volume, density
        )
        assert mapping.check_partition_of_unity(1e-10)

    def test_mapping_condition_number(self, small_grid):
        """Check that the mapping matrix has reasonable condition number."""
        fem_nodes, dem_particles, domain_volume, density = small_grid
        mapper, mapping = create_conservative_mapping(
            fem_nodes, dem_particles, domain_volume, density
        )
        # Condition number should be finite and reasonable
        cond = np.linalg.cond(mapping.M)
        assert np.isfinite(cond)
        assert cond < 1e6

    def test_mapping_non_negative(self, small_grid):
        """Verify that mapping weights are non-negative."""
        fem_nodes, dem_particles, domain_volume, density = small_grid
        mapper, mapping = create_conservative_mapping(
            fem_nodes, dem_particles, domain_volume, density
        )
        assert np.all(mapping.M >= 0)


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_single_particle(self):
        """Test with a single DEM particle matching domain volume."""
        # For a single particle, the mass must equal ρ × V_domain
        fem_nodes = [FEMNode(0, 0.5, 0.5, 0.05)]
        domain_volume = 0.1
        density = 1000.0
        # Single particle mass must equal ρ × V_domain
        dem_particles = [DEMParticle(0, 0.5, 0.5, 0.05, radius=0.05, mass=density * domain_volume)]

        check = verify_mass_conservation(
            fem_nodes, dem_particles, density, domain_volume, tolerance=1e-10
        )
        assert check.pass_flag

    def test_zero_force(self):
        """Test with zero forces (trivial case)."""
        fem_nodes = create_uniform_fem_grid(nx=3, ny=3, nz=1, lx=1.0, ly=1.0, lz=0.1)
        dem_particles = create_uniform_dem_grid(
            nx=3, ny=3, nz=1, lx=1.0, ly=1.0, lz=0.1,
            radius=0.05, density=1000.0
        )
        domain_volume = 0.1
        density = 1000.0

        mapper, mapping = create_conservative_mapping(
            fem_nodes, dem_particles, domain_volume, density
        )
        fem_forces = np.zeros((len(fem_nodes), 3))

        check = verify_momentum_conservation(
            mapping, fem_nodes, dem_particles, fem_forces, tolerance=1e-10
        )
        # With zero forces, residual should be zero
        assert check.residual == 0.0

    def test_as_dict_serialization(self, small_grid):
        """Test result serialization."""
        fem_nodes, dem_particles, domain_volume, density = small_grid
        result = run_full_conservation_check(
            fem_nodes, dem_particles, density, domain_volume, tolerance=1e-10
        )
        d = result.as_dict()
        assert "mass_residual" in d
        assert "momentum_residual_norm" in d
        assert "energy_residual" in d
        assert "all_pass" in d


# ---------------------------------------------------------------------------
# Convergence tests
# ---------------------------------------------------------------------------

class TestConvergence:
    """Test convergence of conservation errors with grid refinement."""

    def test_mass_convergence(self):
        """Mass conservation error should remain ≤ 1e-10 with refinement."""
        residuals = []
        for n in [5, 10, 20]:
            result = run_conservative_mapping(
                nx=n, ny=n, nz=1, lx=1.0, ly=1.0, lz=0.1,
                density=1000.0, particle_radius=0.05, tolerance=1e-10
            )
            residuals.append(result.mass_check.residual_rel)

        # All residuals should be ≤ 1e-10
        for i, r in enumerate(residuals):
            assert r <= 1e-10, f"Level {i+1}: mass residual {r:.2e} > 1e-10"

    def test_momentum_convergence(self):
        """Momentum conservation error should remain ≤ 1e-10 with refinement."""
        residuals = []
        for n in [5, 10, 20]:
            result = run_conservative_mapping(
                nx=n, ny=n, nz=1, lx=1.0, ly=1.0, lz=0.1,
                density=1000.0, particle_radius=0.05, tolerance=1e-10
            )
            residuals.append(result.momentum_check.residual_rel)

        # All residuals should be ≤ 1e-10
        for i, r in enumerate(residuals):
            assert r <= 1e-10, f"Level {i+1}: momentum residual {r:.2e} > 1e-10"

    def test_energy_convergence(self):
        """Energy conservation error should remain ≤ 1e-10 with refinement."""
        residuals = []
        for n in [5, 10, 20]:
            result = run_conservative_mapping(
                nx=n, ny=n, nz=1, lx=1.0, ly=1.0, lz=0.1,
                density=1000.0, particle_radius=0.05, tolerance=1e-10
            )
            residuals.append(result.energy_check.residual_rel)

        # All residuals should be ≤ 1e-10
        for i, r in enumerate(residuals):
            assert r <= 1e-10, f"Level {i+1}: energy residual {r:.2e} > 1e-10"
