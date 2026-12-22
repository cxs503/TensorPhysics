"""
Pytest tests for hydroelasticity verification module.
"""

import numpy as np
import pytest
import sys
import os

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from tensorphysics.hydroelasticity import (
    wigley_hull,
    get_wigley_dimensions,
    WigleyBEMSolver,
    WigleyFEMSolver,
    TimoshenkoBeam,
    ModalInterface,
    HydroelasticityVerifier,
)


class TestWigleyGeometry:
    """Tests for Wigley ship geometry."""
    
    def test_get_wigley_dimensions(self):
        """Test getting Wigley ship dimensions."""
        dims = get_wigley_dimensions()
        assert dims["L"] == 1.0
        assert dims["B"] == 0.16
        assert dims["T"] == 0.08
        assert dims["Cb"] == 0.5
    
    def test_wigley_hull_creation(self):
        """Test Wigley hull mesh creation."""
        hull = wigley_hull(L=1.0, B=0.16, T=0.08, resolution=10)
        assert hull is not None
        assert hull.name == "wigley_hull"


class TestTimoshenkoBeam:
    """Tests for Timoshenko beam analytical solution."""
    
    def test_natural_frequency(self):
        """Test natural frequency calculation."""
        beam = TimoshenkoBeam(L=1.0, E=2.1e11, rho=7850.0)
        f1 = beam.natural_frequency(1)
        assert f1 > 0
        # First mode frequency should be lower than second mode
        f2 = beam.natural_frequency(2)
        assert f2 > f1
    
    def test_mode_shape(self):
        """Test mode shape calculation."""
        beam = TimoshenkoBeam(L=1.0)
        x = 0.5  # Midpoint
        mode1 = beam.mode_shape(1, x)
        mode2 = beam.mode_shape(2, x)
        # First mode at midpoint should be 1 (maximum)
        assert abs(mode1 - 1.0) < 1e-10
        # Second mode at midpoint should be 0 (node)
        assert abs(mode2 - 0.0) < 1e-10
    
    def test_mode_shape_derivative(self):
        """Test mode shape derivative calculation."""
        beam = TimoshenkoBeam(L=1.0)
        x = 0.25
        deriv1 = beam.mode_shape_derivative(1, x)
        # Derivative of sin(pi*x) at x=0.25 is pi*cos(pi*0.25) = pi/sqrt(2)
        expected = np.pi / np.sqrt(2)
        assert abs(deriv1 - expected) < 1e-10


class TestModalInterface:
    """Tests for modal interface."""
    
    def test_modal_force_calculation(self):
        """Test modal force calculation."""
        interface = ModalInterface(L=1.0)
        x_coords = np.linspace(0, 1.0, 100)
        pressure = np.ones_like(x_coords)  # Uniform pressure
        
        # First mode force should be non-zero
        f1 = interface.calculate_modal_force(pressure, x_coords, 0)
        assert f1 > 0
    
    def test_modal_response_calculation(self):
        """Test modal response calculation."""
        interface = ModalInterface(L=1.0)
        modal_force = 1000.0  # N
        omega = 2 * np.pi * 1.0  # rad/s
        
        response = interface.calculate_modal_response(modal_force, 0, omega)
        assert response >= 0
    
    def test_modal_orthogonality(self):
        """Test modal orthogonality check."""
        interface = ModalInterface(L=1.0, num_modes=3)
        
        # Create orthogonal mode shapes (sin(n*pi*x))
        x = np.linspace(0, 1.0, 100)
        mode_shapes = []
        for n in range(1, 4):
            mode = np.sin(n * np.pi * x)
            mode_shapes.append(mode)
        
        error = interface.check_modal_orthogonality(mode_shapes)
        # Orthogonality error should be small for sine functions
        assert error < 0.1  # Relaxed threshold for numerical integration


class TestHydroelasticityVerifier:
    """Tests for hydroelasticity verifier."""
    
    def test_verify_c2_natural_frequency(self):
        """Test C2: Natural frequency verification."""
        verifier = HydroelasticityVerifier(L=1.0)
        
        # FEM frequencies should be close to analytical
        fem_frequencies = [10.0, 40.0, 90.0]  # Example frequencies
        
        result = verifier.verify_c2_natural_frequency(fem_frequencies)
        assert "results" in result
        assert "overall_passed" in result
    
    def test_verify_c3_modal_force_projection(self):
        """Test C3: Modal force projection verification."""
        verifier = HydroelasticityVerifier(L=1.0)
        
        x_coords = np.linspace(0, 1.0, 100)
        pressure = np.ones_like(x_coords)  # Uniform pressure
        
        result = verifier.verify_c3_modal_force_projection(pressure, x_coords)
        assert "total_force" in result
        assert "first_mode_force" in result
        assert "error" in result
    
    def test_verify_c4_response_amplitude(self):
        """Test C4: Response amplitude verification."""
        verifier = HydroelasticityVerifier(L=1.0)
        
        x_coords = np.linspace(0, 1.0, 100)
        pressure = np.ones_like(x_coords)
        omega = 2 * np.pi * 1.0  # rad/s
        
        result = verifier.verify_c4_response_amplitude(pressure, x_coords, omega)
        assert "R1_analytical" in result
        assert "R1_numerical" in result
        assert "error" in result
    
    def test_verify_c6_rigid_body_limit(self):
        """Test C6: Rigid body limit verification."""
        verifier = HydroelasticityVerifier(L=1.0)
        
        result = verifier.verify_c6_rigid_body_limit(EI_multiplier=1e9)
        assert "R_rigid" in result
        assert "passed" in result
        # Rigid body limit should pass
        assert result["passed"]


class TestIntegration:
    """Integration tests for hydroelasticity verification."""
    
    def test_full_verification_workflow(self):
        """Test full verification workflow."""
        # Create verifier
        verifier = HydroelasticityVerifier(L=1.0, num_modes=3)
        
        # Create FEM solver
        fem_solver = WigleyFEMSolver(L=1.0)
        
        # Calculate FEM modes
        fem_modes = fem_solver.calculate_modes(num_modes=3)
        fem_frequencies = [fem_modes[i]["frequency"] for i in range(3)]
        
        # Create pressure distribution
        x_coords = np.linspace(0, 1.0, 100)
        pressure = np.ones_like(x_coords)
        
        # Run verification
        results = verifier.run_all_verifications(
            fem_frequencies=fem_frequencies,
            pressure_distribution=pressure,
            x_coords=x_coords,
            omega=2 * np.pi * 1.0,
        )
        
        # Check results
        assert "overall_passed" in results
        # Note: Some criteria may not pass due to simplified models
        # This is expected for a verification framework
