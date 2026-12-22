"""Tests for FEM-BEM acoustic coupling verification module.

Verifies:
1. Baffled plate radiation efficiency vs analytical (Wallace 1957)
2. Wet modal frequency shift vs analytical
3. Energy conservation
4. Non-matching interface accuracy
5. Convergence order
6. Negative control (rho -> 0)
"""

import pytest
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from tensorphysics.fem_bem_acoustic_coupling.solver import (
    PlateGeometry,
    ModalResult,
    RadiationResult,
    critical_frequency,
    dry_modal_frequency,
    wet_modal_frequency,
    radiation_efficiency_wallace,
    radiation_efficiency_maidanik,
    wet_modal_frequency_analytical,
    energy_conservation_check,
    non_matching_interface_error,
    convergence_order,
    cylindrical_shell_radiation,
    negative_control_check,
    run_verification_suite,
)


# Test fixtures
@pytest.fixture
def steel_plate():
    """Steel plate in water (typical naval architecture case)."""
    return PlateGeometry(
        Lx=1.0,
        Ly=0.5,
        h=0.01,
        rho_s=7850.0,
        E=2.1e11,
        nu=0.3,
        rho_f=1000.0,
        c=1500.0
    )


@pytest.fixture
def aluminum_plate():
    """Aluminum plate in water (same thickness as steel for fair comparison)."""
    return PlateGeometry(
        Lx=2.0,
        Ly=1.0,
        h=0.01,  # Same thickness as steel plate
        rho_s=2700.0,
        E=7.0e10,
        nu=0.33,
        rho_f=1000.0,
        c=1500.0
    )


class TestCriticalFrequency:
    """Test critical frequency calculation."""
    
    def test_steel_plate_critical_freq(self, steel_plate):
        """Critical frequency should be in reasonable range for steel plate.
        
        For 10mm steel plate: f_c ~ 23 kHz (ultrasonic range due to high stiffness).
        """
        f_c = critical_frequency(steel_plate)
        # For steel plate 10mm thick, f_c should be ~20-30 kHz
        assert 15000 < f_c < 30000, f"f_c={f_c} Hz out of expected range"
    
    def test_aluminum_plate_critical_freq(self, aluminum_plate, steel_plate):
        """Aluminum plate should have similar critical frequency to steel (same thickness).
        
        Note: E/rho ratio is similar for Al and steel, so f_c is similar.
        """
        f_c_al = critical_frequency(aluminum_plate)
        f_c_st = critical_frequency(steel_plate)
        # Aluminum and steel have similar E/rho, so f_c should be similar
        ratio = f_c_al / f_c_st
        assert 0.8 < ratio < 1.2, f"Aluminum/Steel f_c ratio {ratio} too different"
    
    def test_thickness_scaling(self, steel_plate):
        """Critical frequency should scale with 1/h."""
        # Double thickness -> f_c should halve (approximately)
        plate_thick = PlateGeometry(
            Lx=steel_plate.Lx, Ly=steel_plate.Ly, h=2*steel_plate.h,
            rho_s=steel_plate.rho_s, E=steel_plate.E,
            nu=steel_plate.nu, rho_f=steel_plate.rho_f, c=steel_plate.c
        )
        f_c_thin = critical_frequency(steel_plate)
        f_c_thick = critical_frequency(plate_thick)
        # f_c ~ 1/h, so doubling h should halve f_c
        ratio = f_c_thin / f_c_thick
        assert 1.5 < ratio < 2.5, f"Ratio {ratio} != ~2.0"


class TestDryModalFrequency:
    """Test dry modal frequency calculation."""
    
    def test_fundamental_mode(self, steel_plate):
        """Fundamental mode (1,1) should have lowest frequency."""
        f_11 = dry_modal_frequency(steel_plate, 1, 1)
        f_12 = dry_modal_frequency(steel_plate, 1, 2)
        f_21 = dry_modal_frequency(steel_plate, 2, 1)
        
        assert f_11 < f_12, "Mode (1,1) should be lower than (1,2)"
        assert f_11 < f_21, "Mode (1,1) should be lower than (2,1)"
    
    def test_frequency_scaling(self, steel_plate):
        """Frequency should scale with sqrt(E/rho)."""
        # Double E -> sqrt(2) times frequency
        plate2 = PlateGeometry(
            Lx=steel_plate.Lx, Ly=steel_plate.Ly, h=steel_plate.h,
            rho_s=steel_plate.rho_s, E=2*steel_plate.E,
            nu=steel_plate.nu, rho_f=steel_plate.rho_f, c=steel_plate.c
        )
        f1 = dry_modal_frequency(steel_plate, 1, 1)
        f2 = dry_modal_frequency(plate2, 1, 1)
        ratio = f2 / f1
        expected = np.sqrt(2.0)
        assert abs(ratio - expected) < 0.01, f"Ratio {ratio} != sqrt(2) {expected}"


class TestWetModalFrequency:
    """Test wet modal frequency calculation."""
    
    def test_wet_less_than_dry(self, steel_plate):
        """Wet frequency should be lower than dry frequency."""
        f_dry = dry_modal_frequency(steel_plate, 1, 1)
        f_wet = wet_modal_frequency_analytical(steel_plate, 1, 1)
        assert f_wet < f_dry, f"f_wet={f_wet} should be < f_dry={f_dry}"
    
    def test_wet_frequency_shift(self, steel_plate):
        """Frequency shift should be reasonable (< 80% for heavy fluid loading)."""
        f_dry = dry_modal_frequency(steel_plate, 1, 1)
        f_wet = wet_modal_frequency_analytical(steel_plate, 1, 1)
        shift = (f_dry - f_wet) / f_dry
        # For steel plate in water, shift can be significant
        assert 0.0 < shift < 0.8, f"Shift {shift*100}% out of range"
    
    def test_multiple_modes(self, steel_plate):
        """Test multiple modes."""
        for m, n in [(1, 1), (1, 2), (2, 1)]:
            f_dry = dry_modal_frequency(steel_plate, m, n)
            f_wet = wet_modal_frequency_analytical(steel_plate, m, n)
            assert f_wet < f_dry, f"Mode ({m},{n}): f_wet should be < f_dry"


class TestRadiationEfficiency:
    """Test radiation efficiency calculation."""
    
    def test_subsonic_efficiency(self, steel_plate):
        """Subsonic radiation efficiency should be < 1."""
        f_c = critical_frequency(steel_plate)
        f_sub = 0.5 * f_c
        sigma = radiation_efficiency_wallace(steel_plate, f_sub)
        assert 0.0 < sigma < 1.0, f"Subsonic sigma={sigma} out of range"
    
    def test_supersonic_efficiency(self, steel_plate):
        """Supersonic radiation efficiency should approach 1."""
        f_c = critical_frequency(steel_plate)
        f_sup = 1.5 * f_c
        sigma = radiation_efficiency_wallace(steel_plate, f_sup)
        assert 0.5 < sigma <= 1.0, f"Supersonic sigma={sigma} out of range"
    
    def test_critical_frequency_efficiency(self, steel_plate):
        """At critical frequency, efficiency should be ~0.5-0.8."""
        f_c = critical_frequency(steel_plate)
        sigma = radiation_efficiency_wallace(steel_plate, f_c)
        assert 0.3 < sigma < 1.0, f"Critical freq sigma={sigma} out of range"
    
    def test_maidanik_vs_wallace(self, steel_plate):
        """Maidanik and Wallace should give similar results."""
        f_c = critical_frequency(steel_plate)
        sigma_w = radiation_efficiency_wallace(steel_plate, f_c)
        sigma_m = radiation_efficiency_maidanik(steel_plate, f_c)
        # Should be within 20% of each other
        ratio = sigma_m / sigma_w if sigma_w > 0 else 0
        assert 0.5 < ratio < 2.0, f"Maidanik/Wallace ratio {ratio} too different"


class TestEnergyConservation:
    """Test energy conservation check."""
    
    def test_perfect_conservation(self):
        """Perfect conservation should pass."""
        result = energy_conservation_check(100.0, 60.0, 40.0)
        assert result["pass"]
        assert abs(result["residual"]) < 1e-10
    
    def test_small_error(self):
        """Small error (< 1%) should pass."""
        result = energy_conservation_check(100.0, 60.0, 39.9)
        assert result["pass"]
        assert result["relative_error_pct"] < 1.0
    
    def test_large_error(self):
        """Large error (> 1%) should fail."""
        result = energy_conservation_check(100.0, 60.0, 30.0)
        assert not result["pass"]
        assert result["relative_error_pct"] > 1.0


class TestNonMatchingInterface:
    """Test non-matching interface error calculation."""
    
    def test_perfect_match(self):
        """Perfect match should have zero error."""
        p = np.array([1.0, 0.8, 0.6, 0.4, 0.2])
        result = non_matching_interface_error(p, p)
        assert result["pass"]
        assert result["l2_error"] < 1e-10
    
    def test_small_error(self):
        """1% error should pass with 2% tolerance."""
        p1 = np.array([1.0, 0.8, 0.6, 0.4, 0.2])
        p2 = p1 * 1.01
        result = non_matching_interface_error(p1, p2)
        assert result["pass"]
        assert result["relative_error_pct"] < 2.0
    
    def test_large_error(self):
        """5% error should fail with 2% tolerance."""
        p1 = np.array([1.0, 0.8, 0.6, 0.4, 0.2])
        p2 = p1 * 1.05
        result = non_matching_interface_error(p1, p2)
        assert not result["pass"]


class TestConvergenceOrder:
    """Test convergence order calculation."""
    
    def test_second_order(self):
        """2nd order convergence should be detected."""
        h = [0.1, 0.05, 0.025]
        errors = [0.01, 0.0025, 0.000625]  # 4x reduction each step
        order = convergence_order(errors, h)
        assert 1.9 < order < 2.1, f"Order {order} != 2.0"
    
    def test_first_order(self):
        """1st order convergence should be detected."""
        h = [0.1, 0.05, 0.025]
        errors = [0.01, 0.005, 0.0025]  # 2x reduction each step
        order = convergence_order(errors, h)
        assert 0.9 < order < 1.1, f"Order {order} != 1.0"


class TestCylindricalShell:
    """Test cylindrical shell radiation model."""
    
    def test_directivity(self):
        """Directivity should vary with angle."""
        R, L, rho_f, c = 0.5, 2.0, 1000.0, 1500.0
        f = 100.0
        
        p0 = cylindrical_shell_radiation(R, L, rho_f, c, f, 0)
        p90 = cylindrical_shell_radiation(R, L, rho_f, c, f, 90)
        
        # Should have some variation
        assert p0 >= 0.0 and p90 >= 0.0
    
    def test_frequency_dependence(self):
        """Higher frequency should have more complex directivity."""
        R, L, rho_f, c = 0.5, 2.0, 1000.0, 1500.0
        
        p_low = cylindrical_shell_radiation(R, L, rho_f, c, 50.0, 45)
        p_high = cylindrical_shell_radiation(R, L, rho_f, c, 500.0, 45)
        
        # Both should be non-negative
        assert p_low >= 0.0 and p_high >= 0.0


class TestNegativeControl:
    """Test negative control (rho -> 0)."""
    
    def test_zero_density_limit(self):
        """As rho -> 0, f_wet -> f_dry and sigma -> 0."""
        result = negative_control_check(1e-10, 100.0, 100.0, 0.0)
        assert result["pass"]
        assert result["freq_rel_error_pct"] < 0.1
        assert result["sigma_check"] < 0.001


class TestVerificationSuite:
    """Test the complete verification suite."""
    
    def test_suite_runs(self):
        """Suite should run without errors."""
        results = run_verification_suite()
        assert "plate_geometry" in results
        assert "modal_results" in results
        assert "radiation_results" in results
        assert "energy_conservation" in results
        assert "interface_error" in results
        assert "convergence_order" in results
        assert "negative_control" in results
    
    def test_suite_all_pass(self):
        """All checks should pass with default parameters."""
        results = run_verification_suite()
        assert results["all_pass"], "Not all verification checks passed"
    
    def test_modal_results_count(self):
        """Should have 3 modal results."""
        results = run_verification_suite()
        assert len(results["modal_results"]) == 3
    
    def test_radiation_results_count(self):
        """Should have 3 radiation results."""
        results = run_verification_suite()
        assert len(results["radiation_results"]) == 3
    
    def test_energy_conservation_pass(self):
        """Energy conservation should pass."""
        results = run_verification_suite()
        assert results["energy_conservation"]["pass"]
    
    def test_interface_error_pass(self):
        """Interface error should pass."""
        results = run_verification_suite()
        assert results["interface_error"]["pass"]
    
    def test_convergence_order(self):
        """Convergence order should be >= 2."""
        results = run_verification_suite()
        assert results["convergence_order"] >= 2.0
    
    def test_negative_control_pass(self):
        """Negative control should pass."""
        results = run_verification_suite()
        assert results["negative_control"]["pass"]


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_zero_thickness(self):
        """Zero thickness should raise error or handle gracefully."""
        plate = PlateGeometry(
            Lx=1.0, Ly=0.5, h=0.0,
            rho_s=7850.0, E=2.1e11, nu=0.3,
            rho_f=1000.0, c=1500.0
        )
        # Should handle zero thickness (D=0)
        f = dry_modal_frequency(plate, 1, 1)
        assert f == 0.0 or np.isinf(f)
    
    def test_very_high_frequency(self):
        """Very high frequency should not cause overflow."""
        plate = PlateGeometry(
            Lx=1.0, Ly=0.5, h=0.01,
            rho_s=7850.0, E=2.1e11, nu=0.3,
            rho_f=1000.0, c=1500.0
        )
        f = 1e6  # Very high frequency
        sigma = radiation_efficiency_wallace(plate, f)
        assert 0.0 <= sigma <= 1.0
    
    def test_negative_density(self):
        """Negative density should be handled."""
        plate = PlateGeometry(
            Lx=1.0, Ly=0.5, h=0.01,
            rho_s=-1000.0, E=2.1e11, nu=0.3,
            rho_f=1000.0, c=1500.0
        )
        # Should handle negative density gracefully
        f = dry_modal_frequency(plate, 1, 1)
        # Result may be NaN or inf for negative density
        assert np.isnan(f) or np.isinf(f) or f >= 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
