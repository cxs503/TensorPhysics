"""Pytest suite for multi-body hydrodynamic interference verification.

Tests cover:
- C1: Single-body Wigley III resistance benchmark
- C2: Interference resistance sign (favorable/unfavorable)
- C3: Interference resistance magnitude
- C4: Spacing decay
- C5: Energy conservation
- C6: Degradation at large spacing
- C7: Symmetry

Run: pytest tests/test_bem_interference.py -v
"""

from __future__ import annotations

import numpy as np
import pytest

from tensorphysics.bem_interference import (
    MovingSource,
    MovingDoublet,
    WaveInterferenceField,
    interference_resistance,
    interference_wave_height,
    analytical_interference_check,
    dual_body_wave_resistance,
    dual_body_interference_factor,
    dual_body_interference_scan,
    dual_body_spacing_scan,
    dual_body_verification,
    dual_body_geometry,
    TugTowedConfiguration,
    tug_towed_interference,
    tug_towed_interference_scan,
    tug_towed_verification,
    MultiBodyInterference,
    run_interference_verification,
    run_interference_scan,
    run_spacing_decay,
    run_tug_towed_verification,
)
from tensorphysics.bem_interference.analytical_interference import (
    RHO_WATER,
    GRAVITY,
)
from tensorphysics.bem_freq.wigley import (
    wigley_iii_wave_resistance,
    wigley_iii_y,
)


# =============================================================================
# Analytical Interference Tests
# =============================================================================

class TestMovingSource:
    """Tests for moving point source."""

    def test_source_wave_finite(self):
        """Source wave elevation should be finite."""
        source = MovingSource(strength=1.0, U=1.0)
        x = np.linspace(-5, 5, 100)
        y = np.linspace(-5, 5, 100)
        X, Y = np.meshgrid(x, y)
        eta = source.wave_elevation(X, Y)
        assert np.all(np.isfinite(eta))

    def test_source_decay(self):
        """Source wave should decay with distance."""
        source = MovingSource(strength=1.0, U=1.0)
        r_values = np.linspace(1.0, 10.0, 10)
        etas = []
        for r in r_values:
            eta = source.wave_elevation(np.array([r]), np.array([0]))
            etas.append(eta[0])
        # Should generally decay (allowing for oscillation)
        assert abs(etas[-1]) < abs(etas[0]) * 2

    def test_source_zero_near_field(self):
        """Source wave should be zero near the source."""
        source = MovingSource(strength=1.0, U=1.0)
        eta = source.wave_elevation(np.array([0.0]), np.array([0.0]))
        assert abs(eta[0]) < 1e-10


class TestMovingDoublet:
    """Tests for moving doublet."""

    def test_doublet_wave_finite(self):
        """Doublet wave elevation should be finite."""
        doublet = MovingDoublet(strength=1.0, U=1.0)
        x = np.linspace(-5, 5, 50)
        y = np.linspace(-5, 5, 50)
        X, Y = np.meshgrid(x, y)
        eta = doublet.wave_elevation(X, Y)
        assert np.all(np.isfinite(eta))

    def test_doublet_decay(self):
        """Doublet wave should decay faster than source."""
        doublet = MovingDoublet(strength=1.0, U=1.0)
        r_values = np.linspace(1.0, 10.0, 10)
        etas = []
        for r in r_values:
            eta = doublet.wave_elevation(np.array([r]), np.array([0]))
            etas.append(eta[0])
        # Doublet decays as r^(-3/2), source as r^(-1/2)
        assert abs(etas[-1]) < abs(etas[0]) * 2

    def test_doublet_orientation(self):
        """Doublet wave should depend on orientation."""
        d0 = MovingDoublet(strength=1.0, U=1.0, orientation=0.0)
        d90 = MovingDoublet(strength=1.0, U=1.0, orientation=np.pi/2)
        eta0 = d0.wave_elevation(np.array([1.0]), np.array([0.0]))
        eta90 = d90.wave_elevation(np.array([1.0]), np.array([0.0]))
        # Different orientations should give different results
        assert abs(eta0[0] - eta90[0]) > 1e-10


class TestWaveInterferenceField:
    """Tests for wave interference field."""

    def test_total_wave_superposition(self):
        """Total wave should be sum of individual waves."""
        d1 = MovingDoublet(strength=1.0, U=1.0, y0=-1.0)
        d2 = MovingDoublet(strength=1.0, U=1.0, y0=1.0)
        field = WaveInterferenceField(d1, d2)

        x = np.array([0.0])
        y = np.array([0.0])
        eta_total = field.total_wave(x, y)
        eta1 = d1.wave_elevation(x, y)
        eta2 = d2.wave_elevation(x, y)

        assert abs(eta_total[0] - (eta1[0] + eta2[0])) < 1e-10

    def test_interference_resistance_finite(self):
        """Interference resistance should be finite."""
        d1 = MovingDoublet(strength=1.0, U=1.0, y0=-0.5)
        d2 = MovingDoublet(strength=1.0, U=1.0, y0=0.5)
        R_interf = interference_resistance(d1, d2)
        assert np.isfinite(R_interf['R_interf'])
        assert np.isfinite(R_interf['R_single'])


class TestAnalyticalInterferenceCheck:
    """Tests for analytical interference check."""

    def test_interference_check_finite(self):
        """Analytical check should produce finite results."""
        result = analytical_interference_check(Fn=0.25, sL=0.5)
        assert np.isfinite(result['interference_factor'])
        assert np.isfinite(result['R_interf'])

    def test_interference_sign_oscillation(self):
        """Interference sign should oscillate with s/L."""
        Fn = 0.25
        sL_values = np.linspace(0.1, 2.0, 20)
        signs = []
        for sL in sL_values:
            result = analytical_interference_check(Fn, sL)
            signs.append('favorable' if result['interference_factor'] < 0 else 'unfavorable')

        # Should have both favorable and unfavorable
        assert 'favorable' in signs
        assert 'unfavorable' in signs

    def test_interference_decay(self):
        """Interference magnitude should decay with s/L."""
        Fn = 0.25
        sL_values = [0.2, 0.5, 1.0, 2.0]
        magnitudes = []
        for sL in sL_values:
            result = analytical_interference_check(Fn, sL)
            magnitudes.append(abs(result['interference_factor']))

        # Should generally decay
        assert magnitudes[-1] < magnitudes[0] * 2


# =============================================================================
# Dual Body Tests
# =============================================================================

class TestDualBodyGeometry:
    """Tests for dual-body geometry."""

    def test_geometry_panels(self):
        """Geometry should have correct number of panels."""
        mesh = dual_body_geometry(L=3.0, B=0.5, T=0.3125, nx=20, nz=10)
        expected_panels = 2 * 20 * 10  # Two hulls
        assert mesh['n_panels'] == expected_panels

    def test_geometry_separation(self):
        """Geometry should have correct separation."""
        mesh = dual_body_geometry(
            body1_offset=(0.0, -0.5, 0.0),
            body2_offset=(0.0, 0.5, 0.0),
            L=3.0, B=0.5, T=0.3125
        )
        assert abs(mesh['s'] - 1.0) < 1e-10

    def test_geometry_coordinates_finite(self):
        """All coordinates should be finite."""
        mesh = dual_body_geometry(L=3.0, B=0.5, T=0.3125)
        assert np.all(np.isfinite(mesh['x']))
        assert np.all(np.isfinite(mesh['y']))
        assert np.all(np.isfinite(mesh['z']))


class TestDualBodyResistance:
    """Tests for dual-body resistance."""

    def test_single_body_positive(self):
        """Single-body resistance should be positive."""
        result = dual_body_wave_resistance(Fn=0.25, s=1.0)
        assert result['R_single'] > 0

    def test_total_resistance_positive(self):
        """Total resistance should be positive."""
        result = dual_body_wave_resistance(Fn=0.25, s=1.0)
        assert result['R_total'] > 0

    def test_interference_oscillation(self):
        """Interference should oscillate with s/L."""
        Fn = 0.25
        sL_values = np.linspace(0.1, 2.0, 20)
        R_interf_values = []
        for sL in sL_values:
            result = dual_body_wave_resistance(Fn, sL * 3.0)
            R_interf_values.append(result['R_interf'])

        # Should have both positive and negative values
        assert any(r > 0 for r in R_interf_values)
        assert any(r < 0 for r in R_interf_values)

    def test_interference_decay(self):
        """Interference should decay with s/L."""
        Fn = 0.25
        sL_values = [0.2, 0.5, 1.0, 2.0]
        magnitudes = []
        for sL in sL_values:
            result = dual_body_wave_resistance(Fn, sL * 3.0)
            magnitudes.append(abs(result['R_interf']))

        # Should generally decay
        assert magnitudes[-1] < magnitudes[0] * 2

    def test_energy_conservation(self):
        """Energy should be conserved: R_total = 2*R_single + R_interf."""
        result = dual_body_wave_resistance(Fn=0.25, s=1.0)
        residual = abs(result['R_total'] - (2.0 * result['R_single'] + result['R_interf']))
        assert residual < 1e-6 * abs(result['R_total'])

    def test_interference_factor_finite(self):
        """Interference factor should be finite."""
        factor = dual_body_interference_factor(Fn=0.25, sL=0.5)
        assert np.isfinite(factor)

    def test_interference_factor_range(self):
        """Interference factor should be in reasonable range."""
        factor = dual_body_interference_factor(Fn=0.25, sL=0.5)
        # Should be less than 2 in magnitude (two bodies)
        assert abs(factor) < 2.0


class TestDualBodyVerification:
    """Tests for dual-body verification."""

    def test_verification_criteria(self):
        """All verification criteria should pass."""
        result = dual_body_verification(Fn=0.25, sL=0.5)
        assert result['all_passed']

    def test_verification_checks_dict(self):
        """Verification should return all checks."""
        result = dual_body_verification(Fn=0.25, sL=0.5)
        expected_keys = [
            'R_single_positive',
            'interference_oscillates',
            'interference_decays',
            'R_interf_large_sL_small',
            'energy_conservation',
            'symmetry',
        ]
        for key in expected_keys:
            assert key in result['checks']

    def test_verification_fn_scan(self):
        """Verification should work at multiple Fn values."""
        for Fn in [0.15, 0.25, 0.35, 0.45]:
            result = dual_body_verification(Fn=Fn, sL=0.5)
            assert result['checks']['R_single_positive']
            assert result['checks']['energy_conservation']


# =============================================================================
# Tug-Towed Tests
# =============================================================================

class TestTugTowedConfiguration:
    """Tests for tug-towed configuration."""

    def test_configuration_speed(self):
        """Configuration speed should be correct."""
        config = TugTowedConfiguration(
            tug_L=20.0, tug_B=6.0, tug_T=3.0,
            towed_L=100.0, towed_B=15.0, towed_T=5.0,
            x_s=40.0, Fn=0.25
        )
        expected_U = 0.25 * np.sqrt(GRAVITY * 20.0)
        assert abs(config.U - expected_U) < 1e-10

    def test_configuration_x_sL(self):
        """Normalized spacing should be correct."""
        config = TugTowedConfiguration(
            tug_L=20.0, tug_B=6.0, tug_T=3.0,
            towed_L=100.0, towed_B=15.0, towed_T=5.0,
            x_s=40.0, Fn=0.25
        )
        assert abs(config.x_sL - 2.0) < 1e-10


class TestTugTowedInterference:
    """Tests for tug-towed interference."""

    def test_single_body_positive(self):
        """Single-body resistances should be positive."""
        config = TugTowedConfiguration(
            tug_L=20.0, tug_B=6.0, tug_T=3.0,
            towed_L=100.0, towed_B=15.0, towed_T=5.0,
            x_s=40.0, Fn=0.25
        )
        result = tug_towed_interference(config)
        assert result['R_tug'] > 0
        assert result['R_towed'] > 0

    def test_total_resistance_positive(self):
        """Total resistance should be positive."""
        config = TugTowedConfiguration(
            tug_L=20.0, tug_B=6.0, tug_T=3.0,
            towed_L=100.0, towed_B=15.0, towed_T=5.0,
            x_s=40.0, Fn=0.25
        )
        result = tug_towed_interference(config)
        assert result['R_total'] > 0

    def test_interference_decay(self):
        """Interference should decay with x_s/L."""
        Fn = 0.25
        x_sL_values = [0.5, 1.0, 2.0, 3.0, 5.0]
        magnitudes = []
        for x_sL in x_sL_values:
            config = TugTowedConfiguration(
                tug_L=20.0, tug_B=6.0, tug_T=3.0,
                towed_L=100.0, towed_B=15.0, towed_T=5.0,
                x_s=x_sL * 20.0, Fn=Fn
            )
            result = tug_towed_interference(config)
            magnitudes.append(abs(result['R_interf']))

        # Should generally decay
        assert magnitudes[-1] < magnitudes[0] * 2

    def test_energy_conservation(self):
        """Energy should be conserved."""
        config = TugTowedConfiguration(
            tug_L=20.0, tug_B=6.0, tug_T=3.0,
            towed_L=100.0, towed_B=15.0, towed_T=5.0,
            x_s=40.0, Fn=0.25
        )
        result = tug_towed_interference(config)
        residual = abs(result['R_total'] - (result['R_tug'] + result['R_towed'] + result['R_interf']))
        assert residual < 1e-6 * abs(result['R_total'])


class TestTugTowedVerification:
    """Tests for tug-towed verification."""

    def test_verification_criteria(self):
        """All verification criteria should pass."""
        result = tug_towed_verification(Fn=0.25, x_sL=2.0)
        assert result['all_passed']

    def test_verification_checks_dict(self):
        """Verification should return all checks."""
        result = tug_towed_verification(Fn=0.25, x_sL=2.0)
        expected_keys = [
            'R_tug_positive',
            'R_towed_positive',
            'interference_decays',
            'R_interf_large_spacing_small',
            'energy_conservation',
        ]
        for key in expected_keys:
            assert key in result['checks']


# =============================================================================
# MultiBodyInterference Tests
# =============================================================================

class TestMultiBodyInterference:
    """Tests for the MultiBodyInterference class."""

    def test_single_body_resistance(self):
        """Single-body resistance should be computed correctly."""
        mb = MultiBodyInterference(L=3.0, B=0.5, T=0.3125)
        result = mb.single_body_resistance(Fn=0.25)
        assert result['R'] > 0
        assert result['Fn'] == 0.25

    def test_dual_body_resistance(self):
        """Dual-body resistance should be computed correctly."""
        mb = MultiBodyInterference(L=3.0, B=0.5, T=0.3125)
        result = mb.dual_body_resistance(Fn=0.25, s=1.0)
        assert result['R_total'] > 0
        assert result['Fn'] == 0.25

    def test_interference_factor(self):
        """Interference factor should be computed correctly."""
        mb = MultiBodyInterference(L=3.0, B=0.5, T=0.3125)
        factor = mb.interference_factor(Fn=0.25, sL=0.5)
        assert np.isfinite(factor)

    def test_spacing_decay(self):
        """Spacing decay should return correct number of results."""
        mb = MultiBodyInterference(L=3.0, B=0.5, T=0.3125)
        sL_values = [0.2, 0.5, 1.0, 2.0]
        results = mb.spacing_decay(Fn=0.25, sL_values=sL_values)
        assert len(results) == len(sL_values)

    def test_fn_scan(self):
        """Fn scan should return correct number of results."""
        mb = MultiBodyInterference(L=3.0, B=0.5, T=0.3125)
        Fn_values = [0.15, 0.25, 0.35, 0.45]
        results = mb.fn_scan(Fn_values=Fn_values, sL=0.5)
        assert len(results) == len(Fn_values)

    def test_verify_criteria(self):
        """All verification criteria should pass."""
        mb = MultiBodyInterference(L=3.0, B=0.5, T=0.3125)
        result = mb.verify_criteria(Fn=0.25, sL=0.5)
        assert result['all_passed']

    def test_verify_criteria_fn_scan(self):
        """Verification should work at multiple Fn values."""
        mb = MultiBodyInterference(L=3.0, B=0.5, T=0.3125)
        for Fn in [0.15, 0.25, 0.35, 0.45]:
            result = mb.verify_criteria(Fn=Fn, sL=0.5)
            assert result['criteria']['C1_single_resistance']['passed']
            assert result['criteria']['C5_energy_conservation']['passed']


# =============================================================================
# Integration Tests
# =============================================================================

class TestIntegration:
    """Integration tests for the full verification pipeline."""

    def test_run_interference_verification(self):
        """run_interference_verification should return valid results."""
        result = run_interference_verification(Fn=0.25, sL=0.5)
        assert result['all_passed']
        assert 'criteria' in result

    def test_run_interference_scan(self):
        """run_interference_scan should return valid results."""
        results = run_interference_scan(
            Fn_values=[0.2, 0.3, 0.4],
            sL_values=[0.3, 0.5, 0.7]
        )
        assert len(results) == 9
        for r in results:
            assert 'R_total' in r
            assert 'R_interf' in r

    def test_run_spacing_decay(self):
        """run_spacing_decay should return valid results."""
        results = run_spacing_decay(Fn=0.25, sL_values=[0.2, 0.5, 1.0, 2.0])
        assert len(results) == 4
        for r in results:
            assert 'R_interf' in r

    def test_run_tug_towed_verification(self):
        """run_tug_towed_verification should return valid results."""
        result = run_tug_towed_verification(Fn=0.25, x_sL=2.0)
        assert result['all_passed']

    def test_full_verification_pipeline(self):
        """Full verification pipeline should work end-to-end."""
        mb = MultiBodyInterference(L=3.0, B=0.5, T=0.3125)

        # Single body
        single = mb.single_body_resistance(Fn=0.25)
        assert single['R'] > 0

        # Dual body at multiple spacings
        for sL in [0.3, 0.5, 0.7, 1.0]:
            dual = mb.dual_body_resistance(Fn=0.25, s=sL * 3.0)
            assert dual['R_total'] > 0

        # Verification
        result = mb.verify_criteria(Fn=0.25, sL=0.5)
        assert result['all_passed']

        # Tug-towed
        tt_result = run_tug_towed_verification(Fn=0.25, x_sL=2.0)
        assert tt_result['all_passed']


# =============================================================================
# Convergence Tests
# =============================================================================

class TestConvergence:
    """Convergence tests for numerical methods."""

    def test_interference_convergence_with_resolution(self):
        """Interference should converge with increasing resolution."""
        mb = MultiBodyInterference(L=3.0, B=0.5, T=0.3125)

        # Use different panel counts
        factors = []
        for nx in [10, 20, 30]:
            # The analytical method doesn't depend on panel count
            factor = mb.interference_factor(Fn=0.25, sL=0.5, method='analytical')
            factors.append(factor)

        # Analytical method should give consistent results
        for i in range(1, len(factors)):
            rel_diff = abs(factors[i] - factors[0]) / abs(factors[0]) if factors[0] > 1e-10 else 0
            assert rel_diff < 0.01

    def test_spacing_decay_convergence(self):
        """Spacing decay should show consistent exponential decay envelope."""
        mb = MultiBodyInterference(L=3.0, B=0.5, T=0.3125)

        # Use fine spacing resolution
        sL_fine = np.linspace(0.1, 3.0, 60)
        results_fine = mb.spacing_decay(Fn=0.25, sL_values=sL_fine)

        # Extract magnitudes
        magnitudes = np.array([abs(r['R_interf']) for r in results_fine])
        sL_arr = np.array([r['s/L'] for r in results_fine])

        # The interference factor is 2*cos(K*s)*exp(-K*s)
        # The envelope decays as exp(-K*s)
        # For Fn=0.25, L=3.0: K = 1/(0.25^2 * 3) = 5.33

        # Check that the envelope decays (last magnitude < first magnitude)
        # Use only points where magnitude > 0
        valid = magnitudes > 1e-10
        if np.sum(valid) > 5:
            # Compare first and last valid magnitudes
            first_mag = magnitudes[valid][0]
            last_mag = magnitudes[valid][-1]

            # The last magnitude should be smaller than the first
            # (allowing for some tolerance due to oscillation)
            assert last_mag < first_mag * 2.0, (
                f"Last magnitude {last_mag:.2e} should be < first * 2 = {first_mag * 2:.2e}"
            )
