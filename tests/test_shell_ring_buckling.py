"""Regression test for TP-CYLSHELL-EXT-PRESS: thin cylindrical shell under
uniform external pressure vs Timoshenko & Gere long-tube formula.

This test verifies that the ``CylindricalShellExternalPressure`` solver
reproduces the classical formula ``p_cr = E / (4 (1 - nu^2)) * (t / R)^3``
within 1e-9 relative error, and that the minimum over n=2..8 occurs at n=2.
"""

import pytest
import numpy as np
from tensorphysics.fem_classical.shell_ring_buckling import (
    CylindricalShellExternalPressure,
    ring_buckling_pressure,
    ring_buckling_minimum,
)


class TestCylindricalShellExternalPressure:
    """Tests for cylindrical shell external-pressure buckling."""

    @pytest.fixture
    def params(self):
        """Standard test parameters from the benchmark."""
        return {
            "R": 0.5,
            "t": 0.005,
            "E": 206e9,
            "nu": 0.3,
            "n_modes": [2, 3, 4, 5, 6, 7, 8],
        }

    def test_reference_formula(self, params):
        """Verify the closed-form reference value."""
        E, nu, t, R = params["E"], params["nu"], params["t"], params["R"]
        ref_p_cr = E / (4.0 * (1.0 - nu ** 2)) * (t / R) ** 3
        assert abs(ref_p_cr - 56593.4065934066) < 1e-6

    def test_ring_buckling_pressure_n2(self, params):
        """Verify p_cr for n=2 mode."""
        p_n2 = ring_buckling_pressure(2, params["E"], params["nu"],
                                      params["t"], params["R"])
        ref_p_cr = params["E"] / (4.0 * (1.0 - params["nu"] ** 2)) * (
            params["t"] / params["R"]) ** 3
        assert abs(p_n2 - ref_p_cr) / ref_p_cr < 1e-9

    def test_ring_buckling_minimum(self, params):
        """Verify minimum p_cr occurs at n=2."""
        min_result = ring_buckling_minimum(params["E"], params["nu"],
                                           params["t"], params["R"],
                                           n_min=2, n_max=8)
        assert min_result["n_crit"] == 2
        ref_p_cr = params["E"] / (4.0 * (1.0 - params["nu"] ** 2)) * (
            params["t"] / params["R"]) ** 3
        assert abs(min_result["p_cr"] - ref_p_cr) / ref_p_cr < 1e-9

    def test_solver_buckling_minimum(self, params):
        """Verify CylindricalShellExternalPressure solver."""
        solver = CylindricalShellExternalPressure(**params)
        min_result = solver.buckling_minimum()
        assert min_result["n_crit"] == 2
        ref_p_cr = params["E"] / (4.0 * (1.0 - params["nu"] ** 2)) * (
            params["t"] / params["R"]) ** 3
        assert abs(min_result["p_cr"] - ref_p_cr) / ref_p_cr < 1e-9

    def test_mode_curve_monotonic(self, params):
        """Verify p_n increases with n for n >= 2."""
        solver = CylindricalShellExternalPressure(**params)
        curve = solver.mode_curve()
        p_vals = [curve[n] for n in params["n_modes"]]
        # p_n should be strictly increasing for n >= 2
        for i in range(1, len(p_vals)):
            assert p_vals[i] > p_vals[i - 1], f"p_{params['n_modes'][i]} <= p_{params['n_modes'][i-1]}"

    def test_solver_n_crit(self, params):
        """Verify solver returns correct n_crit."""
        solver = CylindricalShellExternalPressure(**params)
        min_result = solver.buckling_minimum()
        assert min_result["n_crit"] == 2
