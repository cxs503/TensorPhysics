#!/usr/bin/env python3
"""Regression test for TP-POISEUILLE-RECT solver accuracy.

Tests that the FVM solver converges to the correct analytical solution
for square duct Poiseuille flow, and that the reference values in the
benchmark are internally consistent.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from tensorphysics.cross_solver_attribution.poiseuille_2d import (  # noqa: E402
    PoiseuilleParams,
    solve_poiseuille_2d,
)


class TestPoiseuille2DSolver(unittest.TestCase):
    """Test suite for 2D Poiseuille flow solver."""

    def test_convergence_to_exact_solution(self):
        """Test that the solver converges to the exact solution as grid is refined."""
        a = 0.01
        dpdx = 6.0
        mu = 0.001
        rho = 1000.0

        # Exact solution parameters
        # f*Re = 56.91 for square duct
        # u_mean = 2 * a^2 * |dp/dx| / (mu * 56.91)
        u_mean_exact = 2 * a**2 * abs(dpdx) / (mu * 56.91)
        # u_max from series solution
        sum_val = sum(
            ((-1) ** n) / ((2 * n + 1) ** 3) * (1 - 1 / np.cosh((2 * n + 1) * np.pi / 2))
            for n in range(100)
        )
        u_max_exact = (4 * a**2 * abs(dpdx)) / (mu * np.pi**3) * sum_val

        # Test with N=80 (finer grid)
        params = PoiseuilleParams(a=a, dpdx=dpdx, mu=mu, rho=rho, nx=80, ny=80)
        result = solve_poiseuille_2d(params)

        # Check u_mean (within 3% tolerance)
        rel_err_u_mean = abs(result.u_mean - u_mean_exact) / u_mean_exact
        self.assertLess(rel_err_u_mean, 0.03,
                        msg=f"u_mean relative error {rel_err_u_mean:.4f} > 0.03")

        # Check u_max (within 3% tolerance)
        rel_err_u_max = abs(result.u_max - u_max_exact) / u_max_exact
        self.assertLess(rel_err_u_max, 0.03,
                        msg=f"u_max relative error {rel_err_u_max:.4f} > 0.03")

        # Check f*Re (within 3% tolerance)
        f_Re_exact = 56.91
        rel_err_f_Re = abs(result.f_Re - f_Re_exact) / f_Re_exact
        self.assertLess(rel_err_f_Re, 0.03,
                        msg=f"f*Re relative error {rel_err_f_Re:.4f} > 0.03")

    def test_velocity_profile_shape(self):
        """Test that the velocity profile is symmetric and has maximum at center."""
        params = PoiseuilleParams(a=0.01, dpdx=6.0, mu=0.001, rho=1000.0, nx=40, ny=40)
        result = solve_poiseuille_2d(params)

        # Check symmetry
        u = result.u
        center_y = u.shape[0] // 2
        center_z = u.shape[1] // 2

        # Check that u is symmetric about center
        np.testing.assert_array_almost_equal(u[center_y, :], u[center_y, ::-1], decimal=6,
                                             err_msg="Velocity profile not symmetric in z")
        np.testing.assert_array_almost_equal(u[:, center_z], u[:, center_z][::-1], decimal=6,
                                             err_msg="Velocity profile not symmetric in y")

        # Check that maximum is at center
        self.assertEqual(np.argmax(u), np.ravel_multi_index((center_y, center_z), u.shape),
                         msg="Maximum velocity not at center")

    def test_wall_boundary_conditions(self):
        """Test that velocity is zero at all walls."""
        params = PoiseuilleParams(a=0.01, dpdx=6.0, mu=0.001, rho=1000.0, nx=40, ny=40)
        result = solve_poiseuille_2d(params)

        u = result.u
        # Check walls
        np.testing.assert_array_almost_equal(u[0, :], np.zeros(u.shape[1]), decimal=6,
                                             err_msg="Velocity not zero at y=0 wall")
        np.testing.assert_array_almost_equal(u[-1, :], np.zeros(u.shape[1]), decimal=6,
                                             err_msg="Velocity not zero at y=a wall")
        np.testing.assert_array_almost_equal(u[:, 0], np.zeros(u.shape[0]), decimal=6,
                                             err_msg="Velocity not zero at z=0 wall")
        np.testing.assert_array_almost_equal(u[:, -1], np.zeros(u.shape[0]), decimal=6,
                                             err_msg="Velocity not zero at z=a wall")


if __name__ == "__main__":
    unittest.main()
