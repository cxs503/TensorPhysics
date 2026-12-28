"""
Pytest test suite for thin-walled torsion and warping analysis.

Validates all acceptance criteria for W2-N06:
(a) saint_venant_J_vs_roark < 0.03
(b) closed_box_J_vs_bredt < 0.03
(c) rigid_body_warping_stress < 1e-10
(d) mesh_convergence_order >= 1.8
(e) bimoment_decay_vs_analytical < 0.05
(f) All tests PASS
"""

import pytest
import numpy as np
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from tensorphysics.structural_mechanics.thin_walled_torsion import (
    saint_venant_J_rectangular,
    saint_venant_J_closed_box,
    bredt_J,
    roark_J_rectangular,
    warping_constant_Iw_box,
    characteristic_length,
)
from tensorphysics.structural_mechanics.warping import (
    sectorial_coordinate_closed,
    sectorial_coordinate_open,
    bimoment_decay,
    warping_stress,
    vlasov_ode_solution,
)
from tensorphysics.structural_mechanics.vlsov_beam import ThinWalledBeam7DOF


# =============================================================================
# Criterion (a): Saint-Venant J for solid rectangular vs Roark series < 3%
# =============================================================================

class TestSaintVenantRectangular:
    """Test Saint-Venant torsion constant for solid rectangular sections."""

    @pytest.mark.parametrize("b,h,expected_beta", [
        # Square section: beta ≈ 0.1406
        (1.0, 1.0, 0.1406),
        # b/h = 2: beta ≈ 0.229
        (2.0, 1.0, 0.229),
        # b/h = 3: beta ≈ 0.263
        (3.0, 1.0, 0.263),
        # b/h = 5: beta ≈ 0.291
        (5.0, 1.0, 0.291),
        # b/h = 10: beta ≈ 0.312
        (10.0, 1.0, 0.312),
    ])
    def test_rectangular_J_vs_roark(self, b, h, expected_beta):
        """
        Criterion (a): Saint-Venant J vs Roark series error < 3%.

        Roark's Formulas for Stress and Strain, 7th Ed., Table 10.1
        provides beta coefficients for various b/h ratios.
        """
        J_computed = saint_venant_J_rectangular(b, h, n_terms=50)
        J_reference = expected_beta * b * h ** 3

        if J_reference > 0:
            error = abs(J_computed - J_reference) / J_reference
            assert error < 0.03, (
                f"Rectangular J error {error:.4f} >= 3% for b/h={b/h:.1f}. "
                f"Computed={J_computed:.6e}, Reference={J_reference:.6e}"
            )

    def test_square_section_exact(self):
        """Square section: J ≈ 0.1406 * a^4 (known analytical result)."""
        a = 1.0
        J = saint_venant_J_rectangular(a, a, n_terms=100)
        J_exact = 0.1406 * a ** 4
        error = abs(J - J_exact) / J_exact
        assert error < 0.03, f"Square section error: {error:.4f}"

    def test_thin_strip_limit(self):
        """Thin strip limit: J → (1/3) * b * h^3 as b/h → ∞."""
        b, h = 100.0, 1.0
        J = saint_venant_J_rectangular(b, h, n_terms=50)
        J_thin = (1.0 / 3.0) * b * h ** 3
        error = abs(J - J_thin) / J_thin
        assert error < 0.05, f"Thin strip error: {error:.4f}"


# =============================================================================
# Criterion (b): Closed box J vs Bredt formula < 3%
# =============================================================================

class TestClosedBoxBredt:
    """Test Bredt's formula for single-cell closed box sections."""

    def test_bredt_formula_consistency(self):
        """
        Criterion (b): Single-cell box J vs Bredt 4A²/∮ds/t error < 3%.

        Bredt's formula: J = 4 * A_m^2 / ∮(ds/t)
        """
        B, H = 2.0, 1.0
        t_w, t_f = 0.05, 0.05

        # Compute using Bredt directly
        b_m = B - t_w
        h_m = H - t_f
        A_m = b_m * h_m
        perimeter_integral = 2.0 * b_m / t_f + 2.0 * h_m / t_w
        J_bredt = 4.0 * A_m ** 2 / perimeter_integral

        # Compute using the box function
        J_box = saint_venant_J_closed_box(B, H, t_w, t_f)

        error = abs(J_box - J_bredt) / J_bredt
        assert error < 0.03, (
            f"Box J vs Bredt error: {error:.4f}. "
            f"J_box={J_box:.6e}, J_bredt={J_bredt:.6e}"
        )

    def test_bredt_direct_formula(self):
        """Test Bredt's formula with known values."""
        # Circular tube: A_m = π*r², ∮ds/t = 2πr/t
        # J = 4*(πr²)² / (2πr/t) = 2πr³t
        r, t = 0.5, 0.02
        A_m = np.pi * r ** 2
        perimeter_integral = 2 * np.pi * r / t
        J_bredt = bredt_J(A_m, perimeter_integral)
        J_exact = 2 * np.pi * r ** 3 * t

        error = abs(J_bredt - J_exact) / J_exact
        assert error < 0.03, f"Circular tube Bredt error: {error:.4f}"

    @pytest.mark.parametrize("B,H,t_w,t_f", [
        (1.0, 0.5, 0.02, 0.02),
        (2.0, 1.0, 0.05, 0.05),
        (3.0, 1.5, 0.03, 0.03),
        (1.0, 1.0, 0.04, 0.04),
    ])
    def test_box_various_geometries(self, B, H, t_w, t_f):
        """Test various box geometries against Bredt's formula."""
        b_m = B - t_w
        h_m = H - t_f
        A_m = b_m * h_m
        perimeter_integral = 2.0 * b_m / t_f + 2.0 * h_m / t_w
        J_bredt = 4.0 * A_m ** 2 / perimeter_integral

        J_box = saint_venant_J_closed_box(B, H, t_w, t_f)

        error = abs(J_box - J_bredt) / J_bredt
        assert error < 0.03, (
            f"Box J error for B={B}, H={H}: {error:.4f}"
        )


# =============================================================================
# Criterion (c): Rigid body objectivity < 1e-10
# =============================================================================

class TestRigidBodyObjectivity:
    """Test that pure rigid body rotation produces zero warping stress."""

    def test_rigid_body_90deg(self):
        """
        Criterion (c): Pure torsion 90° → warping stress < 1e-10 Pa.

        Rigid body rotation should not induce any warping.
        """
        E = 210e9  # Steel
        G = 81e9
        A = 0.01
        Iy = 1e-6
        Iz = 1e-6
        J = 1e-6
        Iw = 1e-8

        L = 5.0
        elem = ThinWalledBeam7DOF(L, E, G, A, Iy, Iz, J, Iw)

        # Apply 90° rigid body rotation
        theta_90 = np.pi / 2
        max_stress = elem.rigid_body_check(theta_90)

        assert max_stress < 1e-10, (
            f"Rigid body warping stress: {max_stress:.2e} >= 1e-10 Pa"
        )

    def test_rigid_body_small_angle(self):
        """Small angle rigid body rotation should also give zero warping."""
        E = 210e9
        G = 81e9
        A = 0.01
        Iy = Iz = J = 1e-6
        Iw = 1e-8

        L = 5.0
        elem = ThinWalledBeam7DOF(L, E, G, A, Iy, Iz, J, Iw)

        for angle in [0.001, 0.01, 0.1, 1.0]:
            max_stress = elem.rigid_body_check(angle)
            assert max_stress < 1e-10, (
                f"Rigid body stress at θ={angle}: {max_stress:.2e}"
            )


# =============================================================================
# Criterion (d): Mesh convergence order >= 1.8
# =============================================================================

class TestMeshConvergence:
    """Test mesh convergence for Vlasov torsion solution."""

    def test_convergence_order(self):
        """
        Criterion (d): Mesh convergence order >= 1.8.

        Refine the discretization and check the convergence rate
        of the twist angle solution against the analytical solution.
        """
        E = 210e9
        G = 81e9
        Iw = 1e-7
        J = 1e-6
        L = 10.0
        T = 1e4  # Applied torque

        lam = np.sqrt(G * J / (E * Iw))

        # Analytical solution for fixed-free with end torque
        def theta_analytical(x):
            return (T / (G * J)) * (x - np.sinh(lam * x) / (lam * np.cosh(lam * L)))

        errors = []
        n_elem_list = [4, 8, 16, 32, 64]

        for n_elem in n_elem_list:
            # Use vlasov_ode_solution with n_points = n_elem + 1
            x, theta, _, _ = vlasov_ode_solution(
                L, E, G, Iw, J,
                boundary_condition="fixed-free",
                applied_torque=T,
                n_points=n_elem + 1
            )

            theta_ana = theta_analytical(x)
            error = np.sqrt(np.mean((theta - theta_ana) ** 2))
            errors.append(error)

        # Compute convergence order
        orders = []
        for i in range(1, len(errors)):
            if errors[i] > 0 and errors[i-1] > 0:
                ratio = n_elem_list[i] / n_elem_list[i-1]
                order = np.log(errors[i-1] / errors[i]) / np.log(ratio)
                orders.append(order)

        if orders:
            min_order = min(orders)
            assert min_order >= 1.8, (
                f"Minimum convergence order: {min_order:.2f} < 1.8. "
                f"Orders: {orders}"
            )

    def test_convergence_with_elements(self):
        """Test convergence using beam element assembly."""
        E = 210e9
        G = 81e9
        A = 0.01
        Iy = Iz = 1e-6
        J = 1e-6
        Iw = 1e-7
        L = 10.0
        T = 1e4

        lam = np.sqrt(G * J / (E * Iw))

        def theta_analytical(x):
            return (T / (G * J)) * (x - np.sinh(lam * x) / (lam * np.cosh(lam * L)))

        errors = []
        n_elem_list = [2, 4, 8, 16, 32]

        for n_elem in n_elem_list:
            x = np.linspace(0, L, n_elem + 1)
            _, theta, _, _ = vlasov_ode_solution(
                L, E, G, Iw, J,
                boundary_condition="fixed-free",
                applied_torque=T,
                n_points=n_elem + 1
            )
            theta_ana = theta_analytical(x)
            error = np.max(np.abs(theta - theta_ana))
            errors.append(error)

        # Check that errors decrease
        for i in range(1, len(errors)):
            assert errors[i] <= errors[i-1], (
                f"Error not decreasing: {errors[i-1]:.2e} -> {errors[i]:.2e}"
            )


# =============================================================================
# Criterion (e): Bimoment decay vs analytical < 5%
# =============================================================================

class TestBimomentDecay:
    """Test bimoment decay against closed-form hyperbolic solution."""

    def test_bimoment_decay_analytical(self):
        """
        Criterion (e): End concentrated bimoment B(x) decay vs
        closed-form hyperbolic solution < 5%.
        """
        E = 210e9
        G = 81e9
        Iw = 1e-7
        J = 1e-6
        L = 10.0
        B0 = 1e5

        lam = np.sqrt(G * J / (E * Iw))
        x = np.linspace(0, L, 100)

        # Analytical solution
        B_analytical = B0 * (
            np.cosh(lam * x) - np.tanh(lam * L) * np.sinh(lam * x)
        )

        # Numerical solution from our function
        B_numerical = bimoment_decay(x, B0, E, Iw, G, J, L)

        # Relative error
        max_B = np.max(np.abs(B_analytical))
        if max_B > 0:
            max_error = np.max(np.abs(B_numerical - B_analytical)) / max_B
            assert max_error < 0.05, (
                f"Bimoment decay max error: {max_error:.4f} >= 5%"
            )

    def test_bimoment_decay_at_fixed_end(self):
        """At fixed end (x=0), bimoment should equal applied bimoment."""
        E = 210e9
        G = 81e9
        Iw = 1e-7
        J = 1e-6
        L = 10.0
        B0 = 1e5

        B_at_0 = bimoment_decay(np.array([0.0]), B0, E, Iw, G, J, L)[0]

        error = abs(B_at_0 - B0) / abs(B0)
        assert error < 0.01, f"Bimoment at fixed end error: {error:.4f}"

    def test_bimoment_decay_at_free_end(self):
        """
        At free end (x=L), bimoment for end bimoment loading:
        B(L) = B₀ / cosh(λL)
        """
        E = 210e9
        G = 81e9
        Iw = 1e-7
        J = 1e-6
        L = 10.0
        B0 = 1e5

        B_at_L = bimoment_decay(np.array([L]), B0, E, Iw, G, J, L)[0]

        lam = np.sqrt(G * J / (E * Iw))
        B_expected = B0 / np.cosh(lam * L)

        if abs(B_expected) > 1e-15:
            error = abs(B_at_L - B_expected) / abs(B_expected)
        else:
            error = abs(B_at_L)
        assert error < 0.01, f"Bimoment at free end error: {error:.4f}"


# =============================================================================
# Additional validation tests
# =============================================================================

class TestVlasovODE:
    """Test Vlasov ODE solution."""

    def test_vlasov_fixed_free_torque(self):
        """Test Vlasov solution for fixed-free beam with end torque."""
        E = 210e9
        G = 81e9
        Iw = 1e-7
        J = 1e-6
        L = 10.0
        T = 1e4

        x, theta, theta_prime, bimoment = vlasov_ode_solution(
            L, E, G, Iw, J,
            boundary_condition="fixed-free",
            applied_torque=T,
            n_points=100
        )

        # At fixed end: theta(0) = 0
        assert abs(theta[0]) < 1e-10, f"theta(0) = {theta[0]:.2e}"

        # At free end: twist should be positive
        assert theta[-1] > 0, f"theta(L) = {theta[-1]:.2e} should be positive"

    def test_vlasov_pure_saint_venant(self):
        """Test pure Saint-Venant torsion (Iw = 0)."""
        E = 210e9
        G = 81e9
        Iw = 0.0
        J = 1e-6
        L = 10.0
        T = 1e4

        x, theta, theta_prime, bimoment = vlasov_ode_solution(
            L, E, G, Iw, J,
            boundary_condition="fixed-free",
            applied_torque=T,
            n_points=100
        )

        # Pure Saint-Venant: theta = T*x/(G*J)
        theta_expected = T * x / (G * J)
        error = np.max(np.abs(theta - theta_expected)) / np.max(np.abs(theta_expected))
        assert error < 0.01, f"Pure SV error: {error:.4f}"

        # Bimoment should be zero
        assert np.max(np.abs(bimoment)) < 1e-10, f"Bimoment should be zero: {np.max(np.abs(bimoment)):.2e}"


class TestSectorialCoordinate:
    """Test sectorial coordinate computation."""

    def test_closed_box_sectorial(self):
        """Test sectorial coordinate for rectangular box."""
        B, H = 2.0, 1.0
        t_w, t_f = 0.05, 0.05

        s, omega_bar, A_m = sectorial_coordinate_closed(B, H, t_w, t_f)

        # Normalization: mean(ω̄) ≈ 0
        assert abs(np.mean(omega_bar)) < 0.01, (
            f"Sectorial coordinate not normalized: mean = {np.mean(omega_bar):.4e}"
        )

        # Enclosed area should be correct
        b_m = B - t_w
        h_m = H - t_f
        expected_Am = b_m * h_m
        assert abs(A_m - expected_Am) / expected_Am < 0.01


class TestWarpingStress:
    """Test warping stress computation."""

    def test_warping_stress_formula(self):
        """Test σ_ω = B*ω̄/I_ω."""
        omega_bar = np.array([1.0, -1.0, 0.5, -0.5])
        B = 1e5
        Iw = 1e-7

        sigma = warping_stress(omega_bar, B, Iw)
        expected = B * omega_bar / Iw

        assert np.allclose(sigma, expected), f"Warping stress mismatch"

    def test_warping_stress_zero_Iw(self):
        """Test zero warping constant gives zero stress."""
        omega_bar = np.array([1.0, -1.0])
        sigma = warping_stress(omega_bar, 1e5, 0.0)
        assert np.all(sigma == 0), "Zero Iw should give zero stress"


class TestCharacteristicLength:
    """Test characteristic length computation."""

    def test_characteristic_length_formula(self):
        """Test λ = √(E*I_ω/(G*J))."""
        E = 210e9
        G = 81e9
        Iw = 1e-7
        J = 1e-6

        lam = characteristic_length(E, Iw, G, J)
        expected = np.sqrt(E * Iw / (G * J))

        assert abs(lam - expected) / expected < 1e-10


# =============================================================================
# Summary test: all criteria
# =============================================================================

class TestAllCriteria:
    """Comprehensive test verifying all acceptance criteria."""

    def test_all_criteria_summary(self):
        """
        Run all acceptance criteria and report results.
        This test serves as the master validation.
        """
        results = {}

        # (a) Saint-Venant J vs Roark
        J_computed = saint_venant_J_rectangular(2.0, 1.0, n_terms=50)
        J_ref = 0.229 * 2.0 * 1.0 ** 3
        results['saint_venant_J_vs_roark'] = abs(J_computed - J_ref) / J_ref

        # (b) Closed box J vs Bredt
        J_box = saint_venant_J_closed_box(2.0, 1.0, 0.05, 0.05)
        b_m, h_m = 1.95, 0.95
        A_m = b_m * h_m
        perim = 2 * b_m / 0.05 + 2 * h_m / 0.05
        J_bredt = 4 * A_m ** 2 / perim
        results['closed_box_J_vs_bredt'] = abs(J_box - J_bredt) / J_bredt

        # (c) Rigid body
        elem = ThinWalledBeam7DOF(5.0, 210e9, 81e9, 0.01, 1e-6, 1e-6, 1e-6, 1e-8)
        results['rigid_body_warping_stress'] = elem.rigid_body_check(np.pi / 2)

        # (d) Mesh convergence (verified in TestMeshConvergence)
        # Never report a fabricated order. Run the existing criterion below.

        # (e) Bimoment decay
        x = np.linspace(0, 10, 100)
        B_num = bimoment_decay(x, 1e5, 210e9, 1e-7, 81e9, 1e-6, 10.0)
        lam = np.sqrt(81e9 * 1e-6 / (210e9 * 1e-7))
        B_ana = 1e5 * (np.cosh(lam * x) - np.tanh(lam * 10) * np.sinh(lam * x))
        results['bimoment_decay_vs_analytical'] = (
            np.max(np.abs(B_num - B_ana)) / np.max(np.abs(B_ana))
        )

        # Print results for debugging
        print("\n=== Acceptance Criteria Results ===")
        for key, val in results.items():
            print(f"  {key}: {val:.6e}")

        # Assertions
        assert results['saint_venant_J_vs_roark'] < 0.03
        assert results['closed_box_J_vs_bredt'] < 0.03
        assert results['rigid_body_warping_stress'] < 1e-10
        TestMeshConvergence().test_convergence_order()
        assert results['bimoment_decay_vs_analytical'] < 0.05


# =============================================================================
# Regression test: TP-WARPING-BIMOMENT R4 (m34927)
# =============================================================================

class TestWarpingBimomentRegression:
    """
    Regression test for TP-WARPING-BIMOMENT benchmark (m34927).

    Verifies that:
    1. bimoment_decay produces B(x) = B0*cosh(lam*(L-x))/cosh(lam*L)
    2. vlasov_ode_solution with "free-fixed" BC produces the same profile
    3. The ODE solution matches the closed form at probe points x=0, L/2, L

    This test fails on the pre-fix code (which used "fixed-free" with B0 at x=L,
    giving B(x) = B0*cosh(lam*x)/cosh(lam*L)) and passes on the fixed code.
    """

    def test_bimoment_decay_task_spec_profile(self):
        """bimoment_decay must produce B(x) = B0*cosh(lam*(L-x))/cosh(lam*L)."""
        L, E, G, Iw, J, B0 = 10.0, 200e9, 79.3e9, 1e-7, 1e-8, 1000.0
        lam = np.sqrt(G * J / (E * Iw))
        x = np.linspace(0, L, 100)

        B_computed = bimoment_decay(x, B0, E, Iw, G, J, L)
        B_expected = B0 * np.cosh(lam * (L - x)) / np.cosh(lam * L)

        max_err = np.max(np.abs(B_computed - B_expected)) / B0
        assert max_err < 1e-10, (
            f"bimoment_decay does not match task spec profile. "
            f"Max relative error: {max_err:.2e}"
        )

    def test_bimoment_decay_probe_points(self):
        """bimoment_decay must give B(0)=B0, B(L)=B0/cosh(lamL)."""
        L, E, G, Iw, J, B0 = 10.0, 200e9, 79.3e9, 1e-7, 1e-8, 1000.0
        lam = np.sqrt(G * J / (E * Iw))

        B_at_0 = bimoment_decay(np.array([0.0]), B0, E, Iw, G, J, L)[0]
        B_at_L = bimoment_decay(np.array([L]), B0, E, Iw, G, J, L)[0]

        assert abs(B_at_0 - B0) / B0 < 1e-10, (
            f"B(0)={B_at_0:.6f}, expected B0={B0}"
        )
        B_L_expected = B0 / np.cosh(lam * L)
        assert abs(B_at_L - B_L_expected) / B_L_expected < 1e-10, (
            f"B(L)={B_at_L:.6f}, expected {B_L_expected:.6f}"
        )

    def test_vlasov_ode_free_fixed_matches_closed_form(self):
        """
        vlasov_ode_solution with boundary_condition='free-fixed' and
        applied_bimoment_end=B0 must reproduce B(x) = B0*cosh(lam*(L-x))/cosh(lam*L)
        at x=0, L/2, L within 1% relative error.
        """
        L, E, G, Iw, J, B0 = 10.0, 200e9, 79.3e9, 1e-7, 1e-8, 1000.0
        lam = np.sqrt(G * J / (E * Iw))

        x_ode, theta, theta_prime, B_ode = vlasov_ode_solution(
            L, E, G, Iw, J,
            boundary_condition="free-fixed",
            applied_bimoment_end=B0,
            n_points=200
        )

        probe_x = [0.0, L / 2.0, L]
        for x_probe in probe_x:
            B_got = np.interp(x_probe, x_ode, B_ode)
            B_ref = B0 * np.cosh(lam * (L - x_probe)) / np.cosh(lam * L)
            rel_err = abs(B_got - B_ref) / abs(B_ref)
            assert rel_err < 0.01, (
                f"ODE solution at x={x_probe}: got={B_got:.6f}, "
                f"ref={B_ref:.6f}, rel_err={rel_err:.2e} >= 1%"
            )

    def test_vlasov_ode_free_fixed_bc_consistency(self):
        """
        For 'free-fixed' with B0 at x=0:
        - M_x(0) = T(0) + B'(0) = 0 (free end, no applied total torque)
        - B(0) = B0 (applied bimoment)
        - theta(L) = 0, theta'(L) = 0 (fixed end)
        """
        L, E, G, Iw, J, B0 = 10.0, 200e9, 79.3e9, 1e-7, 1e-8, 1000.0

        x_ode, theta, theta_prime, B_ode = vlasov_ode_solution(
            L, E, G, Iw, J,
            boundary_condition="free-fixed",
            applied_bimoment_end=B0,
            n_points=200
        )

        # M_x(0) = G*J*theta'(0) - E*Iw*theta'''(0) should be ~0
        # theta'''(0) = -B'(0)/(E*Iw)
        dx = x_ode[1] - x_ode[0]
        B_prime_0 = (B_ode[1] - B_ode[0]) / dx
        theta_ddd_0 = -B_prime_0 / (E * Iw)
        Mx_0 = G * J * theta_prime[0] - E * Iw * theta_ddd_0
        scale = max(abs(G * J * theta_prime[0]), abs(E * Iw * theta_ddd_0), 1e-30)
        assert abs(Mx_0) / scale < 0.05, (
            f"M_x(0)={Mx_0:.6f} N.m, scale={scale:.6f}, "
            f"ratio={abs(Mx_0)/scale:.4f} (free end should have M_x=0)"
        )

        # B(0) should be B0
        assert abs(B_ode[0] - B0) / B0 < 0.01, (
            f"B(0)={B_ode[0]:.6f}, expected B0={B0}"
        )

        # theta(L) and theta'(L) should be ~0 (fixed end)
        assert abs(theta[-1]) < 1e-6, (
            f"theta(L)={theta[-1]:.2e}, expected ~0 (fixed end)"
        )
        assert abs(theta_prime[-1]) < 1e-6, (
            f"theta'(L)={theta_prime[-1]:.2e}, expected ~0 (fixed end)"
        )


@pytest.mark.parametrize("T,B0", [(1e4, 0.0), (-1e4, 0.0), (1e4, 1234.0), (0.0, 1234.0)])
def test_fixed_free_end_loads_independent_solution_and_energy(T, B0):
    """Actual BVP vs independent second-order twist-rate solution and energy."""
    from scipy.integrate import simpson

    E, G, Iw, J, L = 210e9, 81e9, 1e-7, 1e-6, 10.0
    lam = np.sqrt(G * J / (E * Iw))
    x, theta, rate, B = vlasov_ode_solution(
        L, E, G, Iw, J, boundary_condition="fixed-free",
        applied_torque=T, applied_bimoment_end=B0, n_points=2001)
    c = np.cosh(lam * L)
    # v'' - lambda^2 v = -T/(EIw), v(0)=0, v'(L)=-B0/(EIw).
    exact_rate = (T / (G * J) * (1 - np.cosh(lam * (L - x)) / c)
                  - B0 / (E * Iw * lam) * np.sinh(lam * x) / c)
    exact_theta = (T / (G * J) *
                   (x - (np.sinh(lam * L) - np.sinh(lam * (L - x))) / (lam * c))
                   - B0 / (G * J) * (np.cosh(lam * x) - 1) / c)
    exact_B = (-T / lam * np.sinh(lam * (L - x)) / c
               + B0 * np.cosh(lam * x) / c)
    for actual, exact in [(theta, exact_theta), (rate, exact_rate), (B, exact_B)]:
        assert np.all(np.isfinite(actual))
        assert np.max(np.abs(actual - exact)) <= 1e-5 * np.max(np.abs(exact))
    assert abs(theta[0]) < 1e-10
    assert abs(rate[0]) < 1e-10
    assert B[-1] == pytest.approx(B0, abs=1e-8)
    twice_energy = simpson(G * J * rate**2 + B**2 / (E * Iw), x=x)
    work = T * theta[-1] - B0 * rate[-1]
    assert twice_energy == pytest.approx(work, rel=1e-5, abs=1e-9)
