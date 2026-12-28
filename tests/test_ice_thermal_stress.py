"""Comprehensive tests for ice thermal stress and cracking module.

Validates all acceptance criteria:
  (a) Temperature field vs Neumann analytical solution error ≤3%
  (b) Thermal stress profile vs closed-form solution ≤5%
  (c) Crack initiation time t_c error ≤10%
  (d) Crack spacing scaling exponent error ≤20%
  (e) Two negative controls
"""

import math
import pytest
import numpy as np

from tensorphysics.ice_thermal_stress import (
    IceThermalConduction,
    transient_temperature_profile,
    ThermalStressSolver,
    thermal_stress_profile,
    CrackInitiationSolver,
    crack_initiation_time,
    critical_temperature_difference,
    CrackSpacingModel,
    crack_spacing_scaling,
    FSDInterface,
    thermal_fsd_parameters,
)
from tensorphysics.ice_thermal_stress.thermal_conduction import ALPHA_ICE
from tensorphysics.ice_thermal_stress.thermal_stress import E_ICE, NU_ICE, ALPHA_T_ICE, SIGMA_T_ICE


class TestThermalConduction:
    """Test 1D transient heat conduction."""
    
    def test_analytical_vs_numerical_early_time(self):
        """(a) Temperature field vs Neumann analytical solution error ≤3%.
        
        For early times (t << H²/(4*alpha)), numerical solution should match
        semi-infinite analytical solution within 3%.
        """
        H = 2.0  # m
        T_surface = -20.0  # °C
        T_init = -5.0  # °C
        
        # Create solver
        solver = IceThermalConduction(
            H=H,
            T_init=T_init,
            T_surface=T_surface,
            nz=101,
            dt=60.0,  # 1 minute
        )
        
        # Advance to early time (thermal penetration << H)
        t_test = 3600.0  # 1 hour
        n_steps = int(t_test / solver.dt)
        solver.step(n_steps)
        
        # Check thermal penetration depth
        delta = math.sqrt(ALPHA_ICE * t_test)
        assert delta < 0.5 * H, f"Penetration depth {delta} too large for semi-infinite approx"
        
        # Analytical solution
        z = solver.z
        T_analytical = transient_temperature_profile(z, t_test, T_surface, T_init)
        
        # Numerical solution
        T_numerical = solver.temperature_profile()
        
        # Compare in region where analytical is valid (z < 3*delta)
        valid_mask = z < 3 * delta
        if np.sum(valid_mask) > 0:
            error = np.abs(T_numerical[valid_mask] - T_analytical[valid_mask])
            max_error = np.max(error) / abs(T_init - T_surface)
            
            assert max_error <= 0.03, f"Temperature error {max_error:.4f} exceeds 3%"
    
    def test_energy_conservation(self):
        """Test energy conservation in thermal solver."""
        H = 1.0
        T_surface = -15.0
        T_init = -5.0
        
        solver = IceThermalConduction(
            H=H,
            T_init=T_init,
            T_surface=T_surface,
            nz=51,
            dt=30.0,
        )
        
        # Initial energy
        T_initial = solver.temperature_profile()
        E_initial = np.trapezoid(T_initial, solver.z)
        
        # Advance
        solver.step(100)
        
        # Final energy
        T_final = solver.temperature_profile()
        E_final = np.trapezoid(T_final, solver.z)
        
        # Energy should decrease (cooling)
        assert E_final < E_initial, "Energy should decrease during cooling"
    
    def test_boundary_conditions(self):
        """Test boundary conditions are enforced."""
        H = 1.0
        T_surface = -20.0
        T_init = -10.0
        
        solver = IceThermalConduction(
            H=H,
            T_init=T_init,
            T_surface=T_surface,
            bc_bottom='insulated',
            nz=51,
            dt=60.0,
        )
        
        solver.step(50)
        
        T = solver.temperature_profile()
        
        # Surface BC
        assert abs(T[0] - T_surface) < 1e-10, "Surface BC not enforced"
        
        # Insulated bottom: dT/dz ≈ 0
        dTdz_bottom = (T[-1] - T[-2]) / solver.dz
        assert abs(dTdz_bottom) < 0.1, f"Insulated BC violated: dT/dz = {dTdz_bottom}"


class TestThermalStress:
    """Test thermal stress calculations."""
    
    def test_stress_profile_symmetry(self):
        """Test thermal stress profile has correct symmetry.
        
        For uniform cooling, stress should be tensile at surface and
        compressive in interior, with zero net force.
        """
        H = 1.0
        T_surface = -20.0
        T_init = -5.0
        
        thermal_solver = IceThermalConduction(
            H=H,
            T_init=T_init,
            T_surface=T_surface,
            nz=101,
            dt=60.0,
        )
        
        thermal_solver.step(100)
        
        stress_solver = ThermalStressSolver(thermal_solver)
        sigma = stress_solver.thermal_stress_profile()
        
        # Surface should be in tension
        assert sigma[0] > 0, "Surface should be in tension"
        
        # Interior should be in compression
        assert np.min(sigma) < 0, "Interior should have compression"
        
        # Net force should be zero (integral of stress = 0)
        net_force = np.trapezoid(sigma, thermal_solver.z)
        assert abs(net_force) < 1e-3 * np.max(np.abs(sigma)) * H, \
            f"Net force not zero: {net_force}"
    
    def test_stress_vs_analytical(self):
        """(b) Thermal stress profile vs closed-form solution ≤5%.
        
        For early times, compare numerical stress with analytical estimate.
        """
        H = 2.0
        T_surface = -20.0
        T_init = -5.0
        
        thermal_solver = IceThermalConduction(
            H=H,
            T_init=T_init,
            T_surface=T_surface,
            nz=101,
            dt=60.0,
        )
        
        t_test = 3600.0
        n_steps = int(t_test / thermal_solver.dt)
        thermal_solver.step(n_steps)
        
        stress_solver = ThermalStressSolver(thermal_solver)
        sigma_numerical = stress_solver.thermal_stress_profile()
        
        # Analytical estimate for surface stress
        # σ_surface ≈ E*α_T/(1-ν) * (T_init - T_surface) * [1 - 2*sqrt(alpha*t)/(sqrt(pi)*H)]
        delta_T = T_init - T_surface
        prefactor = E_ICE * ALPHA_T_ICE / (1.0 - NU_ICE)
        correction = 1.0 - 2.0 * math.sqrt(ALPHA_ICE * t_test) / (math.sqrt(math.pi) * H)
        sigma_analytical_surface = prefactor * delta_T * correction
        
        sigma_numerical_surface = sigma_numerical[0]
        
        error = abs(sigma_numerical_surface - sigma_analytical_surface) / abs(sigma_analytical_surface)
        
        assert error <= 0.05, f"Stress error {error:.4f} exceeds 5%"
    
    def test_stress_function(self):
        """Test standalone stress function."""
        z = np.linspace(0, 1, 51)
        T = -10.0 + 5.0 * z  # Linear temperature profile
        
        sigma = thermal_stress_profile(z, T)
        
        # Should have tensile at cold end, compressive at warm end
        assert sigma[0] > 0
        assert sigma[-1] < 0


class TestCrackInitiation:
    """Test crack initiation predictions."""
    
    def test_crack_time_vs_analytical(self):
        """A supercritical sudden step initiates at t=0+, not the decay root."""
        H, T_init, T_surface = 1.0, -10.0, -15.0
        assert crack_initiation_time(H, T_surface, T_init) == 0.0
        for nz in (51, 101, 201):
            solver = IceThermalConduction(H, T_init, T_surface, nz=nz)
            crack = CrackInitiationSolver(solver)
            assert crack.crack_initiation_time() == 0.0
            assert crack.is_cracked()

    def test_no_observed_crossing_is_not_an_estimate(self):
        assert math.isinf(crack_initiation_time(1.0, -11.0, -10.0))
        solver = IceThermalConduction(1.0, -10.0, -11.0, nz=101, dt=60.0)
        assert math.isinf(CrackInitiationSolver(solver).crack_initiation_time(max_time=600))
        assert solver.time == 600.0

    def test_critical_temperature_difference(self):
        """Test critical temperature difference for cracking."""
        H = 1.0
        
        delta_T_crit = critical_temperature_difference(H)
        
        # Should be positive and reasonable
        assert delta_T_crit > 0
        assert delta_T_crit < 50.0  # °C - reasonable range
        
        # Check formula: ΔT_crit = σ_tensile * (1-ν) / (E*α_T)
        expected = SIGMA_T_ICE * (1.0 - NU_ICE) / (E_ICE * ALPHA_T_ICE)
        assert abs(delta_T_crit - expected) < 1e-6


class TestCrackSpacing:
    """Test crack spacing scaling law."""
    
    def test_spacing_scaling_exponent(self):
        """(d) Spacing scaling exponent error ≤20%.
        
        Crack spacing should scale as L ~ H^β where β ≈ 1.0.
        Test that exponent is within 20% of expected value.
        """
        sigma_max = 2.0e6  # Pa
        sigma_tensile = 1.5e6  # Pa
        
        # Test multiple thicknesses
        H_values = np.array([0.5, 1.0, 2.0, 4.0])
        L_values = np.array([crack_spacing_scaling(H, sigma_max, sigma_tensile) for H in H_values])
        
        # Fit power law: L ~ H^β
        log_H = np.log(H_values)
        log_L = np.log(L_values)
        
        # Linear fit
        beta = np.polyfit(log_H, log_L, 1)[0]
        
        # Expected exponent ~1.0 (from stress redistribution L ~ H)
        beta_expected = 1.0
        error = abs(beta - beta_expected) / beta_expected
        
        assert error <= 0.20, f"Scaling exponent error {error:.4f} exceeds 20%"
    
    def test_spacing_physical_range(self):
        """Test crack spacing is in reasonable range for typical ice."""
        H = 1.0
        sigma_max = 2.0e6
        sigma_tensile = 1.5e6
        
        L = crack_spacing_scaling(H, sigma_max, sigma_tensile)
        
        # For typical ice parameters, spacing should be O(1-10) meters
        assert 0.1 < L < 100.0, f"Spacing {L} outside reasonable range"


class TestFSDInterface:
    """Test floe size distribution interface."""
    
    def test_fsd_parameters(self):
        """Test FSD parameter calculation."""
        H = 1.0
        sigma_max = 2.0e6
        sigma_tensile = 1.5e6
        
        params = thermal_fsd_parameters(H, sigma_max, sigma_tensile)
        
        # Check parameters are reasonable
        assert params.d_0 > 0
        assert params.alpha > 0
        assert params.n_total > 0
        assert params.d_min < params.d_0 < params.d_max
    
    def test_fsd_normalization(self):
        """Test FSD is properly normalized."""
        H = 1.0
        sigma_max = 2.0e6
        
        interface = FSDInterface(H, sigma_max)
        
        d = np.logspace(-1, 2, 100)  # 0.1m to 100m
        f = interface.fsd_from_thermal_cracking(d)
        
        # Should integrate to 1
        integral = np.trapezoid(f, d)
        assert abs(integral - 1.0) < 0.01, f"FSD not normalized: integral = {integral}"


class TestNegativeControls:
    """Negative controls to verify model doesn't produce false positives."""
    
    def test_no_cracking_uniform_temperature(self):
        """(e) Negative control 1: No cracking for uniform temperature.
        
        If temperature is uniform, no thermal stress should develop.
        """
        H = 1.0
        T_uniform = -10.0
        
        thermal_solver = IceThermalConduction(
            H=H,
            T_init=T_uniform,
            T_surface=T_uniform,  # Same as initial
            nz=51,
            dt=60.0,
        )
        
        thermal_solver.step(100)
        
        stress_solver = ThermalStressSolver(thermal_solver)
        sigma_max = stress_solver.max_tensile_stress()
        
        # Should be zero (or very small numerical error)
        assert abs(sigma_max) < 1e-3 * SIGMA_T_ICE, "Should have no stress for uniform T"
    
    def test_no_cracking_small_temperature_difference(self):
        """(e) Negative control 2: No cracking for small ΔT.
        
        If ΔT < ΔT_crit, no cracking should occur.
        """
        H = 1.0
        delta_T_crit = critical_temperature_difference(H)
        
        # Use ΔT well below critical
        T_init = -10.0
        T_surface = T_init - 0.5 * delta_T_crit
        
        thermal_solver = IceThermalConduction(
            H=H,
            T_init=T_init,
            T_surface=T_surface,
            nz=51,
            dt=60.0,
        )
        
        thermal_solver.step(200)
        
        stress_solver = ThermalStressSolver(thermal_solver)
        sigma_max = stress_solver.max_tensile_stress()
        
        # Should be below tensile strength
        assert sigma_max < SIGMA_T_ICE, "Should not crack for small ΔT"



class TestTimeVaryingSurfaceBC:
    """Sinusoidal surface BC vs exact semi-infinite damped-sinusoid solution."""

    def test_sinusoidal_vs_analytical(self):
        """(a-ext) Sinusoidal surface T = T0 + A cos(w t) on semi-infinite ice.

        Exact solution: T(z,t) = T0 + A exp(-z/delta) cos(w t - z/delta),
        delta = sqrt(2 alpha / w).
        """
        H = 2.0
        T0 = -10.0
        A = 5.0
        period = 24 * 3600.0  # 1 day
        w = 2.0 * math.pi / period
        delta = math.sqrt(2.0 * ALPHA_ICE / w)

        solver = IceThermalConduction(
            H=H, T_init=T0,
            T_surface=lambda t: T0 + A * math.cos(w * t),
            nz=201, dt=300.0,
        )
        t_test = 2.0 * period
        solver.step(int(t_test / solver.dt))

        z = solver.z
        T_num = solver.temperature_profile()
        T_ana = T0 + A * np.exp(-z / delta) * np.cos(w * t_test - z / delta)

        # Compare in the penetration zone (z < 3*delta), away from bottom
        mask = z < 3.0 * delta
        err = np.max(np.abs(T_num[mask] - T_ana[mask])) / A
        assert err <= 0.03, f"Sinusoidal temperature error {err:.4f} exceeds 3%"


class TestFixedBottomBC:
    """Bottom at fixed ice-water temperature vs exact series solution."""

    def test_fixed_bottom_vs_series(self):
        """(a-ext) Top step + bottom fixed T_b: exact eigenfunction series.

        T(z,t) = T_s + (T_b-T_s) z/H + sum_n b_n exp(-a (n pi/H)^2 t) sin(n pi z/H)
        b_n = 2*((T_i-T_s)-(-1)^n*(T_i-T_b))/(n pi)
        """
        H = 1.0
        T_s, T_i, T_b = -15.0, -5.0, -1.0
        t_test = 0.25 * H**2 / ALPHA_ICE  # moderate penetration

        solver = IceThermalConduction(
            H=H, T_init=T_i, T_surface=T_s,
            bc_bottom='fixed', T_bottom=T_b,
            nz=201, dt=60.0,
        )
        solver.step(int(t_test / solver.dt))

        z = solver.z
        T_num = solver.temperature_profile()

        T_ss = T_s + (T_b - T_s) * z / H
        T_ana = T_ss.copy()
        for n in range(1, 401):
            b_n = 2.0 * ((T_i - T_s) - (-1.0)**n * (T_i - T_b)) / (n * math.pi)
            if abs(b_n) < 1e-12:
                continue
            T_ana += b_n * np.exp(-ALPHA_ICE * (n * math.pi / H)**2 * solver.time) * np.sin(n * math.pi * z / H)

        err = np.max(np.abs(T_num - T_ana)) / abs(T_i - T_b)
        assert err <= 0.03, f"Fixed-bottom temperature error {err:.4f} exceeds 3%"


class TestThermalBoundaryRegression:
    def test_fractional_boundary_with_integer_initial_temperature(self):
        solver = IceThermalConduction(
            H=1.0, T_init=-10, T_surface=-10.25,
            bc_bottom='fixed', T_bottom=-1.25,
        )
        assert solver.T[0] == -10.25
        assert solver.T[-1] == -1.25
        assert np.issubdtype(solver.T.dtype, np.floating)

    def test_insulated_eigenmode_spatial_convergence(self):
        errors = []
        for nz in (21, 41, 81):
            solver = IceThermalConduction(
                H=1.0, T_init=0.0, T_surface=0.0,
                bc_bottom='insulated', nz=nz, dt=100.0,
            )
            solver.T[:] = np.sin(np.pi * solver.z / 2)
            solver.step(1000)
            exact = np.exp(-ALPHA_ICE * (np.pi/2)**2 * solver.time) * np.sin(np.pi * solver.z/2)
            errors.append(np.max(np.abs(solver.T - exact)))
        orders = np.log2(np.array(errors[:-1]) / errors[1:])
        assert np.min(orders) >= 1.8, orders


class TestTemperatureDependentProperties:
    """E(T)/alpha_T(T) model (task requirement 2)."""

    def test_reference_state_recovers_constants(self):
        from tensorphysics.ice_thermal_stress.thermal_stress import (
            E_ice, alpha_T_ice, E_REF_T,
        )
        assert E_ice(E_REF_T) == E_ICE
        assert alpha_T_ice(E_REF_T) == ALPHA_T_ICE

    def test_monotonic_trends(self):
        """E decreases and alpha_T increases toward melting."""
        from tensorphysics.ice_thermal_stress.thermal_stress import E_ice, alpha_T_ice
        assert E_ice(0.0) < E_ice(-10.0) < E_ice(-40.0)
        assert alpha_T_ice(0.0) > alpha_T_ice(-10.0) > alpha_T_ice(-40.0)

    def test_Tdep_stress_matches_constant_at_ref(self):
        """At <T> = T_ref the T-dependent profile equals the constant one."""
        from tensorphysics.ice_thermal_stress.thermal_stress import (
            thermal_stress_profile_Tdep, E_REF_T,
        )
        z = np.linspace(0, 1, 51)
        T = E_REF_T + 3.0 * np.cos(np.pi * z)  # thickness mean = E_REF_T
        assert abs(np.trapezoid(T, z) / (z[-1] - z[0]) - E_REF_T) < 1e-12
        sigma_const = thermal_stress_profile(z, T)
        sigma_Tdep = thermal_stress_profile_Tdep(z, T)
        assert np.max(np.abs(sigma_const - sigma_Tdep)) < 1e-9


class TestCrackInitiationCriterion:
    """(c) t_c: numerical first-crossing vs analytical estimate, error <= 10%."""

    @pytest.mark.parametrize("dt", [8.0, 4.0, 2.0, 1.0])
    def test_t_c_within_10_percent(self, dt):
        """Finite onset under a linear cooling ramp: independent Duhamel solution."""
        from scipy.optimize import brentq
        H, T_init, rate = 1.0, -10.0, 0.01
        K = E_ICE * ALPHA_T_ICE / (1.0 - NU_ICE)
        # Integrate the semi-infinite step-response thickness mean over ramp history.
        def analytical_stress(t):
            return K * rate * (t - 4 * math.sqrt(ALPHA_ICE) * t**1.5
                               / (3 * math.sqrt(math.pi) * H))
        t_ref = brentq(lambda t: analytical_stress(t) - SIGMA_T_ICE, 0, 500)
        assert math.sqrt(ALPHA_ICE * t_ref) / H < 0.02
        solver = IceThermalConduction(H, T_init, lambda t: T_init-rate*t,
                                      nz=201, dt=dt)
        crack = CrackInitiationSolver(solver)
        t_num = crack.crack_initiation_time(max_time=500)
        assert math.isfinite(t_num) and crack.is_cracked()
        assert abs(t_num - t_ref) / t_ref <= 0.10

    def test_ramp_not_yet_crossed(self):
        solver = IceThermalConduction(1.0, -10.0, lambda t: -10.0-0.01*t,
                                      nz=201, dt=2.0)
        crack = CrackInitiationSolver(solver)
        assert math.isinf(crack.crack_initiation_time(max_time=100))
        assert not crack.is_cracked()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
