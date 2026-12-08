"""Regression test for TP-NEWMARK-CONVERGE benchmark.

Verifies that the Newmark-beta average-acceleration integrator
(tensorphysics.ice_vibration.integrators.newmark_linear, beta=1/4, gamma=1/2)
converges to the exact analytical solution of a linear undamped SDOF oscillator
under harmonic excitation with O(dt^2) convergence order.

This test is the programmatic counterpart to the benchmark at
benchmarks/TP-NEWMARK-CONVERGE/. It uses the same parameters and reference
values, ensuring that any regression in the integrator is caught by CI.

Parameters (non-resonant case, r = omega/omega_n = 0.5):
    m = 1.0 kg
    k = 157.9136704174077 N/m  (omega_n = 4*pi rad/s, f_n = 2.0 Hz)
    c = 0.0 N·s/m
    F0 = 1.0 N
    f = 1.0 Hz  (omega = 2*pi rad/s)
    T = 10.0 s
    dt_values = [0.1, 0.05, 0.025, 0.0125, 0.00625]

Reference values:
    peak_displacement_exact_m = 0.0109683399 (max |x(t)| over [0, T])
    convergence_order = 2.0 (theoretical for beta=1/4, gamma=1/2)

Tolerance: rel_tol = 0.1 for both quantities.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tensorphysics.ice_vibration.integrators import newmark_linear


# --- Parameters (matching benchmarks/TP-NEWMARK-CONVERGE/case.json) ---
M = 1.0
K = 157.9136704174077  # (4*pi)^2, gives omega_n = 4*pi, f_n = 2.0 Hz
C = 0.0
F0 = 1.0
F = 1.0  # excitation frequency in Hz
T = 10.0
DT_VALUES = [0.1, 0.05, 0.025, 0.0125, 0.00625]
REL_TOL = 0.1

# Derived quantities
OMEGA_N = math.sqrt(K / M)  # 4*pi
OMEGA = 2.0 * math.pi * F  # 2*pi
R = OMEGA / OMEGA_N  # 0.5 (non-resonant)


def exact_response(t: np.ndarray) -> np.ndarray:
    """Exact undamped SDOF harmonic response from rest (r != 1)."""
    return (F0 / K) / (1.0 - R**2) * (np.sin(OMEGA * t) - R * np.sin(OMEGA_N * t))


def exact_peak() -> float:
    """Maximum |x(t)| over [0, T] on a dense grid."""
    t_dense = np.linspace(0.0, T, 1_000_001)
    return float(np.max(np.abs(exact_response(t_dense))))


class TestNewmarkConvergence:
    """Verify O(dt^2) convergence of Newmark average-acceleration for linear SDOF."""

    @pytest.fixture(scope="class")
    def per_dt_results(self):
        """Run Newmark at all dt values and compute errors."""
        forcing = lambda t: F0 * math.sin(OMEGA * t)
        results = []
        for dt in DT_VALUES:
            res = newmark_linear(
                mass=M, damping=C, stiffness=K, force=forcing,
                duration_s=T, dt_s=dt,
            )
            t_num = res.time_s
            x_num = res.displacement
            x_exact_at_t = exact_response(t_num)
            linf_error = float(np.max(np.abs(x_num - x_exact_at_t)))
            results.append({
                "dt": dt,
                "peak_displacement": float(np.max(np.abs(x_num))),
                "linf_error": linf_error,
                "final_displacement": float(x_num[-1]),
            })
        return results

    @pytest.fixture(scope="class")
    def convergence_order(self, per_dt_results):
        """Compute convergence order from finest 2 dt values (asymptotic regime)."""
        dts = np.array([r["dt"] for r in per_dt_results])
        linf_errs = np.array([r["linf_error"] for r in per_dt_results])
        # Use last 2 dt values for asymptotic order
        p, _ = np.polyfit(np.log(dts[-2:]), np.log(linf_errs[-2:]), 1)
        return float(p)

    def test_peak_displacement_within_tolerance(self, per_dt_results):
        """Finest-dt peak displacement matches exact peak within rel_tol=0.1."""
        peak_exact = exact_peak()
        finest_peak = per_dt_results[-1]["peak_displacement"]
        rel_err = abs(finest_peak - peak_exact) / abs(peak_exact)
        assert rel_err <= REL_TOL, (
            f"Peak displacement rel_err={rel_err:.4f} > tol {REL_TOL}. "
            f"exact={peak_exact:.10f}, got={finest_peak:.10f}"
        )

    def test_convergence_order_within_tolerance(self, convergence_order):
        """Observed convergence order is O(dt^2) within rel_tol=0.1."""
        expected_order = 2.0
        rel_err = abs(convergence_order - expected_order) / abs(expected_order)
        assert rel_err <= REL_TOL, (
            f"Convergence order={convergence_order:.4f}, expected={expected_order}. "
            f"rel_err={rel_err:.4f} > tol {REL_TOL}"
        )

    def test_convergence_order_is_positive(self, convergence_order):
        """Convergence order must be positive (error decreases with dt)."""
        assert convergence_order > 0, f"Convergence order={convergence_order} is not positive"

    def test_convergence_order_approaches_two(self, convergence_order):
        """Convergence order should be close to 2.0 (within 20%)."""
        assert abs(convergence_order - 2.0) / 2.0 < 0.2, (
            f"Convergence order={convergence_order:.4f} deviates >20% from 2.0"
        )

    def test_linf_error_decreases_monotonically_for_fine_dt(self, per_dt_results):
        """Linf error should decrease monotonically for the finest dt values."""
        linf_errs = [r["linf_error"] for r in per_dt_results[-3:]]
        for i in range(1, len(linf_errs)):
            assert linf_errs[i] < linf_errs[i - 1], (
                f"Linf error not monotonic: dt={per_dt_results[-3+i]['dt']}, "
                f"err={linf_errs[i]:.2e} > prev={linf_errs[i-1]:.2e}"
            )

    def test_frequency_ratio_is_non_resonant(self):
        """Verify the case is non-resonant (r != 1)."""
        assert abs(R - 1.0) > 0.01, f"Case is at resonance (r={R:.6f})"
        assert abs(R - 0.5) < 0.01, f"Expected r=0.5, got r={R:.6f}"

    def test_exact_peak_value(self):
        """Verify the exact peak displacement value."""
        peak = exact_peak()
        expected = 0.0109683399
        assert abs(peak - expected) / expected < 1e-6, (
            f"Exact peak={peak:.10f} differs from expected={expected:.10f}"
        )


class TestNewmarkEnergyConservation:
    """Verify that Newmark average acceleration conserves energy for undamped free vibration."""

    def test_free_vibration_energy_bounded(self):
        """For undamped free vibration, energy should remain bounded (not grow)."""
        # Free vibration: initial displacement x0, zero velocity
        x0 = 0.01
        forcing = lambda t: 0.0  # no forcing
        res = newmark_linear(
            mass=M, damping=C, stiffness=K, force=forcing,
            duration_s=T, dt_s=0.01,
            initial_displacement=x0,
        )
        # Compute energy at each time step
        t = res.time_s
        x = res.displacement
        v = res.velocity
        energy = 0.5 * M * v**2 + 0.5 * K * x**2
        initial_energy = 0.5 * K * x0**2
        # Energy should remain close to initial (bounded, not growing)
        max_energy = np.max(energy)
        rel_energy_error = abs(max_energy - initial_energy) / initial_energy
        assert rel_energy_error < 0.01, (
            f"Energy grew by {rel_energy_error:.4f} (should be bounded for undamped)"
        )
