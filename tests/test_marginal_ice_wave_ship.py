"""Acceptance tests for the marginal-ice wave-ice-ship coupling (P9102W3-N10).

Covers C1 (attenuation vs Squire-2007-type benchmark), C2 (failure threshold
vs experimental flexural strength), C3 (h_ice -> 0 negative control),
C4 (H -> 0 negative control) and C5 (coverage of attenuation/failure/negctrl).
"""

import numpy as np
import pytest

from tensorphysics.marginal_ice_wave_ship import (
    ETA_LOSS, E_ICE, G, L_FLOE, NU_ICE, RHO_W, SIGMA_FLEX,
    attenuation_coeff, bending_stress, complex_root_attenuation,
    critical_amplitude, default_grids, flexural_rigidity, ice_breaks,
    rao_ice, rao_open, run_sweep, ship_motion, wave_energy, wavenumber,
)

# Reference case: 0.5 m first-year ice, T = 8 s.
H_REF = 0.5
T_REF = 8.0
OMEGA_REF = 2.0 * np.pi / T_REF


def _att(omega=OMEGA_REF, h=H_REF):
    return attenuation_coeff(omega, h, E_ICE, NU_ICE, ETA_LOSS, L_FLOE, 1.0)


# ---------------------------------------------------------------- C1
def test_c1_attenuation_matches_independent_complex_root():
    """C1: energy-method alpha vs complex-root alpha, deviation <= 20%.

    The Squire (2007) energy-method closed form is the literature benchmark;
    the complex-root solution of the damped dispersion relation is an
    independent route.  They must agree to O(eta^2) << 20%.
    """
    for h in (0.2, 0.5, 1.0):
        for T in (4.0, 8.0, 12.0):
            omega = 2.0 * np.pi / T
            # Compare the *absorption* term only: the complex-root route
            # solves the homogeneous damped plate (no floe-edge scattering),
            # so it must agree with alpha_absorb, not with the total
            # alpha = alpha_absorb + alpha_scatter (see REPORT_W1-CIFIX
            # section 3).
            a_prod = _att(omega, h)["alpha_absorb"]
            a_ref = complex_root_attenuation(omega, h, E_ICE, NU_ICE, ETA_LOSS)["alpha"]
            dev = abs(a_prod - a_ref) / a_ref
            assert dev <= 0.20, f"h={h} T={T}: dev={dev:.3%} > 20%"
            # in fact the two routes agree to O(eta^2) ~ 0.01%
            assert dev < 0.05, f"h={h} T={T}: dev={dev:.3%} unexpectedly large"


def test_c1_absorb_term_matches_squire_formula_directly():
    """First-order complex-dispersion absorption, evaluated independently."""
    att = _att()
    k = att["k"]
    D = flexural_rigidity(H_REF, E_ICE, NU_ICE)
    f_ice = D * k**4 / (D * k**4 + RHO_W * G)
    expected = ETA_LOSS * k * f_ice / (1 + 4*f_ice)
    assert att["alpha_absorb"] == pytest.approx(expected, rel=1e-12)
    # decomposition identity
    assert att["alpha"] == pytest.approx(att["alpha_absorb"] + att["alpha_scatter"], rel=1e-12)


# ---------------------------------------------------------------- C2
def test_c2_failure_threshold_within_experimental_band():
    """C2: the failure threshold sigma_flex must sit within 25% of the
    experimental central value for first-year ice (0.3 MPa; band 0.1-0.5 MPa,
    Jones 1971 / Coon 1974 / Assadi & Jones 1981)."""
    sigma_central = 0.3e6
    dev = abs(SIGMA_FLEX - sigma_central) / sigma_central
    assert dev <= 0.25
    # and the criterion responds correctly: stress above threshold breaks
    k = _att()["k"]
    a_crit = critical_amplitude(k, H_REF, SIGMA_FLEX)
    assert ice_breaks(a_crit * 1.01, k, H_REF, SIGMA_FLEX) is True
    assert ice_breaks(a_crit * 0.99, k, H_REF, SIGMA_FLEX) is False


def test_c2_bending_stress_formula():
    """(b) sigma_b = rho_w g a (k h)^2, exact formula check."""
    a, k, h = 0.75, 0.05, 0.4
    expected = RHO_W * G * a * (k * h) ** 2
    assert bending_stress(a, k, h) == pytest.approx(expected, rel=1e-12)
    # monotone in a, k, h
    assert bending_stress(2 * a, k, h) > bending_stress(a, k, h)
    assert bending_stress(a, 2 * k, h) > bending_stress(a, k, h)
    assert bending_stress(a, k, 2 * h) > bending_stress(a, k, h)


# ---------------------------------------------------------------- C3
def test_c3_negative_control_h_ice_to_zero():
    """C3: h_ice -> 0  =>  alpha -> 0 (deviation <= 1%)."""
    alpha_ref = _att()["alpha"]
    for h in (1e-3, 1e-4, 1e-5):
        alpha = _att(h=h)["alpha"]
        dev = abs(alpha - 0.0) / max(alpha_ref, 1e-30)
        assert alpha <= 0.01 * alpha_ref, f"h={h}: alpha={alpha} not ~0"
        assert dev <= 0.01


def test_c3_open_water_limit_wavenumber():
    """h -> 0 must recover the open-water dispersion omega^2 = g k."""
    k_ice = _att(h=1e-6)["k"]
    k_open = OMEGA_REF**2 / G
    assert k_ice == pytest.approx(k_open, rel=1e-4)


# ---------------------------------------------------------------- C4
def test_c4_negative_control_H_to_zero():
    """C4: H -> 0  =>  ship motion -> still water level (deviation <= 0.5%)."""
    att = _att()
    X_ref = ship_motion(0.5 * 2.0, OMEGA_REF, 0.6, 0.05, 0.10, att["alpha"])["X"]
    for H in (1e-3, 1e-4, 1e-6):
        X = ship_motion(0.5 * H, OMEGA_REF, 0.6, 0.05, 0.10, att["alpha"])["X"]
        dev = abs(X - 0.0) / X_ref
        assert dev <= 0.005, f"H={H}: dev={dev:.3%} > 0.5%"


def test_c4_motion_scales_linearly_with_H():
    """Linearity: doubling H doubles the motion amplitude."""
    att = _att()
    X1 = ship_motion(0.25, OMEGA_REF, 0.6, 0.05, 0.10, att["alpha"])["X"]
    X2 = ship_motion(0.50, OMEGA_REF, 0.6, 0.05, 0.10, att["alpha"])["X"]
    assert X2 == pytest.approx(2.0 * X1, rel=1e-12)


# ---------------------------------------------------------------- (c)
def test_c_ice_damping_reduces_rao_near_resonance():
    """(c) the ice-field damping must reduce the RAO at resonance."""
    omega_n = 0.6
    r_open = rao_open(omega_n, omega_n, 0.05)
    r_ice = rao_ice(omega_n, omega_n, 0.05, 0.10)
    assert r_ice < r_open
    assert r_ice == pytest.approx(1.0 / (2 * 0.15), rel=1e-12)


def test_c_attenuation_reduces_ship_motion():
    """(c) a thicker ice field (larger alpha) reduces the ship motion."""
    att_thin = _att(h=0.1)["alpha"]
    att_thick = _att(h=1.0)["alpha"]
    assert att_thick > att_thin
    X_thin = ship_motion(0.5, OMEGA_REF, 0.6, 0.05, 0.10, att_thin)["X"]
    X_thick = ship_motion(0.5, OMEGA_REF, 0.6, 0.05, 0.10, att_thick)["X"]
    assert X_thick < X_thin


# ---------------------------------------------------------------- (d)
def test_d_sweep_grid_and_finiteness():
    """(d) sweep covers the contract grid and returns finite values."""
    h, H, T = default_grids(5, 5, 5)
    assert h[0] == pytest.approx(0.1) and h[-1] == pytest.approx(1.0)
    assert H[0] == pytest.approx(0.5) and H[-1] == pytest.approx(3.0)
    assert T[0] == pytest.approx(4.0) and T[-1] == pytest.approx(12.0)
    rows = run_sweep(h, H, T)
    assert len(rows) == 125
    for row in rows:
        for key in ("alpha", "sigma_b", "X", "rao_ice", "a_ship"):
            assert np.isfinite(row[key]), f"non-finite {key}"
        assert row["alpha"] >= 0.0
        assert row["sigma_b"] >= 0.0


def test_wave_energy_decay_law():
    """E(x) = E_0 exp(-2 alpha x) exact check."""
    E0, alpha, x = 1000.0, 2e-4, 500.0
    assert wave_energy(x, E0, alpha) == pytest.approx(E0 * np.exp(-2 * alpha * x), rel=1e-12)
    assert wave_energy(x, E0, alpha) < E0


@pytest.mark.parametrize("h", [1e-6, 1e-3, 0.1, 0.2, 0.5, 1.0])
@pytest.mark.parametrize("T", [4.0, 8.0, 12.0])
def test_deep_water_dispersion_residual(h, T):
    omega = 2*np.pi/T
    D = flexural_rigidity(h, E_ICE, NU_ICE)
    k = wavenumber(omega, D)
    assert k > 0
    assert (G*k + D*k**5/RHO_W)/omega**2 == pytest.approx(1.0, rel=1e-11)


@pytest.mark.parametrize("h", [0.2, 0.5, 1.0])
@pytest.mark.parametrize("T", [4.0, 8.0, 12.0])
def test_absorption_only_vs_independent_complex_root(h, T):
    omega = 2*np.pi/T
    att = attenuation_coeff(omega, h, E_ICE, NU_ICE, ETA_LOSS, L_FLOE, 0.0)
    ref = complex_root_attenuation(omega, h, E_ICE, NU_ICE, ETA_LOSS)
    assert ref["alpha"] > 0
    assert abs(att["alpha_absorb"]-ref["alpha"])/ref["alpha"] < 0.05
    assert att["alpha_scatter"] == 0
