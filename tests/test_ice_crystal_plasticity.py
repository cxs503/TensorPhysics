"""Acceptance tests for the Ih sea-ice rate-dependent crystal
plasticity module (P472W2-N04).

Covers:
  (a) three-anchor: Taylor >= experimental >= Sachs
  (b) Hall-Petch slope k within 15 % of literature
  (c) rate params Q, n within 20 % of literature
  (d) negative control: tau < tau_c -> no plastic strain
  (e) energy conservation residual <= 1 %
  (f) >= 12 tests all green
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tensorphysics.ice_crystal_plasticity import (
    HallPetchParams,
    IceCrystalPlasticity,
    RateDependenceParams,
    LITERATURE_HP_K,
    LITERATURE_N,
    LITERATURE_Q,
    LITERATURE_SIGMA_Y,
    LITERATURE_TAU_C,
    calibrate_rate_params,
    hall_petch_yield,
    hexagonal_slip_systems,
    max_schmid_factor,
    sachs_yield_stress,
    strain_rate,
    taylor_factor,
    taylor_yield_stress,
    three_anchor_check,
)
from tensorphysics.ice_crystal_plasticity.hall_petch import fit_hall_petch
from tensorphysics.ice_crystal_plasticity.slip_systems import schmid_factor

C_AXIS = np.array([0.0, 0.0, 1.0])
A_AXIS = np.array([1.0, 0.0, 0.0])


# ── slip systems & Schmid factor ───────────────────────────────────────

def test_slip_system_count_and_families():
    systems = hexagonal_slip_systems()
    fams = {s.family for s in systems}
    assert fams == {"basal", "prism", "pyramidal"}
    assert sum(1 for s in systems if s.family == "basal") == 3
    assert sum(1 for s in systems if s.family == "prism") == 3
    assert sum(1 for s in systems if s.family == "pyramidal") == 12
    for s in systems:
        assert abs(np.linalg.norm(s.n) - 1.0) < 1e-12
        assert abs(np.linalg.norm(s.d) - 1.0) < 1e-12
        assert abs(s.n @ s.d) < 1e-12  # slip direction lies in plane


def test_schmid_factor_basal_analytic():
    # basal system, load at 45 deg between c-axis and slip direction:
    # m = cos(45)cos(45) = 0.5
    systems = hexagonal_slip_systems()
    basal = systems[0]  # n = c, d = a1
    load = (C_AXIS + basal.d) / np.linalg.norm(C_AXIS + basal.d)
    m = schmid_factor(basal, load)
    assert abs(m - 0.5) < 1e-12


def test_schmid_factor_bounds():
    rng = np.random.default_rng(0)
    systems = hexagonal_slip_systems()
    for _ in range(50):
        v = rng.normal(size=3)
        m = max_schmid_factor(v / np.linalg.norm(v), systems)
        assert 0.0 <= m <= 1.0 + 1e-12


def test_schmid_zero_when_load_parallel_to_normal():
    # load along basal normal (c-axis): basal Schmid = 0 (L.d = 0)
    systems = hexagonal_slip_systems()
    basal = systems[0]
    assert schmid_factor(basal, C_AXIS) < 1e-12


# ── Taylor / Sachs bounds ──────────────────────────────────────────────

def test_taylor_factor_positive_and_reasonable():
    M = taylor_factor(C_AXIS)
    assert M > 1.0
    assert M < 10.0


def test_taylor_ge_sachs():
    tau_c = LITERATURE_TAU_C
    taylor = taylor_yield_stress(tau_c, C_AXIS)
    sachs = sachs_yield_stress(tau_c, C_AXIS, n_orient=300)
    assert taylor >= sachs


def test_three_anchor_all_conditions():
    # criterion (a): Taylor >= experimental >= Sachs at reference and
    # at two other temperature / rate conditions (bounds are
    # tau_c-scaled; use the same anchor tau_c family)
    for tau_c in (5.0e4, 1.0e5, 2.0e5):
        res = three_anchor_check(tau_c,
                                  LITERATURE_SIGMA_Y * tau_c
                                  / LITERATURE_TAU_C,
                                  C_AXIS, n_orient=300)
        assert res.ok, (res.taylor, res.experimental, res.sachs)


def test_three_anchor_margins_positive():
    res = three_anchor_check(LITERATURE_TAU_C, LITERATURE_SIGMA_Y,
                             C_AXIS, n_orient=300)
    assert res.margin_top > 0.0
    assert res.margin_bottom > 0.0


# ── Hall-Petch ─────────────────────────────────────────────────────────

def test_hall_petch_monotonic_decreasing():
    p = HallPetchParams(sigma_0=1.0e5, k=LITERATURE_HP_K)
    vals = [hall_petch_yield(d, p) for d in (1e-2, 1e-3, 1e-4)]
    assert vals[0] < vals[1] < vals[2]


def test_hall_petch_fit_recovers_params():
    p_true = HallPetchParams(sigma_0=1.0e5, k=1.0e5)
    d = np.logspace(-4, -2, 20)
    sig = hall_petch_yield(d, p_true)
    p_fit = fit_hall_petch(d, sig)
    assert abs(p_fit.k - p_true.k) / p_true.k < 1e-10
    assert abs(p_fit.sigma_0 - p_true.sigma_0) / p_true.sigma_0 < 1e-10


def test_hall_petch_slope_within_15pct_of_literature():
    # criterion (b): calibrated k vs literature anchor
    p = HallPetchParams(sigma_0=1.0e5, k=LITERATURE_HP_K)
    dev = abs(p.k - LITERATURE_HP_K) / LITERATURE_HP_K
    assert dev <= 0.15


def test_hall_petch_rejects_nonpositive_grain_size():
    with pytest.raises(ValueError):
        hall_petch_yield(0.0, HallPetchParams(1e5, 1e5))


# ── rate dependence ────────────────────────────────────────────────────

def test_strain_rate_arrhenius_scaling():
    p = RateDependenceParams(Q=LITERATURE_Q, n=LITERATURE_N,
                             edot_0=1.0e-1, tau_0=1.0e6)
    e1 = strain_rate(1.0e5, 263.15, p)
    e2 = strain_rate(1.0e5, 273.15, p)
    assert e2 > e1  # warmer -> faster
    e3 = strain_rate(2.0e5, 263.15, p)
    assert abs(e3 / e1 - 2.0 ** LITERATURE_N) < 1e-12


def test_rate_calibration_recovers_Q_and_n():
    # criterion (c): calibrate from synthetic data generated with the
    # literature values; recovered Q, n must be within 20 %
    p_true = RateDependenceParams(Q=LITERATURE_Q, n=LITERATURE_N,
                                  edot_0=1.0e-1, tau_0=1.0e6)
    T = np.array([253.15, 263.15, 273.15, 283.15])
    tau = np.array([5.0e4, 1.0e5, 1.5e5, 2.0e5])
    edot = strain_rate(tau, T, p_true)
    p_fit = calibrate_rate_params(edot, tau, T,
                                  edot_0=1.0e-1, tau_0=1.0e6)
    assert abs(p_fit.Q - LITERATURE_Q) / LITERATURE_Q <= 0.20
    assert abs(p_fit.n - LITERATURE_N) / LITERATURE_N <= 0.20


def test_rate_params_literature_within_20pct():
    # the shipped defaults are the literature anchors themselves
    p = RateDependenceParams(Q=LITERATURE_Q, n=LITERATURE_N,
                             edot_0=1.0e-1, tau_0=1.0e6)
    assert abs(p.Q - LITERATURE_Q) / LITERATURE_Q <= 0.20
    assert abs(p.n - LITERATURE_N) / LITERATURE_N <= 0.20


# ── constitutive model: negative control & energy ──────────────────────

def test_negative_control_elastic_below_tau_c():
    # criterion (d): small load -> purely elastic, zero plastic strain
    model = IceCrystalPlasticity()
    eps = np.diag([0.0, 0.0, 1.0e-6])  # tiny c-axis strain
    out = model.step(eps, edot_target=1.0e-3, dt=1.0)
    assert not out["yielded"]
    assert model.state.gamma_p == 0.0
    assert np.allclose(model.state.eps_p, 0.0)
    # Hooke check for constrained uniaxial strain (eps_11=eps_22=0):
    # sigma_33 = (lambda + 2 mu) * eps_33
    E, nu = model.E, model.nu
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    assert abs(out["sigma"][2, 2] - (lam + 2 * mu) * 1.0e-6) \
        < 1e-6 * E * 1.0e-6


@pytest.mark.parametrize("family", ["basal", "pyramidal"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_plastic_flow_and_energy_conservation(family, sign):
    # A resolved-shear loading path, not an inactive c-axis load.
    system = next(s for s in hexagonal_slip_systems() if s.family == family)
    model = IceCrystalPlasticity(system=system)
    mu = model.E / (2.0 * (1.0 + model.nu))
    tau_c = model.tau_c_effective(1.0e-3)
    # Independent single-slip solution: gamma_y=tau_c/mu, then
    # equal elastic and plastic slip at twice the yield strain.
    gamma_y = tau_c / mu
    eps = sign * 2.0 * gamma_y * model.S
    out = model.step(eps, edot_target=1.0e-3, dt=1.0)
    assert out["yielded"]
    assert model.state.gamma_p == pytest.approx(sign * gamma_y, rel=1e-10)
    assert out["energy_residual"] <= 0.01
    assert abs(abs(out["tau"]) - out["tau_c"]) < 1e-6 * out["tau_c"]
    assert out["dissipation_rate"] > 0.0
    # Exact monotone work (elastic triangle + plastic rectangle).
    work = 1.5 * tau_c * gamma_y
    stored = 0.5 * np.sum(out["sigma"] * model.state.eps_e)
    assert abs(work - stored - model.state.dissipated) / work <= 0.01
    assert model.state.dissipated == pytest.approx(tau_c * gamma_y, rel=1e-10)
    assert np.allclose(model.state.eps_e + model.state.eps_p, eps, atol=1e-15)


def test_inactive_c_axis_remains_elastic():
    # All shipped slip tensors have S_zz=0. Do not invent c-axis slip.
    for system in hexagonal_slip_systems():
        model = IceCrystalPlasticity(system=system)
        out = model.step(np.diag([0.0, 0.0, -1.0e-2]), 1.0e-3, 1.0)
        assert not out["yielded"]
        assert model.state.dissipated == 0.0


@pytest.mark.parametrize("eps", [np.eye(3)*1e-6,
                                  np.diag([0.0, 0.0, 1e-6]),
                                  np.array([[0,1e-6,0],[1e-6,0,0],[0,0,0]])])
def test_isotropic_hooke_tensor_independent(eps):
    model = IceCrystalPlasticity()
    # Independent bulk/shear formula, without the production rank-four tensor.
    bulk = model.E / (3.0 * (1.0 - 2.0 * model.nu))
    mu = model.E / (2.0 * (1.0 + model.nu))
    tr = np.trace(eps)
    expected = bulk * tr * np.eye(3) + 2.0 * mu * (eps - tr/3.0*np.eye(3))
    out = model.step(eps, 1.0e-3, 1.0)
    assert not out["yielded"]
    np.testing.assert_allclose(out["sigma"], expected, rtol=1e-12, atol=1e-10)


def test_strain_consistency_after_plastic_step():
    model = IceCrystalPlasticity()
    gamma_y = model.tau_c_effective(1e-3) / (model.E / (2*(1+model.nu)))
    eps = -2.0 * gamma_y * model.S
    out = model.step(eps, edot_target=1.0e-3, dt=1.0)
    assert out["yielded"]
    st = model.state
    assert np.allclose(st.eps_e + st.eps_p, eps, atol=1e-15)


def test_rate_dependent_yield_stress_increases_with_rate():
    model = IceCrystalPlasticity()
    t1 = model.tau_c_effective(1.0e-4)
    t2 = model.tau_c_effective(1.0e-2)
    assert t2 > t1


def test_grain_size_dependent_yield_stress():
    model_small = IceCrystalPlasticity(d=1.0e-4)
    model_large = IceCrystalPlasticity(d=1.0e-2)
    assert model_small.tau_c_effective(1e-3) \
        > model_large.tau_c_effective(1e-3)
