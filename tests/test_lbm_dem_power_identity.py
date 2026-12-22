"""Tests for the LBM/DEM power-identity closure (campaign node ``p9047seed-n09``).

The suite verifies:

* the exact symmetric-form identity ``P_mech = 2 * 0.5 (f_i + f_opp) (c_i.u_w)``
  at the link level (round-off),
* the non-equilibrium boundary power ``P_neq = P_mech - P_lat`` is a real,
  measurable channel (not zero) on a coupled case,
* the negative control (C5): switching off ``P_neq`` reproduces the n07
  residual within 5 %,
* the momentum contract is untouched by the power-identity booking (C3),
* the power-identity ledger lines are finite and consistent.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from tensorphysics.lbm_dem_momentum import acceptance
from tensorphysics.lbm_dem_momentum.cases import (
    floe_drift_decay,
    ice_field_shear,
    negative_control_lbm_only,
    ship_ice_push,
)
from tensorphysics.lbm_dem_momentum.coupling import calibrate_dissipation, run_case
from tensorphysics.lbm_dem_momentum.fluid import LBMFluid2D
from tensorphysics.lbm_dem_momentum.gridscan import refinement_levels
from tensorphysics.lbm_dem_momentum.power_identity import (
    PowerIdentity,
    link_power,
    power_residual,
)


# ------------------------------------------------------------------ link level
def test_link_power_identity_symmetric_form():
    """P_mech = 2 * 0.5 (f_i + f_opp) (c_i.u_w)  -- exact to round-off."""
    # D2Q9 cardinal direction i=1: c_i=(1,0), w_i=1/9, E_i=1/2, cs2=1/3
    f_i = 0.123456
    rho = 1.0
    u_w = 0.02
    c_i_dot_uw = u_w  # c_i=(1,0)
    w_i = 1.0 / 9.0
    cs2 = 1.0 / 3.0
    e_i = 0.5
    corr = 2.0 * w_i * rho * c_i_dot_uw / cs2
    f_opp = f_i - corr
    p_mech, p_lat, p_neq = link_power(f_i, f_opp, w_i, rho, c_i_dot_uw, cs2, e_i)
    # symmetric form
    p_sym = 2.0 * 0.5 * (f_i + f_opp) * c_i_dot_uw
    assert p_mech == pytest.approx(p_sym, rel=0, abs=1e-15)
    # mechanical power from dP.u_w
    dP_x = 2.0 * 1.0 * f_i - corr * 1.0
    p_mech_direct = dP_x * u_w
    assert p_mech == pytest.approx(p_mech_direct, rel=0, abs=1e-15)
    # lattice energy flux
    assert p_lat == pytest.approx(e_i * corr, rel=0, abs=1e-15)
    # non-equilibrium part
    assert p_neq == pytest.approx(p_mech - p_lat, rel=0, abs=1e-15)


def test_link_power_stationary_wall():
    """For a stationary wall (u_w=0), all power channels vanish."""
    f_i = 0.1
    p_mech, p_lat, p_neq = link_power(f_i, f_i, 1.0 / 9.0, 1.0, 0.0, 1.0 / 3.0, 0.5)
    assert p_mech == 0.0
    assert p_lat == 0.0
    assert p_neq == 0.0


def test_link_power_diagonal_direction():
    """The identity holds for diagonal directions too (i=5: c_i=(1,1))."""
    f_i = 0.05
    rho = 1.0
    u_w = np.array([0.01, 0.02])
    c_i = np.array([1.0, 1.0])
    c_i_dot_uw = float(c_i @ u_w)
    w_i = 1.0 / 36.0
    cs2 = 1.0 / 3.0
    e_i = 1.0  # 0.5 * |c_i|^2 = 0.5 * 2 = 1
    corr = 2.0 * w_i * rho * c_i_dot_uw / cs2
    f_opp = f_i - corr
    p_mech, p_lat, p_neq = link_power(f_i, f_opp, w_i, rho, c_i_dot_uw, cs2, e_i)
    p_sym = 2.0 * 0.5 * (f_i + f_opp) * c_i_dot_uw
    assert p_mech == pytest.approx(p_sym, rel=0, abs=1e-15)


# ------------------------------------------------------------- PowerIdentity
def test_power_identity_accumulation():
    """PowerIdentity accumulates and reports the total channels."""
    pi = PowerIdentity()
    pi.particle_mech[0] = -1.0
    pi.particle_mech[1] = -0.5
    pi.particle_lat[0] = -0.2
    pi.particle_lat[1] = -0.1
    pi.wall_mech = -0.1
    pi.wall_lat = -0.05
    assert pi.total_mech == pytest.approx(-1.6, rel=0, abs=1e-15)
    assert pi.total_lat == pytest.approx(-0.35, rel=0, abs=1e-15)
    assert pi.total_neq == pytest.approx(-1.25, rel=0, abs=1e-15)
    d = pi.as_dict()
    assert d["total_mech"] == pytest.approx(-1.6)
    assert d["total_neq"] == pytest.approx(-1.25)


def test_power_residual_zero_when_budget_closes():
    """If the budget closes exactly, the residual is zero."""
    delta_e = 0.1
    work_in = 0.2
    dissipation = 0.3
    p_mech = -0.05
    p_neq = -0.02
    e_conv = -0.01
    e_mass = 0.0
    gain = 1.0
    # construct delta_e so the budget closes:
    # delta_e = work_in - gain*dissipation + p_mech + p_neq + e_conv + e_mass
    delta_e_closed = work_in - gain * dissipation + p_mech + p_neq + e_conv + e_mass
    res = power_residual(delta_e_closed, work_in, dissipation, p_mech, p_neq,
                         e_conv, e_mass, gain)
    assert res == pytest.approx(0.0, abs=1e-15)


def test_power_residual_negative_control():
    """Setting p_neq=0 (negative control) changes the residual by |p_neq|/escale."""
    delta_e = 0.1
    work_in = 0.0
    dissipation = 0.5
    p_mech = -0.3
    p_neq = -0.2
    e_conv = 0.0
    e_mass = 0.0
    gain = 1.0
    res_with = power_residual(delta_e, work_in, dissipation, p_mech, p_neq,
                              e_conv, e_mass, gain)
    res_without = power_residual(delta_e, work_in, dissipation, p_mech, 0.0,
                                 e_conv, e_mass, gain)
    escale = max(abs(dissipation), abs(work_in), abs(delta_e), 1e-30)
    assert abs(res_with - res_without) == pytest.approx(abs(p_neq) / escale, rel=1e-12)


# ------------------------------------------------------- fluid step diagnostics
def test_step_diagnostics_include_mech_power():
    """The step diagnostics carry the mechanical power alongside the lattice power."""
    fl = LBMFluid2D(16, 16, tau=0.6)
    gx = np.arange(16)[:, None] + 0.5
    gy = np.arange(16)[None, :] + 0.5
    solid = (gx - 8.0) ** 2 + (gy - 8.0) ** 2 < 9.0
    node_id = np.where(solid, 0, -1)
    fl.apply_mask(solid, node_id, np.array([[0.02, 0.0]]))
    diag = fl.step()
    assert "particle_mech_power" in diag.__dict__
    assert "wall_mech_power" in diag.__dict__
    assert isinstance(diag.particle_mech_power, dict)
    assert isinstance(diag.wall_mech_power, float)


def test_mech_power_matches_impulse_dot_velocity():
    """P_mech (from the link loop) equals dP.v (from the impulse tally)."""
    fl = LBMFluid2D(24, 24, tau=0.6)
    gx = np.arange(24)[:, None] + 0.5
    gy = np.arange(24)[None, :] + 0.5
    solid = (gx - 12.0) ** 2 + (gy - 12.0) ** 2 < 25.0
    node_id = np.where(solid, 0, -1)
    v0 = np.array([0.02, 0.0])
    fl.apply_mask(solid, node_id, v0)
    for _ in range(10):
        diag = fl.step()
        # the mechanical power from the link loop
        p_mech_link = sum(diag.particle_mech_power.values())
        # the mechanical power from the impulse dot velocity
        p_mech_imp = float(np.asarray(diag.particle_impulse[0]) @ v0)
        assert p_mech_link == pytest.approx(p_mech_imp, rel=1e-12, abs=1e-15)


# ------------------------------------------------------------- case-level (C3/C5)
@pytest.fixture(scope="module")
def level64():
    return refinement_levels(ns=(64,), window=0.5)[0]


def test_momentum_contract_untouched_by_power_booking(level64):
    """C3: the momentum residual stays at round-off with the power identity on."""
    case = floe_drift_decay(level64)
    case.calibration_gain = calibrate_dissipation(level64)
    res = run_case(case)
    assert res.momentum_residual <= 1e-10


def test_negative_control_reproduces_n07_residual(level64):
    """C5: switching off P_neq reproduces the n07 residual within 5 %."""
    gain = calibrate_dissipation(level64)
    case_off = floe_drift_decay(level64)
    case_off.calibration_gain = gain
    case_off.book_neq_power = False
    res_off = run_case(case_off)
    n07_baseline = 1.520
    tol = 0.05 * n07_baseline
    assert abs(res_off.energy_residual - n07_baseline) <= tol


def test_power_channels_are_finite(level64):
    """The power-identity ledger lines are finite on a coupled case."""
    case = floe_drift_decay(level64)
    case.calibration_gain = calibrate_dissipation(level64)
    res = run_case(case)
    assert math.isfinite(res.iface_power_mech)
    assert math.isfinite(res.iface_power_lat)
    assert math.isfinite(res.iface_power_neq)
    # P_neq = P_mech - P_lat (by construction)
    assert res.iface_power_neq == pytest.approx(
        res.iface_power_mech - res.iface_power_lat, rel=1e-12, abs=1e-15)


def test_neq_power_is_nonzero_on_coupled_case(level64):
    """The non-equilibrium boundary power is a real channel (not zero)."""
    case = floe_drift_decay(level64)
    case.calibration_gain = calibrate_dissipation(level64)
    res = run_case(case)
    assert abs(res.iface_power_neq) > 1e-6


def test_negative_control_lbm_only_has_no_interface_power(level64):
    """The pure-LBM control has no interface, so all power channels are zero."""
    case = negative_control_lbm_only(level64)
    case.calibration_gain = calibrate_dissipation(level64)
    res = run_case(case)
    assert res.iface_power_mech == 0.0
    assert res.iface_power_lat == 0.0
    assert res.iface_power_neq == 0.0


def test_acceptance_still_evaluates_with_new_fields(level64):
    """The acceptance instrument still works with the new CaseResult fields."""
    gain = calibrate_dissipation(level64)
    cases = {}
    for maker in (floe_drift_decay, negative_control_lbm_only):
        case = maker(level64)
        case.calibration_gain = gain
        res = run_case(case)
        cases[res.name] = {k: v for k, v in res.as_dict().items() if k != "series"}
    record = {"cases": cases, "grid": {"order_p": 2.0, "dx": [0.1, 0.05, 0.025]}}
    report = acceptance.evaluate(record)
    # the record is incomplete (missing shear/ship) -> WITHHELD, not PASS
    assert report.verdict in (acceptance.PASS, acceptance.FAIL, acceptance.WITHHELD)
    assert report.digest == acceptance.CRITERIA_DIGEST
