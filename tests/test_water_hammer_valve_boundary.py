"""Independent acoustic reference and negative controls for the valve boundary."""
import numpy as np
import pytest

from tensorphysics.lbm_fem_fsi.fsi_cases import WaterHammerConfig, run_water_hammer_case


@pytest.mark.parametrize("nx", [100, 200, 400])
def test_incident_low_mach_pressure_and_no_upstream_wrap(nx):
    cfg = WaterHammerConfig(nx=nx, U_inlet=0.01, n_steps=100 + 2 * nx)
    result = run_water_hammer_case(cfg)
    reference = cfg.rho * cfg.U_inlet / np.sqrt(3.0)
    assert abs(result["dp_measured"] - reference) / reference < 0.03
    start, stop = result["measurement_window"]
    assert start > cfg.closure_step
    assert np.max(np.abs(np.asarray(result["upstream_p_history"][:stop]) - cfg.rho / 3)) < 1e-8
    assert np.allclose(result["p_history"][:cfg.closure_step], cfg.rho / 3, atol=1e-12, rtol=0)


def test_no_velocity_change_produces_no_pressure_jump():
    result = run_water_hammer_case(WaterHammerConfig(U_inlet=0.01, U_valve=0.01, n_steps=400))
    assert abs(result["dp_measured"]) < 1e-12


def test_short_run_does_not_invent_plateau():
    result = run_water_hammer_case(WaterHammerConfig(n_steps=110))
    assert result["measurement_window"] is None
    assert result["dp_measured"] is None
    assert result["error"] is None
