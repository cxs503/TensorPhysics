"""Discrete conservation and complete observation-window checks."""
import numpy as np
import pytest

from tensorphysics.lbm_fem_fsi.fsi_cases import WaterHammerConfig, run_water_hammer_case


@pytest.mark.parametrize('nx,u,valve', [(100, 0.01, 0.0), (200, 0.1, 0.0),
                                        (400, 0.01, 0.0), (100, 0.01, 0.005),
                                        (100, 0.01, 0.01)])
def test_discrete_mass_and_momentum_balance(nx, u, valve):
    cfg = WaterHammerConfig(nx=nx, U_inlet=u, U_valve=valve, n_steps=100 + 2 * nx)
    result = run_water_hammer_case(cfg)
    b = result['conservation']
    assert b['initial_mass'] == pytest.approx(cfg.rho * nx * cfg.ny)
    assert b['initial_axial_momentum'] == pytest.approx(b['initial_mass'] * u)
    assert b['final_mass'] - b['initial_mass'] == pytest.approx(b['net_boundary_mass'], abs=1e-9)
    assert b['final_axial_momentum'] - b['initial_axial_momentum'] == pytest.approx(
        b['net_boundary_axial_momentum'], abs=1e-9)
    assert b['max_mass_residual_over_initial_mass'] < 1e-12
    assert b['max_momentum_residual_over_initial_mass'] < 1e-12
    if valve == 0:
        assert b['max_closed_valve_mass_flux'] < 1e-12
    else:
        assert b['max_closed_valve_mass_flux'] is None
    if valve == u:
        assert abs(b['net_boundary_mass']) < 1e-9
        assert abs(b['net_boundary_axial_momentum']) < 1e-9
    print(nx, u, valve, b['max_mass_residual_over_initial_mass'],
          b['max_momentum_residual_over_initial_mass'], b['max_closed_valve_mass_flux'],
          result['error'])


def test_partial_observation_window_is_not_a_plateau():
    cfg = WaterHammerConfig(nx=200, U_inlet=0.01)
    transit = (cfg.nx - 1) / (cfg.c_s + cfg.U_inlet)
    cfg.n_steps = cfg.closure_step + int(0.25 * transit) + 1
    result = run_water_hammer_case(cfg)
    assert len(result['p_history']) == cfg.n_steps
    assert result['measurement_window'] is None
    assert result['dp_measured'] is None
    assert result['error'] is None
