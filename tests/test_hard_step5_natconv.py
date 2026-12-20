"""Regression tests for the isolated Hard-H7 natural-convection repair."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve()
_SOLVER_PATH = _HERE.parents[1] / "benchmarks" / "TP-NATCONV-DEVAHLDAVIS" / "hard_step5" / "solver.py"
_SPEC = importlib.util.spec_from_file_location("_hard_step5_solver_under_test", _SOLVER_PATH)
if _SPEC is None or _SPEC.loader is None:  # pragma: no cover
    raise ImportError(f"cannot load {_SOLVER_PATH}")
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


def test_thermal_scaling_and_buoyancy_face_average():
    nx = ny = 16
    Ra, Pr = 1.0e4, 0.71
    s = mod.CorrectedCavity(nx, ny, Ra, Pr)
    assert s.nu == pytest.approx(Pr)
    assert s.re == pytest.approx(1.0 / Pr)
    s.T[:] = np.linspace(0.0, 1.0, ny)[None, :]
    f = s._buoyancy()
    assert f.shape == (nx, ny + 1)
    assert np.allclose(f[:, 1:-1], Ra * Pr * 0.5 * (s.T[:, :-1] + s.T[:, 1:]))


def test_nusselt_stencils_reproduce_linear_conduction_exactly():
    nx = ny = 16
    s = mod.CorrectedCavity(nx, ny, 1.0e4, 0.71)
    x = (np.arange(nx) + 0.5) / nx
    s.T[:] = (1.0 - x)[:, None]
    assert s.nusselt(order=1) == pytest.approx(1.0, abs=1.0e-12)
    assert s.nusselt(order=2) == pytest.approx(1.0, abs=1.0e-12)


def test_projection_removes_complete_provisional_divergence():
    s = mod.CorrectedCavity(16, 16, 1.0e4, 0.71)
    s.T[:] = np.linspace(0.0, 1.0, 16)[None, :]
    s.body_force_y = s._buoyancy()
    dt = mod._auto_dt(s.h, s.Pr)
    s.step(dt)
    assert s.max_divergence() < 1.0e-6


def test_secondary_midlines_are_not_swapped():
    uc = np.arange(25, dtype=float).reshape(5, 5)
    vc = 100.0 + np.arange(25, dtype=float).reshape(5, 5)
    out = mod._line_extrema(uc, vc)
    # Vertical midline x=2: uc[2, :] = 10..14; horizontal midline y=2:
    # vc[:, 2] = 102,107,112,117,122.
    assert out["u_max_vertical_midline"] == 14.0
    assert out["v_max_horizontal_midline"] == 122.0


def test_import_does_not_change_legacy_default_behaviour():
    legacy = mod.BoussinesqCavity(16, 16, 1.0e4, 0.71)
    assert legacy.nu == pytest.approx(1.0 / 0.71)
    # The legacy calibration factor remains present; the repair is opt-in.
    legacy.T[:] = 0.5
    assert np.allclose(legacy._buoyancy(), 1.0e4 * 0.5 * 0.744)


def test_ra1e4_n32_meets_predeclared_three_percent_gate():
    rec = mod.run_case(32, 32, 1.0e4, 0.71, t_final=1.5,
                       steady_window=2000, steady_tol=1.0e-4)
    assert rec["rel_error"] <= 0.03, rec["rel_error"]
    assert rec["steady"]["last_window_nu_ptp"] < 1.0e-3
    assert rec["max_divergence"] < 1.0e-5
