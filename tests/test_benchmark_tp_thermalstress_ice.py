"""Regression guard for the TP-THERMALSTRESS-ICE benchmark case.

The case verifies that the plane-strain thermal stress in a cooling ice sheet
``sigma(z) = -E*alpha_T*(T(z) - <T>)/(1 - nu)`` (Timoshenko & Goodier 1970,
Ch. 13) is reproduced by ``tensorphysics.ice_thermal_stress``:

* the surface stress of a surface-cooled sheet (early time, thermal
  penetration depth << H) approaches the classical constrained-plate value
  ``sigma_surface = E*alpha_T*dT/(1 - nu)`` within ``rel_tol = 0.05``;
* the numerical stress profile is self-consistent with the closed form
  (max pointwise relative error ~ 0) and the field is self-equilibrating
  (``int sigma dz = 0``).

These guards pin the m31446 benchmark run:
1. the ``case.json`` reference against the independently recomputed closed
   form (guards against a silently edited reference),
2. the benchmark's ``run_case`` (IceThermalConduction + ThermalStressSolver)
   against the reference within the pre-declared 0.05 tolerance,
3. the physical invariants: self-consistent profile, zero net force, and the
   early-time limit (surface stress -> classical value as t -> 0).
"""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
BENCH = REPO / "benchmarks" / "TP-THERMALSTRESS-ICE"

#: Benchmark parameters (TP-THERMALSTRESS-ICE, m31446)
E = 9.0e9
NU = 0.33
ALPHA_T = 50e-6
DT = 10.0
H = 1.0
NZ = 100
T_SEC = 60.0
DT_STEP = 60.0

#: Classical constrained-plate value (Timoshenko & Goodier 1970, Ch. 13)
REF = E * ALPHA_T * DT / (1.0 - NU)  # 6.7164179e6 Pa


def _load_run():
    """Import the benchmark run.py (one-command reproduction)."""
    spec = importlib.util.spec_from_file_location(
        "tp_thermalstress_ice_run", BENCH / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def run_mod():
    return _load_run()


def test_case_reference_matches_closed_form():
    """case.json reference == E*alpha_T*dT/(1-nu) (no silent edit)."""
    case = json.loads((BENCH / "case.json").read_text())
    ref_design = case["ref"][0]["value"]
    assert abs(ref_design - REF) < 1e-9 * abs(REF), (
        f"case.json reference {ref_design} != closed form {REF}")


def test_surface_stress_within_tolerance(run_mod):
    """Surface stress of the cooling sheet within 5% of the classical value."""
    res = run_mod.run_case(E, NU, ALPHA_T, DT, H, NZ, T_SEC, DT_STEP)
    rel_err = res["rel_err_surface"]
    assert rel_err <= 0.05, (
        f"surface stress rel_err {rel_err:.4f} > 0.05 "
        f"(got {res['sigma_surface_Pa']:.3f} Pa, ref {REF:.3f} Pa)")
    # early-time regime: penetration depth must be << H
    assert res["penetration_depth_m"] < 0.1 * H


def test_profile_self_consistent_and_equilibrated(run_mod):
    """Profile matches the closed form and the field is self-equilibrating."""
    res = run_mod.run_case(E, NU, ALPHA_T, DT, H, NZ, T_SEC, DT_STEP)
    # closed-form profile check (max pointwise relative error ~ 0)
    assert res["max_pointwise_rel_closed_form"] < 1e-12
    # net force ~ 0 (self-equilibrating stress field)
    assert abs(res["net_force_Pa_m"]) < 1e-6 * abs(res["sigma_surface_Pa"]) * H
    # surface in tension, interior in compression
    sigma = np.asarray(res["profile"]["sigma"])
    assert sigma[0] > 0
    assert np.min(sigma) < 0


def test_early_time_limit(run_mod):
    """Surface stress -> classical value as t -> 0 (monotonic approach)."""
    t_list = [30.0, 60.0, 120.0, 300.0]
    rows = run_mod.time_sweep(E, NU, ALPHA_T, DT, H, NZ, DT_STEP, t_list)
    s = [r["sigma_surface_Pa"] for r in rows]
    # all within 5% of the classical value
    assert all(abs(v - REF) / abs(REF) <= 0.05 for v in s)
    # monotonic decrease with t (early-time limit: t=0 gives the closest value)
    assert s[0] > s[-1]
