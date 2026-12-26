"""Regression guard for benchmark TP-CYLSHELL-EXT-PRESS (round 2).

Round 1 compared the repository solver ``CylindricalShellExternalPressure``
(which *is* the closed form p_n = (n^2 - 1) D_eff / R^3) against the same
closed form, so its agreement was tautological.  Round 2 added an independent
discrete corotational ring eigenvalue (``ring_fem.py``): N straight segments,
extensional EA = E' t, bending EI = D_eff (plane strain E' = E/(1-nu^2)),
follower external pressure with exact potential +p A, and the pre-stress fixed
point of the mode-n generalised eigenproblem.

Guards:
* the discrete-ring eigenvalue recovers the Timoshenko-Gere long-tube value
  p_cr = E/(4 (1 - nu^2)) (t/R)^3 within 2 % (predeclared rel_tol) and the
  critical circumferential mode is n = 2;
* the mode curve p_n is increasing for n >= 2 (minimum at n = 2);
* the mesh error is O(1/N^2) (N=48 -> N=96 reduces the error by ~4x).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_BENCH = _ROOT / "benchmarks" / "TP-CYLSHELL-EXT-PRESS"
for _p in (_ROOT / "src", _BENCH):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ring_fem  # noqa: E402

E, NU, T, R = 206e9, 0.3, 0.005, 0.5
REF = E / (4.0 * (1.0 - NU ** 2)) * (T / R) ** 3


@pytest.fixture(scope="module")
def curve_n96():
    return ring_fem.mode_curve(E, NU, T, R, range(2, 9), N=96)


def test_component_properties():
    """n=2 critical pressure is within the 2 % tolerance and is the minimum."""
    p2 = ring_fem.mode_critical_pressure(2, E, NU, T, R, N=192)
    assert abs(p2 / REF - 1.0) <= 0.02


def test_mode_curve_increasing_minimum_at_n2(curve_n96):
    ns = sorted(curve_n96)
    assert ns[0] == 2
    ps = [curve_n96[n] for n in ns]
    assert ps[0] == min(ps)
    assert all(ps[i + 1] > ps[i] for i in range(len(ps) - 1))
    # every mode within 3 % of the closed form at N=96
    for n in ns:
        analytic = (n ** 2 - 1) * E * T ** 3 / (12.0 * (1.0 - NU ** 2) * R ** 3)
        assert abs(curve_n96[n] / analytic - 1.0) <= 0.03


def test_second_order_mesh_convergence():
    p48 = ring_fem.mode_critical_pressure(2, E, NU, T, R, N=48)
    p96 = ring_fem.mode_critical_pressure(2, E, NU, T, R, N=96)
    e48, e96 = abs(p48 / REF - 1.0), abs(p96 / REF - 1.0)
    assert e96 < e48
    # O(1/N^2): halving the segment size reduces the error by a factor ~4
    assert 3.0 <= e48 / e96 <= 8.0
