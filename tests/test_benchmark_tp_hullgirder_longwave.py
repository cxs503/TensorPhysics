"""Regression guard for the TP-HULLGIRDER-LONGWAVE benchmark case.

The case verifies that the *numerical* cumulative shear-and-moment operator
(``tensorphysics.hullgirder.girder.shear_and_moment``, free-free rigid-body
balance + trapezoid integration) applied to the analytic long-wave load
profile of a uniform barge

    q(x) = rho g B zeta_a k^2 (L^2/24 - x^2/2)

reproduces the exact closed-form midship bending moment

    |M(L/2)| = rho g B zeta_a k^2 L^4 / 384 ,   k = 2 pi / wavelength.

These tests are deliberately cheap (a single 401-node integration) so they can
run in CI; they pin

1. the closed-form midship moment against the repo helper
   ``long_wave_closed_form_moment`` (the reference used by the case sheet),
2. the design reference value stored in ``case.json`` against the recomputed
   value (guards against a silently edited reference),
3. the numerical shear-and-moment of the analytic long-wave load profile
   against the closed form within the pre-declared 1 % tolerance.
"""

from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pytest

from tensorphysics.hullgirder.girder import shear_and_moment
from tensorphysics.hullgirder.model import RHO_WATER, GRAVITY
from tensorphysics.hullgirder.wave import long_wave_closed_form_moment

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASE = ROOT / "benchmarks" / "TP-HULLGIRDER-LONGWAVE" / "case.json"

L, B, WL, AMP = 200.0, 30.0, 400.0, 1.0
REL_TOL = 0.01


def _long_wave_load(x: np.ndarray) -> np.ndarray:
    """``q(x) = rho g B zeta_a k^2 (L^2/24 - x^2/2)`` [N/m]."""
    k = 2.0 * math.pi / WL
    return RHO_WATER * GRAVITY * B * AMP * k ** 2 * (L ** 2 / 24.0 - x ** 2 / 2.0)


def test_closed_form_matches_repo_helper():
    """The algebraic closed form equals the repo helper (reference source)."""
    k = 2.0 * math.pi / WL
    algebraic = RHO_WATER * GRAVITY * B * AMP * k ** 2 * L ** 4 / 384.0
    assert algebraic == pytest.approx(
        long_wave_closed_form_moment(L, B, WL, AMP), rel=1e-12
    )


def test_case_reference_matches_recomputed_value():
    case = json.loads(CASE.read_text(encoding="utf-8"))
    ref = float(case["ref"][0]["value"])
    recomputed = long_wave_closed_form_moment(L, B, WL, AMP)
    assert ref == pytest.approx(recomputed, rel=1e-9)
    assert float(case["tolerance"]["rel_tol"]) == REL_TOL


def test_numeric_shear_and_moment_matches_closed_form():
    """Numerical cumulative shear-and-moment of the analytic load profile."""
    x = np.linspace(-0.5 * L, 0.5 * L, 401)
    q = _long_wave_load(x)
    # the analytic long-wave load is self-balanced (int q dx = 0, int x q dx = 0);
    # the trapezoid residual is a tiny O(dx^2) discretisation artefact
    load_scale = float(np.max(np.abs(q)) * L)  # ~2.5e7 N
    assert np.trapezoid(q, x) == pytest.approx(0.0, abs=1e-4 * load_scale)
    assert np.trapezoid(x * q, x) == pytest.approx(0.0, abs=1e-4 * load_scale * L)

    _, m = shear_and_moment(x, q, support="free")
    numeric_mid = abs(m[m.size // 2])
    closed = long_wave_closed_form_moment(L, B, WL, AMP)
    rel_error = abs(numeric_mid - closed) / abs(closed)
    assert rel_error <= REL_TOL, rel_error
