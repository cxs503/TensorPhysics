"""Regression guard for the TP-SMITH-BOXGIRDER benchmark case.

The case verifies that the incremental Smith-method hull-girder solver
(``tensorphysics.smith_chain``) reproduces the *exact* rigid-plastic limit
moment ``M_p = sigma_y Z_p`` of a compact (beta < 1) thin-walled box girder.

These tests are deliberately cheap (one Smith analysis with a coarse grid) so
they can run in CI; they pin

1. the closed-form plastic modulus of the symmetric box against the repo helper
   (the reference used by the case sheet),
2. the design reference value stored in ``case.json`` against the recomputed
   value (guards against a silently edited reference),
3. the Smith limit moment against the analytic plastic moment within the
   pre-declared 2 % tolerance, together with the expected collapse mode
   (pure yielding) and the plastic neutral axis at mid-depth.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from tensorphysics.smith_chain import (
    AH32,
    analyse_section,
    box_girder,
    exact_box_plastic_modulus,
    plate_slenderness,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASE = ROOT / "benchmarks" / "TP-SMITH-BOXGIRDER" / "case.json"

B, H, T = 0.5, 0.4, 0.02
REL_TOL = 0.02


def _closed_form_plastic_modulus(B: float, H: float, t: float) -> float:
    """``Z_p = B t (H - t) + 2 t (H/2 - t)^2`` (equal-area NA at mid-depth)."""
    return B * t * (H - t) + 2.0 * t * (H / 2.0 - t) ** 2


def test_closed_form_plastic_modulus_matches_repo_helper():
    assert _closed_form_plastic_modulus(B, H, T) == pytest.approx(
        exact_box_plastic_modulus(B, H, T), rel=1e-12
    )


def test_case_reference_matches_recomputed_value():
    case = json.loads(CASE.read_text(encoding="utf-8"))
    ref = float(case["ref"][0]["value"])
    recomputed = AH32.sigma_y0 * exact_box_plastic_modulus(B, H, T) / 1e6
    assert ref == pytest.approx(recomputed, rel=1e-9)
    assert float(case["tolerance"]["rel_tol"]) == REL_TOL


def test_smith_limit_moment_matches_exact_plastic_moment():
    section = box_girder("compact", n_web_strips=8, material=AH32)
    # compact case: no plate buckling anywhere
    assert plate_slenderness(B, T, AH32) < 1.0
    assert plate_slenderness(H - 2 * T, T, AH32) < 1.0

    analysis = analyse_section(section, n_sub=4, n_steps=200)
    payload = analysis.as_dict()

    M_p = AH32.sigma_y0 * exact_box_plastic_modulus(B, H, T)
    rel_error = abs(payload["M_u_MNm"] * 1e6 - M_p) / M_p
    assert rel_error <= REL_TOL, rel_error
    assert payload["failure_mode"]["dominant"] == "yielding"
    assert payload["z_NA_m"] == pytest.approx(H / 2.0, abs=1e-6)