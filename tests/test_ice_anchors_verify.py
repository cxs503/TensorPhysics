"""Pytest: Lindqvist / IACS anchor implementation and verification (m28560).

The suite asserts the machine-verifiable content of
:mod:`tensorphysics.ice.anchors_verify`:

1. the canonical Lindqvist (1989) three-component law is a *sum* by
   construction (``R_total == R_crush + R_break + R_submersion``), is
   physically monotone (``R(h)`` up, ``R(V)`` up), has a speed-independent
   crushing term and a ``~ V^2`` submergence term;
2. the legacy ``ice_anchor`` transcription (``90 - phi/2`` stem-angle
   convention) is the *documented defect* -- its ``R_total`` diverges from the
   canonical value by ``> 100 %`` and the verification must flag it;
3. the IACS PC6 pressure-area law ``p(A) = p0 (A/A0)^(-e)`` reproduces the
   ``ice_nav_refs`` ``IACS_PC6_PANEL_PRESSURE_TABLE`` reference values to
   machine precision, is strictly decreasing in area, and the three
   in-repository IACS pressure implementations are *distinct* (a consumer
   must never silently mix 1.2 MPa / e=0.5, 5 MPa / e=-0.3 and
   2.5 MPa / e=0.45);
4. the full verification runner reports ``all_passed`` only when every
   per-check verdict is green.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
REPO = HERE.parents[1]
for _p in (str(REPO / "src"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tensorphysics.ice.anchors_verify import (  # noqa: E402
    IACS_PC6_REFERENCE_CONDITION,
    LINDQVIST_REFERENCE_CONDITION,
    PC6_SHIP,
    AnchorVerificationError,
    iacs_pressure_anchor,
    lindqvist_anchor,
    run_anchor_verification,
    verify_iacs_anchor,
    verify_lindqvist_anchor,
)


# ---------------------------------------------------------------------------
# Lindqvist anchor
# ---------------------------------------------------------------------------


def test_lindqvist_anchor_is_a_sum_by_construction():
    r = lindqvist_anchor(1.0, 2.0)
    assert r["R_total_N"] == pytest.approx(
        r["R_crush_N"] + r["R_break_N"] + r["R_submersion_N"], rel=1e-12
    )


def test_lindqvist_anchor_rejects_bad_inputs():
    with pytest.raises(AnchorVerificationError):
        lindqvist_anchor(0.0, 2.0)
    with pytest.raises(AnchorVerificationError):
        lindqvist_anchor(1.0, -1.0)


def test_lindqvist_crushing_is_speed_independent():
    a = lindqvist_anchor(1.0, 0.5)["R_crush_N"]
    b = lindqvist_anchor(1.0, 5.0)["R_crush_N"]
    assert a == pytest.approx(b, rel=1e-12)


def test_lindqvist_submersion_loglog_slope_matches_analytic():
    # R_s ~ a V^2 + b V^3 (a = 0.15, b = 0.3/sqrt(g h)) => slope = (2+3x)/(1+x)
    V, h, dV = 2.0, 1.0, 1e-5
    s0 = lindqvist_anchor(h, V - dV)["R_submersion_N"]
    s1 = lindqvist_anchor(h, V + dV)["R_submersion_N"]
    slope = (math.log(s1) - math.log(s0)) / (math.log(V + dV) - math.log(V - dV))
    x = 2.0 * V / math.sqrt(9.80665 * h)
    analytic = (2.0 + 3.0 * x) / (1.0 + x)
    assert slope == pytest.approx(analytic, rel=1e-6)
    # the C_s V-dependence pushes the slope above the pure V^2 value of 2
    assert slope > 2.0


def test_lindqvist_physical_monotonicity():
    r_lo = lindqvist_anchor(0.5, 2.0)["R_total_N"]
    r_hi = lindqvist_anchor(1.5, 2.0)["R_total_N"]
    assert r_hi > r_lo
    v_lo = lindqvist_anchor(1.0, 0.5)["R_total_N"]
    v_hi = lindqvist_anchor(1.0, 1.5)["R_total_N"]
    assert v_hi > v_lo


def test_lindqvist_verification_all_checks_pass():
    out = verify_lindqvist_anchor()
    assert out["anchor"] == "lindqvist_1989"
    assert out["passed"] is True
    assert all(c["passed"] for c in out["checks"])
    # the canonical PC6 value at h=1, V=2 is ~2.8 MN (not the legacy ~10.8 MN)
    assert 2.0e6 < out["R_total_kN"] * 1e3 < 4.0e6


def test_lindqvist_legacy_defect_is_quantified():
    out = verify_lindqvist_anchor()
    assert out["legacy_divergence_pct"] is not None
    assert out["legacy_divergence_pct"] > 100.0


# ---------------------------------------------------------------------------
# IACS anchors
# ---------------------------------------------------------------------------


def test_iacs_pressure_anchor_reproduces_corpus_table():
    out = verify_iacs_anchor()
    assert out["anchor"] == "iacs_polar_class"
    assert out["passed"] is True
    assert all(c["passed"] for c in out["checks"])


def test_iacs_pressure_anchor_is_monotone_decreasing():
    areas = [0.5, 1.0, 2.0, 4.0, 8.0]
    p = [iacs_pressure_anchor(a)["p_MPa"] for a in areas]
    assert all(p[i] > p[i + 1] for i in range(len(p) - 1))
    # p0 = 2.5 MPa at A = 1 m^2 (the corpus reference)
    assert iacs_pressure_anchor(1.0)["p_MPa"] == pytest.approx(2.5)


def test_iacs_pressure_anchor_rejects_bad_inputs():
    with pytest.raises(AnchorVerificationError):
        iacs_pressure_anchor(0.0)
    with pytest.raises(AnchorVerificationError):
        iacs_pressure_anchor(1.0, p0_MPa=0.0)
    with pytest.raises(AnchorVerificationError):
        iacs_pressure_anchor(1.0, exponent=1.5)


def test_iacs_three_implementations_are_distinct():
    out = verify_iacs_anchor()
    impls = out["p_at_1m2_MPa"]
    assert len({round(v, 6) for v in impls.values()}) == 3
    # hull_icebelt_fem: 1.2 MPa / e=0.5 ; elasto: 5 MPa / e=-0.3 ; corpus: 2.5 MPa
    assert impls["hull_icebelt_fem"] == pytest.approx(1.2, rel=1e-9)
    assert impls["elastoplastic_collapse"] == pytest.approx(5.0, rel=1e-9)
    assert impls["ice_nav_refs_corpus"] == pytest.approx(2.5, rel=1e-9)


def test_iacs_pc6_design_thickness_is_conservative_upper_bound():
    # hull_icebelt_fem uses the conservative upper bound of the IACS UR I PC6
    # range (1.5 m); the ice_nav_refs corpus records the nominal 1.2 m with
    # band [1.0, 1.4].  The 1.5 m value is >= the nominal -- a documented
    # divergence between the conservative design value and the nominal band.
    from tensorphysics.hull_icebelt_fem import iacs_pressure as hp
    from tensorphysics.ice_nav_refs import load_corpus

    corpus = load_corpus()
    band = corpus.get("IACS_PC6_DESIGN_ICE_THICKNESS")
    h_pc6 = hp.design_ice_thickness("PC6")
    assert h_pc6 == pytest.approx(1.5)
    assert h_pc6 >= band.values["h_nominal_m"]
    # the conservative upper bound sits above the nominal band upper edge
    assert h_pc6 > band.values["h_upper_m"]


# ---------------------------------------------------------------------------
# full runner
# ---------------------------------------------------------------------------


def test_full_verification_runner_reports_all_passed():
    out = run_anchor_verification()
    assert out["mission_id"] == 28560
    assert out["all_passed"] is True
    assert out["n_passed"] == out["n_checks"]
    assert out["lindqvist"]["passed"] is True
    assert out["iacs"]["passed"] is True
