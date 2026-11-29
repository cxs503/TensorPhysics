"""Pytest: SIR API endpoint ``/api/v1/ice/resistance``.

Acceptance criteria for mission 28343:
1. The endpoint returns a valid JSON response with all required fields.
2. The Lindqvist resistance values are physically plausible (positive, correct order of magnitude).
3. Domain validation works: ``strict=True`` raises 422 for out-of-domain inputs.
4. Component breakdown sums to total resistance.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Ensure the src directory is on the path
HERE = Path(__file__).resolve()
REPO = HERE.parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from tensorphysics.ice.api import app  # noqa: E402
from tensorphysics.ice.resistance import DomainLimits, ShipGeometry  # noqa: E402

client = TestClient(app)


# ---------------------------------------------------------------------------
# 1. happy path: valid request returns correct structure
# ---------------------------------------------------------------------------


def test_sir_endpoint_returns_200() -> None:
    payload = {
        "h": 1.0,
        "V": 3.0,
        "ship": {
            "L_pp": 150.0,
            "B": 24.0,
            "T": 8.5,
            "bow_angle_deg": 30.0,
            "flare_deg": 25.0,
            "displacement_t": 21000.0,
            "installed_power_MW": 22.0,
            "eta_D": 0.55,
        },
        "sigma_c": 5.0e6,
        "sigma_f": 0.5e6,
        "mu": 0.15,
        "strict": False,
    }
    resp = client.post("/api/v1/ice/resistance", json=payload)
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["status"] == "ok"
    assert data["state"] == "level"
    assert data["h_m"] == pytest.approx(1.0, rel=1e-6)
    assert data["V_ms"] == pytest.approx(3.0, rel=1e-6)
    assert data["V_kn"] == pytest.approx(3.0 / 0.514444, rel=1e-6)


def test_sir_component_breakdown_consistent() -> None:
    """R_total must equal R_crush + R_break + R_submersion (within float tolerance)."""

    payload = {
        "h": 1.5,
        "V": 4.0,
        "ship": {"L_pp": 150.0, "B": 24.0, "T": 8.5, "bow_angle_deg": 30.0, "flare_deg": 25.0},
        "sigma_c": 5.0e6,
        "sigma_f": 0.5e6,
        "mu": 0.15,
    }
    data = client.post("/api/v1/ice/resistance", json=payload).json()
    total = data["R_total_N"]
    components = data["R_crush_N"] + data["R_break_N"] + data["R_submersion_N"]
    assert abs(total - components) / total < 1e-10, (
        f"Component sum {components:.2f} != total {total:.2f}"
    )


def test_sir_order_of_magnitude() -> None:
    """1.0 m ice at 5 kn: resistance should be in the 1-5 MN range for a PC6 ship."""

    V_kn = 5.0
    payload = {
        "h": 1.0,
        "V": V_kn * 0.514444,
        "ship": {"L_pp": 150.0, "B": 24.0, "T": 8.5, "bow_angle_deg": 30.0, "flare_deg": 25.0},
    }
    data = client.post("/api/v1/ice/resistance", json=payload).json()
    assert 1.0e6 < data["R_total_N"] < 5.0e6, f"R_total={data['R_total_N']:.2f} N out of range"


def test_sir_all_required_fields_present() -> None:
    """Every field declared in IceResistanceResponse must be in the JSON."""

    required = {
        "status", "state", "h_m", "V_ms", "V_kn",
        "R_crush_N", "R_break_N", "R_submersion_N", "R_total_N", "R_total_kN",
        "C_crush", "C_break", "C_submersion", "Fr_h", "Fr_L",
        "flags", "domain_ok", "requested",
    }
    data = client.post("/api/v1/ice/resistance", json={
        "h": 1.0, "V": 2.0, "ship": {"L_pp": 150.0, "B": 24.0, "T": 8.5}
    }).json()
    missing = required - set(data.keys())
    assert not missing, f"Missing fields: {missing}"


# ---------------------------------------------------------------------------
# 2. domain validation
# ---------------------------------------------------------------------------


def test_strict_mode_rejects_out_of_domain() -> None:
    """h > 0.03 L should trigger 422 in strict mode."""

    payload = {
        "h": 5.0,  # > 0.03 * 150 = 4.5
        "V": 3.0,
        "ship": {"L_pp": 150.0, "B": 24.0, "T": 8.5},
        "strict": True,
    }
    resp = client.post("/api/v1/ice/resistance", json=payload)
    assert resp.status_code == 422, f"Expected 422, got {resp.status_code}: {resp.text}"


def test_lenient_mode_clips_and_flags() -> None:
    """h > 0.03 L in non-strict mode should clip and set domain_ok=False."""

    ship = ShipGeometry(L_pp=150.0, B=24.0, T=8.5)
    lim = DomainLimits().h_limit(ship)  # min(0.03*L, 0.10*B) = 2.4
    
    payload = {
        "h": 5.0,
        "V": 3.0,
        "ship": {"L_pp": 150.0, "B": 24.0, "T": 8.5},
        "strict": False,
    }
    data = client.post("/api/v1/ice/resistance", json=payload).json()
    assert not data["domain_ok"]
    assert any("H_TRUNCATED" in f for f in data["flags"])
    assert data["h_m"] == pytest.approx(lim, rel=1e-6)


def test_negative_thickness_rejected() -> None:
    """h <= 0 is invalid."""

    payload = {"h": -0.1, "V": 2.0, "ship": {"L_pp": 150.0, "B": 24.0, "T": 8.5}}
    resp = client.post("/api/v1/ice/resistance", json=payload)
    assert resp.status_code == 422


def test_negative_speed_rejected() -> None:
    """V < 0 is invalid."""

    payload = {"h": 1.0, "V": -1.0, "ship": {"L_pp": 150.0, "B": 24.0, "T": 8.5}}
    resp = client.post("/api/v1/ice/resistance", json=payload)
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# 3. parameter sensitivity (quick sanity)
# ---------------------------------------------------------------------------


def test_sigma_c_affects_crushing() -> None:
    """Doubling sigma_c should roughly double R_crush."""

    base = client.post("/api/v1/ice/resistance", json={
        "h": 1.0, "V": 2.0, "ship": {"L_pp": 150.0, "B": 24.0, "T": 8.5}, "sigma_c": 5.0e6
    }).json()
    high = client.post("/api/v1/ice/resistance", json={
        "h": 1.0, "V": 2.0, "ship": {"L_pp": 150.0, "B": 24.0, "T": 8.5}, "sigma_c": 10.0e6
    }).json()
    assert high["R_crush_N"] > 1.8 * base["R_crush_N"]
    assert high["R_crush_N"] < 2.2 * base["R_crush_N"]


def test_speed_affects_submersion() -> None:
    """Higher speed increases R_submersion (V^2 term)."""

    low = client.post("/api/v1/ice/resistance", json={
        "h": 1.0, "V": 1.0, "ship": {"L_pp": 150.0, "B": 24.0, "T": 8.5}
    }).json()
    high = client.post("/api/v1/ice/resistance", json={
        "h": 1.0, "V": 4.0, "ship": {"L_pp": 150.0, "B": 24.0, "T": 8.5}
    }).json()
    assert high["R_submersion_N"] > 3.0 * low["R_submersion_N"]
