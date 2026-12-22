"""Publish the P364W3-N01 report to the platform API.

Every number is injected from ``artifacts/p364w3_n01/report.json`` (the
single source of truth); figures are base64-embedded (JPEG, < 250 KB
payload).  Credentials come from the environment; nothing secret is
printed.
"""
from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "artifacts" / "p364w3_n01" / "report.json"
DOC = ROOT / "docs" / "m34335" / "P364W3_N01_REPORT.md"
FIGDIR = ROOT / "artifacts" / "p364w3_n01"

BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/")
USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
PASS = os.environ.get("TENSOR_AGENT_PASS", "EcoTest!2026pass")


def post(path, payload, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode())


def main() -> int:
    r = json.loads(REPORT.read_text(encoding="utf-8"))
    markdown = DOC.read_text(encoding="utf-8")

    figures = []
    for name, caption in (
        ("fig_dcb_enf_mmb.jpg",
         "DCB / ENF / MMB delamination load-displacement curves (CFRP-like, E=135 GPa, "
         "G_Ic=280 J/m^2, G_IIc=790 J/m^2, eta=1.75)."),
        ("fig_bk_law.jpg",
         "Benzeggagh-Kenane mixed-mode toughness G_c(psi) with the three MMB validation "
         "points (G_I/G_T = 0.3, 0.5, 0.7)."),
        ("fig_mortar_hertz.jpg",
         "Ice-structure indentation: mortar-contact load-displacement vs the Hertz closed "
         "form (the model is stiffer than the half-space Hertz)."),
    ):
        raw = (FIGDIR / name).read_bytes()
        figures.append({
            "name": name,
            "caption": caption,
            "png_base64": base64.b64encode(raw).decode("ascii"),
        })

    report = {
        "title": r["title"],
        "summary": r["summary"],
        "scenario_key": r["scenario_key"],
        "mission_id": r["mission_id"],
        "tags": r["tags"],
        "markdown": markdown,
        "figures": figures,
    }

    # schema limits (fail fast)
    assert len(report["title"]) <= 200
    assert len(report["summary"]) <= 500
    assert len(report["markdown"]) <= 200_000
    assert len(report["tags"]) <= 10
    assert len(report["figures"]) <= 12

    payload_size = len(json.dumps(report).encode())
    print("payload bytes:", payload_size, "(limit 240 KB)")
    if payload_size > 240 * 1024:
        raise SystemExit("payload too large")

    data = post("/auth/login", {"username": USER, "password": PASS})
    token = (data.get("access_token") or data.get("token")
             or (data.get("data") or {}).get("access_token"))
    if not token:
        raise SystemExit("could not obtain a token")

    resp = post("/tensor/reports", report, token)
    print("report created:", json.dumps(resp, ensure_ascii=False)[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
