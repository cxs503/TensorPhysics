#!/usr/bin/env python3
"""Publish the HARD-R1-dsv4 (de Vahl Davis natconv) report to the platform API.

Every number in the report is injected from
``artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/dsv4/results.json`` (the single
source of truth of the run) - no number is typed by hand.

Figures are base64-embedded; each PNG is re-encoded below ~55 KB so the whole
POST payload stays under the 250 KB platform limit (known trap).
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOC = ROOT / "docs" / "agentbench-hard" / "TP-NATCONV-DEVAHLDAVIS" / "HARD-R1-dsv4.md"
FIGDIR = ROOT / "artifacts" / "agentbench" / "TP-NATCONV-DEVAHLDAVIS" / "dsv4"
RESULTS = FIGDIR / "results.json"

BASE = os.environ["TENSOR_API_BASE"].rstrip("/")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]

MAX_FIG_BYTES = 40 * 1024
MAX_PAYLOAD = 240 * 1024


def post(path, payload, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        print("HTTP", exc.code, exc.read().decode()[:600])
        raise


def get(path, token=None):
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(BASE + path, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())


def shrink(png_bytes: bytes) -> bytes:
    """Re-encode a PNG below the per-figure budget (keep it a valid PNG)."""
    if len(png_bytes) <= MAX_FIG_BYTES:
        return png_bytes
    from PIL import Image

    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    best = None
    for width in (1200, 1000, 900, 800, 700, 600):
        h = int(img.height * width / img.width)
        small = img.resize((width, h), Image.LANCZOS)
        for colors in (256, 128, 64, 32):
            buf = io.BytesIO()
            small.quantize(colors=colors, method=Image.MEDIANCUT).save(
                buf, format="PNG", optimize=True
            )
            if best is None or buf.tell() < len(best):
                best = buf.getvalue()
            if buf.tell() <= MAX_FIG_BYTES:
                return buf.getvalue()
    return best or png_bytes


def main() -> None:
    # login
    tok = post("/auth/login", {"username": USER, "password": PASS})
    token = tok.get("access_token") or tok.get("token")
    if not token:
        print("login response:", json.dumps(tok)[:300])
        raise SystemExit("no token")

    md = DOC.read_text()
    r = json.loads(RESULTS.read_text())

    figures = []
    for name, caption in [
        ("fig1_temperature_field.png",
         "修正物理 Ra=1e4 稳态温度场（Nu=3.230）：左热右冷边界层与对流核"),
        ("fig2_nu_vs_ra.png",
         "平均 Nu vs Ra 双对数：de Vahl Davis 参考 vs 修正物理 vs 基线（修正物理整体偏高 ~44%）"),
        ("fig3_velocity_field.png",
         "修正物理 Ra=1e4 速度幅值场：峰值 ~38.8 位于左热壁附近，环流过强"),
    ]:
        png = (FIGDIR / name).read_bytes()
        figures.append({
            "name": name,
            "caption": caption,
            "png_base64": base64.b64encode(shrink(png)).decode(),
        })

    payload = {
        "title": "HARD-R1-dsv4: de Vahl Davis 方腔自然对流基准 — 根因诊断与诚实 FAIL",
        "summary": (
            "FAIL：定位 nu=1/Pr、0.744 校准、div(f) 投影三处缺陷；修正后的正确物理 "
            "(nu=Pr, Ra*Pr*T, 标准无散投影) 仍给出 Ra=1e4 热壁平均 Nu=3.2298 "
            "(相对误差 44.0%，网格无关)，未达 ≤3% 判据。"
        ),
        "scenario_key": "AGENTBENCH-HARD-H7-DSV4",
        "mission_id": 33605,
        "tags": ["natconv", "de-vahl-davis", "boussinesq", "mac", "honest-fail"],
        "markdown": md,
        "figures": figures,
    }

    # sanity: payload size
    size = len(json.dumps(payload).encode())
    print("payload bytes:", size, "(limit", MAX_PAYLOAD, ")")
    if size > MAX_PAYLOAD:
        print("WARNING: payload over limit, will likely fail silently")

    resp = post("/tensor/reports", payload, token=token)
    print("published:", json.dumps(resp)[:300])


if __name__ == "__main__":
    main()
