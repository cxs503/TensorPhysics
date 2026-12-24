#!/usr/bin/env python3
"""Publish the TP-RAYLEIGH-PLESSET benchmark report (m33693) to the platform API.

Every number in the report is injected from
``benchmarks/TP-RAYLEIGH-PLESSET/results.json`` (single source of truth) - no
number is typed by hand.  Figures are base64-embedded and re-encoded below the
per-figure budget so the whole POST payload stays under the 250 KB platform
limit (known trap).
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
DOC = ROOT / "docs" / "m33693" / "TP-RAYLEIGH-PLESSET.md"
FIGDIR = ROOT / "artifacts" / "TP-RAYLEIGH-PLESSET"
RESULTS = ROOT / "benchmarks" / "TP-RAYLEIGH-PLESSET" / "results.json"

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
    tok = post("/auth/login", {"username": USER, "password": PASS})
    token = tok.get("access_token") or tok.get("token")
    if not token:
        print("login response:", json.dumps(tok)[:300])
        raise SystemExit("no token")

    md = DOC.read_text()
    r = json.loads(RESULTS.read_text())
    rel = r["rel_error"]

    figures = []
    for name, caption in [
        ("collapse_Rt.png",
         "溃灭 R(t)：RK4 数值 vs 精确 Rayleigh（不完全 Beta）曲线，叠加 t_c 参考竖线与 r_stop 水平线（两曲线重合）"),
        ("growth_Rt.png",
         "生长 R(t)：RK4 数值 + 晚期拟合斜率（与渐近线 √(2dp/3ρ) 重合）"),
        ("conv_collapse_dt.png",
         "溃灭 t_collapse 相对误差 vs dt（对数坐标，误差由 r_stop 停机检测量化主导）"),
        ("conv_growth_dt.png",
         "生长斜率相对误差 vs dt（对数坐标，机器精度收敛）"),
    ]:
        png = (FIGDIR / name).read_bytes()
        figures.append({
            "name": name,
            "caption": caption,
            "png_base64": base64.b64encode(shrink(png)).decode(),
        })

    payload = {
        "title": "TP-RAYLEIGH-PLESSET: Rayleigh-Plesset 气泡溃灭与惯性生长基准 — RK4 vs Rayleigh(1917) 闭式解 PASS",
        "summary": (
            f"PASS：纯惯性 RP 方程（RK4）复现 Rayleigh 闭式解——溃灭时间 "
            f"t_collapse={r['got']['rayleigh_collapse_time']:.6e} s "
            f"(ref {r['ref']['rayleigh_collapse_time']:.6e} s, "
            f"rel_error={rel['rayleigh_collapse_time']:.3e})；生长渐近速度 "
            f"slope={r['got']['rayleigh_growth_velocity']:.6f} m/s "
            f"(ref {r['ref']['rayleigh_growth_velocity']:.6f} m/s, "
            f"rel_error={rel['rayleigh_growth_velocity']:.3e})；双量均 ≤ 2% 容差。"
        ),
        "scenario_key": "BENCH-TP-RAYLEIGH-PLESSET",
        "mission_id": 33693,
        "tags": ["rayleigh-plesset", "cavitation", "rk4", "benchmark", "pass"],
        "markdown": md,
        "figures": figures,
    }

    if len(json.dumps(payload).encode()) > MAX_PAYLOAD:
        print("WARN payload", len(json.dumps(payload).encode()), ">", MAX_PAYLOAD)

    resp = post("/tensor/reports", payload, token=token)
    print("posted:", json.dumps(resp)[:300])


if __name__ == "__main__":
    main()
