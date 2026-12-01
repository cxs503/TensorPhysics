#!/usr/bin/env python3
"""Submit the R73 ice-load compressed-sensing report to the Tensor API."""

import base64
import json
import os
import urllib.request

API_BASE = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
PASS = os.environ.get("TENSOR_AGENT_PASS", "")


def login():
    data = json.dumps({"username": USER, "password": PASS}).encode()
    req = urllib.request.Request(
        f"{API_BASE}/auth/login",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        body = json.loads(resp.read())
    return body.get("access_token", "")


def encode_png(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def main():
    token = login()
    if not token:
        raise RuntimeError("login failed")

    bench_dir = os.path.join(os.path.dirname(__file__),
                             "benchmarks", "verified", "ice_compressed_sensing")
    with open(os.path.join(os.path.dirname(__file__), "docs", "report_m28788.md")) as f:
        md = f.read()

    figures = [
        {
            "name": "reconstruction_error_curve.png",
            "caption": "L2 relative reconstruction error (median, log) vs sensor count M "
                       "for four CS algorithms; full-measurement baseline (M=64) and the "
                       "10% criterion threshold are overlaid. Bandlimited L1+debias crosses "
                       "10% at M=20; generic L1/OMP need M>=40 (CS phase transition).",
            "png_base64": encode_png(os.path.join(bench_dir, "reconstruction_error_curve.png")),
        },
        {
            "name": "field_reconstruction.png",
            "caption": "Full-ship ice-load distribution (N=64 stations) at a representative "
                       "time step: true vs reconstructed from M=20 strain measurements "
                       "(left), and the DCT coefficient spectra with the K=10 dominant-mode "
                       "band highlighted (right).",
            "png_base64": encode_png(os.path.join(bench_dir, "field_reconstruction.png")),
        },
    ]

    report = {
        "title": "R73 冰载荷时序压缩感知重建：稀疏应变测量→全船载荷分布（M=20/K=10/σ=1% 合成参考，五判据全过）",
        "summary": "从 M 个稀疏应变传感器重建 N=64 站全船冰载荷分布（K=10 稀疏 DCT 基）。"
                   "带限 L1+去偏（模型基 CS，利用冰载荷物理平滑性）在合成参考 M=20/K=10/σ=1% "
                   "处中位数误差 5.24%（<10% 判据过）；M 扫描 {5,10,20,40} 严格单调下降；"
                   "全测量基线（M=64）误差 2.61%，压缩比 3.2×。通用 L1/OMP 在 M=20 处 46%/76% "
                   "（CS 相变，需 M>=37），为诚实对比。五判据全过；<3% 精度需 M>=40。",
        "scenario_key": "R73-ICE-COMPRESSED-SENSING",
        "mission_id": 28788,
        "tags": ["ice", "compressed-sensing", "reconstruction", "sparsity", "benchmark", "R73"],
        "markdown": md,
        "figures": figures,
    }

    req = urllib.request.Request(
        f"{API_BASE}/tensor/reports",
        data=json.dumps(report).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {token}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read())
    print("Report submitted:", json.dumps(body, indent=2)[:500])


if __name__ == "__main__":
    main()
