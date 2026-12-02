#!/usr/bin/env python3
"""Submit the TP-LOCKIN-SDOF R1 independent-audit report (m29056) to the Tensor API."""

import base64
import json
import os
import urllib.request

_API = os.environ.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1")
_USER = os.environ.get("TENSOR_AGENT_USER", "eco_admin")
_PASS = os.environ.get("TENSOR_AGENT_PASS", "")
_ROOT = os.path.dirname(os.path.abspath(__file__))


def _login() -> str:
    req = urllib.request.Request(
        f"{_API}/auth/login",
        data=json.dumps({"username": _USER, "password": _PASS}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read()).get("access_token", "")


def _png(path: str) -> str:
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode()


def main() -> None:
    token = _login()
    if not token:
        raise RuntimeError("login failed")

    with open(os.path.join(_ROOT, "docs", "report_m29056.md"), encoding="utf-8") as fh:
        md = fh.read()

    report = {
        "title": "TP-LOCKIN-SDOF 独立复核 R1（m29056）：PASS 确认——重跑+独立复算+造假检查三路全过，max rel_err 1.5e-5",
        "summary": "独立复核官不信任上轮 m28996 报告：接力后按 repro_cmd 重跑（got 与上轮逐位一致），"
                   "独立复算闭式解 M(r)=1/sqrt((1-r^2)^2+(2 zeta r)^2) 三参考点（M(1)=10 精确、"
                   "M(0.5)=1.33038、M(2.0)=0.33260，max rel_error=1.49e-05 <<2%），"
                   "参考值出处经 Clough & Penzien 闭式+仓内文档+既有测试三重核验，"
                   "git diff origin/main...HEAD 仅 7 文件新增无篡改（未改实现/参考值/容差/测试，无硬编码 got）。"
                   "verdict=PASS，audit.json 落盘。",
        "scenario_key": "BENCH-TP-LOCKIN-SDOF",
        "mission_id": 29056,
        "tags": ["ice", "vibration", "lock-in", "SDOF", "magnification", "benchmark", "R1", "independent-audit"],
        "markdown": md,
        "figures": [
            {
                "name": "magnification_curve.png",
                "caption": "SDOF 放大因子 M(r) 随频率比 r 的闭式解曲线（zeta=0.05），"
                           "三个参考点 r=0.5/1.0/2.0 以红点标注；r=1 处共振峰 M=10，"
                           "r>1 快速衰减至 M≈0.33（r=2）。",
                "png_base64": _png(os.path.join(_ROOT, "artifacts", "TP-LOCKIN-SDOF", "magnification_curve.png")),
            }
        ],
    }

    req = urllib.request.Request(
        f"{_API}/tensor/reports",
        data=json.dumps(report).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read())
    print("Report submitted:", json.dumps(body, indent=2)[:600])


if __name__ == "__main__":
    main()
