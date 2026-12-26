"""Publish the A100-40G run-1 report (mission m35339).

Reads REPORT-run1.md and the three figures from the evidence directory;
every number in the markdown was injected from evidence JSON (zero
hand-copy). Figures are base64-embedded.
"""

import base64
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EV = ROOT / "evidence" / "a100-40g-run1"
BASE = os.environ["TENSOR_API_BASE"].rstrip("/")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]


def post(path, payload, token=None):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 **({"Authorization": f"Bearer {token}"} if token else {})},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def main():
    data = post("/auth/login", {"username": USER, "password": PASS})
    token = (data.get("access_token") or data.get("token")
             or (data.get("data") or {}).get("access_token"))
    if not token:
        raise SystemExit("LOGIN FAILED: " + json.dumps(data)[:300])
    md = (EV / "REPORT-run1.md").read_text()
    figures = []
    for name, caption in [
        ("fig1-displacement-field.png", "Case 0 位移幅值云图（z=0.5 中面，n=8，模式 04，CPU 复现）"),
        ("fig2-iterations.png", "迭代总数对照：本次 n330(loongarch64) 复现（柱）vs 冻结 CPU 记录（虚线）"),
        ("fig3-errors.png", "留出集误差（对数轴）与验收阈值 1e-7 对照"),
    ]:
        b64 = base64.b64encode((EV / "figures" / name).read_bytes()).decode()
        figures.append({"name": name, "caption": caption, "png_base64": b64})
        md = md.replace(f"![{caption}](figures/{name})", f"![{caption}]({name})")
    payload = {
        "title": "[A100-DEMO] A100-40G run 1：GPU 门禁阻塞（驱动卡死），阶段 0 CPU 复现完成",
        "summary": ("GPU 门禁失败（a100 节点 probe_stuck，gpus=0，需宿主机重启），"
                    "按退出条件 (a) 完成阶段 0：固定提交依赖检出（TensorFEM 三模块摘要核对一致）、"
                    "TensorBench 基准 PASS（残差 9.94e-10≤1e-8、修正误差 3.72e-10≤1e-7）、"
                    "测试 11/11、cpu_campaign 全量复现（集群节点 rc=0）。"
                    "冷 CG 迭代与冻结记录严格一致（2279/4521），暖启动路径 1–2 次微差"
                    "（torch 版本浮点差，最大 0.7%），全部误差远低于验收阈值。"
                    "本轮无任何 GPU 测量，headline=阻塞。"),
        "scenario_key": "A100DEMO-1",
        "mission_id": 35339,
        "tags": ["A100", "GPU", "FEM", "neural-operator", "blocked", "stage0"],
        "markdown": md,
        "figures": figures,
    }
    size_kb = len(json.dumps(payload).encode()) / 1024
    print(f"payload {size_kb:.0f} KB")
    out = post("/tensor/reports", payload, token)
    print(json.dumps(out, ensure_ascii=False)[:400])


if __name__ == "__main__":
    main()
