"""Login to the tensor API and submit the TP-HERTZ-CONTACT benchmark report."""
import base64
import json
import os
import urllib.request
import urllib.error

API = os.environ["TENSOR_API_BASE"].rstrip("/")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]


def login() -> str:
    req = urllib.request.Request(
        f"{API}/auth/login",
        data=json.dumps({"username": USER, "password": PASS}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode())
    return body["access_token"]


def post_report(token: str, payload: dict) -> None:
    req = urllib.request.Request(
        f"{API}/tensor/reports",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        print(f"Status: {resp.status}")
        print(resp.read().decode()[:300])


def main() -> None:
    token = login()
    fig_path = "/root/tp-agent/work/m29832/artifacts/TP-HERTZ-CONTACT/hertz_curve.png"
    with open(fig_path, "rb") as fh:
        fig_b64 = base64.b64encode(fh.read()).decode()

    markdown = """## TP-HERTZ-CONTACT — Hertz elastic sphere-on-half-space contact force vs exact closed form

**Mission** m29832 · **Round** 1 · **Verdict** PASS

### ① 案例介绍（物理背景 / 几何 / 参数表）
刚性球（R = 10 mm）压入冰状弹性半空间（E = 9 GPa, nu = 0.33），压入深度
delta = 15 um，验证弹性接触力对精确 Hertz 闭式解
P = (4/3) E* sqrt(R) delta^1.5（E* = E/(1-nu^2)）的复现。
参考值来自 Hertz (1882) / Johnson (1985) *Contact Mechanics* Sec. 4.2。

| 参数 | 值 |
|---|---|
| E | 9 GPa |
| nu | 0.33 |
| R | 10 mm |
| delta | 15 um |
| E* = E/(1-nu^2) | 1.0099876557064302e+10 Pa |
| 参考 P | 78.2333074085215 N |

### ② 方法与实现
- **主量（benchmark 判据）**：`tensorphysics.ice_indentation.analytics.hertz_force`
  （实现即闭式解，逐量对照）。
- **参考值独立复算**：从零重算闭式（同代数展开），recheck rel_error = 0。
- **次级交叉验证（上下文）**：TensorPhysics 罚接触 FEM 弹性压痕
  （`run_elastic_hertz_study`，1/4 块 10×10×6 mm，18×18×9 网格），
  报告其相对 Hertz 误差与网格收敛行为（AC3 门 15%，非本 benchmark 判据量）。

### ③ 计算结果（数字表，程序化注入）
| 量 | ref | got | rel_error | 判定 |
|---|---|---|---|---|
| hertz_contact_force [N] | 78.2333074085215 | 78.2333074085215 | 0.0 | ✅ ≤ 2% |

### ④ 结果图
见附图：左=解析 Hertz 力-位移曲线 + FEM 交叉点；右=FEM 网格收敛（9×9×4 → 22.97%，
12×12×6 → 16.99%，18×18×9 → 9.09%，单调下降）。

### ⑤ 注意点（坑 / 局限 / 适用范围）
- 本 benchmark 判据量为**解析** `hertz_contact_force`（ref 表定位到 analytics.py），
  故为机器精度 PASS。
- FEM 罚接触分支在 18×18×9 网格对 Hertz 误差 9.09%：在 AC3 15% 门内、但**不满足**
  本 benchmark 2% 门——这是接触斑分辨率/罚柔度已知限制，如实记录为生态摩擦，
  不参与判据（修求解器非本单）。
- 敏感性：P ∝ delta^1.5 精确成立（P(15)/P(5) = 5.196152422706632 = 3^1.5）；
  E* 随 nu 增大（nu=0.30→0.40 时 P 76.61→82.99 N）。

### ⑥ 误差判定
关键量 hertz_contact_force 相对误差 = 0.0（机器精度），**< 3%** 显式成立。
FEM 交叉量 9.09%（>3%，但属 AC3 15% 门内、非判据量，已如实声明）。
"""

    payload = {
        "title": "TP-HERTZ-CONTACT: Hertz sphere-on-half-space contact force vs exact closed form (PASS)",
        "summary": "Benchmark R1 (m29832): TensorPhysics ice_indentation.analytics.hertz_force "
                   "reproduces the exact Hertz contact force P=(4/3)E*sqrt(R)delta^1.5 "
                   "(E=9GPa, nu=0.33, R=10mm, delta=15um) to machine precision "
                   "(rel_error=0.0 << 2% tolerance) -> PASS. Secondary FEM cross-check "
                   "(penalty-contact, 18x18x9) gives 9.09% vs Hertz (within AC3 15% gate, "
                   "reported as context/ecosystem friction).",
        "scenario_key": "benchmark_hertz_contact",
        "mission_id": 29832,
        "tags": ["TensorPhysics", "benchmark", "hertz", "contact", "ice_indentation", "R1"],
        "markdown": markdown,
        "figures": [
            {
                "name": "hertz_curve.png",
                "caption": "TP-HERTZ-CONTACT: analytic Hertz force-displacement curve + FEM "
                           "cross-check points (left); FEM mesh convergence vs Hertz (right).",
                "png_base64": fig_b64,
            }
        ],
    }
    post_report(token, payload)


if __name__ == "__main__":
    main()
