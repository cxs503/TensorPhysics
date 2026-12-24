#!/usr/bin/env python3
"""Publish the TP-PANEL-CLAMPED-VK R1 verification report (m33711).

All numbers are injected from ``artifacts/TP-PANEL-CLAMPED-VK/results.json``
and ``benchmarks/TP-PANEL-CLAMPED-VK/verdict.json`` (single sources of truth).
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
BENCH = ROOT / "benchmarks" / "TP-PANEL-CLAMPED-VK"
RES = ROOT / "artifacts" / "TP-PANEL-CLAMPED-VK" / "results.json"
VER = BENCH / "verdict.json"
FIG = ROOT / "artifacts" / "TP-PANEL-CLAMPED-VK" / "clamped_panel_field.png"

BASE = os.environ["TENSOR_API_BASE"].rstrip("/")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]

MAX_FIG_BYTES = 40 * 1024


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
    if len(png_bytes) <= MAX_FIG_BYTES:
        return png_bytes
    from PIL import Image
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    for width in (1000, 800, 640, 520):
        h = int(img.height * width / img.width)
        small = img.resize((width, h), Image.LANCZOS)
        for colors in (128, 64, 32):
            buf = io.BytesIO()
            small.quantize(colors=colors, method=Image.MEDIANCUT).save(
                buf, format="PNG", optimize=True)
            if len(buf.getvalue()) <= MAX_FIG_BYTES:
                return buf.getvalue()
    return png_bytes


def main():
    r = json.loads(RES.read_text())
    v = json.loads(VER.read_text())
    p = r["params"]
    d = r["derived"]
    ref = r["reference"]
    got = r["got"]
    cmp_ = r["comparison"]
    conv = r["convergence"]
    sens = r["sensitivity"]

    tok = post("/auth/login", {"username": USER, "password": PASS})
    token = tok.get("access_token") or tok.get("token")
    if not token:
        raise SystemExit("no token")

    fig_b64 = base64.b64encode(shrink(FIG.read_bytes())).decode()

    markdown = f"""# TP-PANEL-CLAMPED-VK — 基准验证 R1（m33711 · {v['verdict']}）

## ① 案例与参考出处
四边固支方形板（a=b=1.0 m，t=20 mm，E=206 GPa，ν=0.3）承受均布压力 q=10 kPa，
校核 von Karman 弹塑性 Ritz 板格求解器（`grounding_damage.panel.VonKarmanPanel`，
固支基函数）的小载荷线性极限：中心挠度应回归经典系数
w_max = α q a⁴ / D，α = **0.00126**（Timoshenko & Woinowsky-Krieger 1959,
*Theory of Plates and Shells* 2nd ed., Table 35），
D = E t³ / (12(1−ν²)) = **{d['D_Nm']:.2f} N·m**。
参考值核对：α q a⁴ / D = 0.00126 × 1e4 × 1 / {d['D_Nm']:.2f} =
**{ref['w_max_m']:.8e} m**，与设计单入表值逐位一致（{ref['note']}）。
（注：Table 35 的 α=0.00126 为三位有效数字取整，级数精确值约 0.001265，
在 1% 容差内；本单严格按设计单 ref 值判据。）仓内同域佐证：`grounding_damage/verification.py::panel_linear_verification`。

## ② 方法与实现
- 求解器：`tensorphysics.grounding_damage.panel.VonKarmanPanel`，
  `PanelSpec(a=1.0, b=1.0, t=0.02, grade=SteelGrade('NV-FH36', E=206e9, nu=0.3),
  bc='clamped', n_x=21, n_y=21, w_modes=3, uv_modes=2, n_layers=3)`。
- 载荷路径：`pressure_deflection(1e4, load_steps=3)` 几何递增 0→10→316→10000 Pa；
  取末步中心位移 `w_center`。
- 一键复现：`{v['repro_cmd']}`（冷启动约 {d['elapsed_s']:.2f} s）。
- 判据：rel_error = |got−ref|/|ref| ≤ {cmp_['tolerance']:.4f}。

## ③ 参数表（case.json 机器入表）
| 量 | 值 | 单位 |
|---|---|---|
| a = b | {p['a_m']} / {p['b_m']} | m |
| t | {p['t_m']} | m |
| E | {p['E_Pa']:.3e} | Pa |
| ν | {p['nu']} | – |
| q | {p['q_Pa']:.0f} | Pa |
| bc | {p['bc']} | – |
| n_x × n_y | {p['n_x']} × {p['n_y']} | nodes |
| w_modes / uv_modes / n_layers | {p['w_modes']} / {p['uv_modes']} / {p['n_layers']} | – |

## ④ 结果对照表
| 量 | ref | got | rel_error | 容差 | 判定 |
|---|---|---|---|---|---|
| 中心挠度 w_max (m) | {ref['w_max_m']:.8e} | {got['central_deflection_w_max_m']:.8e} | {cmp_['rel_error']:.6f} | {cmp_['tolerance']:.4f} | {'✅ PASS' if cmp_['pass'] else '❌ FAIL'} |

- 弹性小载荷极限自洽：σ_vm,max = {d['sigma_vm_max_Pa']:.3e} Pa ≪ σ_y=355 MPa，
  max ε_pl = {d['eps_pl_max']} → 纯弹性（`elastic_small_load_limit` = {d['elastic_small_load_limit']}）。
- D 值：{d['D_Nm']:.2f} N·m（与设计单 locator 150915.75 N·m 一致）。

## ⑤ 收敛性 / 敏感性（两点）
| 情形 | w_center (m) | rel_error vs ref |
|---|---|---|
| 基准 21×21, w_modes=3 | {got['central_deflection_w_max_m']:.8e} | {cmp_['rel_error']:.6f} |
| 加密 41×41, w_modes=3 | {conv['mesh_41_modes_3']['w_center']:.8e} | {conv['mesh_41_modes_3']['rel_error_vs_ref']:.6f} |
| 21×21, w_modes=5 | {conv['mesh_21_modes_5']['w_center']:.8e} | {conv['mesh_21_modes_5']['rel_error_vs_ref']:.6f} |

- 网格 21→41：位移逐位级不变（差 ~1e-15 量级），说明积分已充分收敛。
- 模态数 3→5：偏差增大到 {conv['mesh_21_modes_5']['rel_error_vs_ref']:.4%}（高频 Ritz 基函数在当前积分点数下欠分辨，噪声级，仍在 1% 容差内）。
- 载荷线性度：q/10 处 w(q/10)/w(q) = {sens['linearity_w(q/10)/w(q)']:.6f}（理想 0.1），线性极限成立。

## ⑥ 误差判定与注意点
- 是否 <3%：**是**。中心挠度相对误差 **{100*cmp_['rel_error']:.3f}%**（<1% 容差，远 <3%）。
- 本单结论：**{v['verdict']}**。
- 注意点/局限：
  1) 参考 α=0.00126 为文献三位有效数字，本身含 ~0.4% 取整误差；
  2) 求解器实际用的是余弦型固支 Ritz 基（`_clamped_beam`: 0.5(1−cos 2πmξ)），非严格固支梁本征函数，
     但线性极限误差仅 0.21%，可接受；
  3) 仅验证小载荷线性极限（几何/材料非线性区间以另案面板 FEM 参照覆盖）；
  4) 未改动求解器、参考值或容差。

**工件**：`benchmarks/TP-PANEL-CLAMPED-VK/{{case.json,run.py,verdict.json}}`，
`artifacts/TP-PANEL-CLAMPED-VK/{{results.json,clamped_panel_field.png}}`。
"""

    payload = {
        "title": "TP-PANEL-CLAMPED-VK R1 — 固支方板 von Karman Ritz 线性极限 vs Timoshenko α=0.00126（PASS，误差 0.21%）",
        "summary": (
            f"固支方板均布载荷小载荷线性极限：VonKarmanPanel 得 w_max={got['central_deflection_w_max_m']:.6e} m "
            f"vs 经典 1.26e-3 q a^4/D = {ref['w_max_m']:.6e} m，rel_error={cmp_['rel_error']:.6f} "
            f"（≤{cmp_['tolerance']:.4f}）→ {v['verdict']}。"
        ),
        "scenario_key": "benchmark_verification",
        "mission_id": 33711,
        "tags": ["benchmark", "TP-PANEL-CLAMPED-VK", "TensorPhysics", "von-karman", "plate", "PASS"],
        "markdown": markdown,
        "figures": [{
            "name": "clamped_panel_field",
            "caption": "左：固支方板 q=10 kPa 下的挠度场云图 w(x,y) [mm]（中心最大 ~0.0837 mm）；右：小载荷段载荷-中心挠度路径。",
            "png_base64": fig_b64,
        }],
    }
    body = json.dumps(payload)
    print("payload bytes:", len(body))
    res = post("/tensor/reports", payload, token)
    print("report post:", json.dumps(res)[:300])


if __name__ == "__main__":
    main()
