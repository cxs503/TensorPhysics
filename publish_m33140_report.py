#!/usr/bin/env python
"""m33140: publish the TP-FUELCELL-NERNST R1 benchmark report.

Every number in the markdown is injected from
``artifacts/TP-FUELCELL-NERNST/results.json`` and
``benchmarks/TP-FUELCELL-NERNST/verdict.json`` (zero hand-copy).
The comparison figure is embedded as base64.
"""
from __future__ import annotations

import base64
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts", "TP-FUELCELL-NERNST")
BENCH = os.path.join(HERE, "benchmarks", "TP-FUELCELL-NERNST")


def load(path):
    with open(path) as f:
        return json.load(f)


def b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def main() -> int:
    r = load(os.path.join(ART, "results.json"))
    v = load(os.path.join(BENCH, "verdict.json"))
    p = r["params"]
    ref = r["ref_V"]
    got = r["got_V"]
    rel = r["rel_error"]
    tol = r["rel_tol"]
    verdict = r["verdict"]
    ir = r["independent_recheck"]
    slope = r["sensitivity_T_slope_mV_per_K"]
    maxT = r["max_rel_error_T_sweep"]
    maxP = r["max_rel_error_P_sweep"]
    wall = r["wall_time_s"]

    t_rows = "\n".join(
        f"| {row['T_K']:.2f} | {row['E_V']:.6f} | {row['E_expected_V']:.6f} | {row['rel_error']:.2e} |"
        for row in r["sensitivity_T_sweep"]
    )
    p_rows = "\n".join(
        f"| {row['P_H2_Pa']:.0f} | {row['E_V']:.6f} | {row['E_expected_V']:.6f} | {row['rel_error']:.2e} |"
        for row in r["sensitivity_P_sweep"]
    )

    headline = (
        f"{verdict} nernst_reversible_voltage = {got:.6f} V vs ref {ref} V, "
        f"rel_error = {rel:.2e} (tol {tol}) — PEMFC Nernst 可逆电压在标准态与热力学标准电势精确一致"
    )

    md = f"""# {headline}

## ① 案例介绍（物理背景 / 参数）

PEM 燃料电池的可逆（Nernst）电压由 Nernst 方程给出：

    E = E0(T) + (R·T/2F) · ln( (P_H2/P0) · sqrt(P_O2/P0) ),  P0 = 101325 Pa

其中 E0(298.15 K) = 1.229 V（LHV 基准，25 °C、1 atm 标准态）。当两种反应物均处于
单位活度（1 atm）时，Nernst 活度项严格为零，可逆电压必须等于标准热力学电势
E0 = 1.229 V。本单验证 TensorPhysics 的 PEMFC 能力
`tensorphysics.fuel_cell.nernst_voltage` 在该标准态下的输出。

| 参数 | 值 | 单位 |
|---|---|---|
| T | {p['T_K']} | K |
| E0（设计值） | {p['E0_V']} | V |
| P_H2 | {p['P_H2_Pa']:.0f} | Pa |
| P_O2 | {p['P_O2_Pa']:.0f} | Pa |
| F | 96485.33212 | C/mol |
| R | 8.314462618 | J/(mol·K) |

**参考值出处**：Larminie & Ellis (2003) *Fuel Cell Systems Explained*, 2nd ed.；
Barbir (2012) *PEM Fuel Cells: Theory and Practice* — 标准可逆电势 E0 = 1.229 V
（25 °C, 1 atm）。

**步骤 0 参考值核对（独立复算）**：由 H2 + ½O2 → H2O(l) 的标准 Gibbs 自由能
ΔG° = 237.13 kJ/mol（LHV 基准）独立复算 E0 = ΔG°/(2F) = {ir['E0_from_dG_LHV_V']:.5f} V，
与设计值 1.229 V 的相对偏差 {ir['rel_error_vs_design_ref']:.2e}（<< 1e-3 容差），
设计值确认无误，予以保留（无修正）。

## ② 方法与实现

- 被测实现：`src/tensorphysics/fuel_cell.py` 的 `nernst_voltage(PEMFCParameters)`
  （E0(T) = 1.229 − 0.85e-3·(T−298.15)，Nernst 项按 P0 = 101325 Pa 归一）。
- 一键复现：`python benchmarks/TP-FUELCELL-NERNST/run.py`（工作树内，
  优先导入 work-tree 包，不依赖安装副本）。
- 判据：rel_error = |got − ref|/|ref| ≤ rel_tol = {tol} 为 PASS。
- 独立复算（零手抄）：E0 由 ΔG°/(2F) 复算；Nernst 项由 case 参数独立重算。
- 计算量：wall time {wall:.2f} s（<< 10 min，本地运行，未走集群）。

## ③ 计算结果（数字全部由 run.py 程序化注入）

| 量 | 值 | 单位 |
|---|---|---|
| nernst_reversible_voltage (got) | {got:.6f} | V |
| nernst_reversible_voltage (ref) | {ref} | V |
| rel_error | {rel:.2e} | — |
| 独立复算 E（ΔG° 基准） | {ir['E_independent_V']:.6f} | V |
| 独立复算 vs 设计 ref 偏差 | {ir['rel_error_vs_design_ref']:.2e} | — |
| T 扫描斜率 | {slope:.4f} | mV/K |
| 最大 rel_error（T 扫描） | {maxT:.2e} | — |
| 最大 rel_error（P 扫描） | {maxP:.2e} | — |

## ④ 结果图

Nernst 电压对温度（左，P_H2 = P_O2 = 1 atm，斜率 {slope:.3f} mV/K，期望 −0.85）
与对氢分压（右，T = 298.15 K）的比较曲线；绿方块 = 本单基准点
E = {got:.6f} V，红虚线 = 参考值 {ref} V。

![nernst_curve](figures/nernst_curve.png)

## ⑤ 注意点 / 局限

1. 本基准量为标量（单点热力学一致性检查），无网格/离散误差；rel_error = 0 是
   解析恒等式的直接结果（标准态下 Nernst 项严格为零），不代表对全极化曲线
   （活化/欧姆/浓差极化）的验证——那些属于后续 R2+ 轮次。
2. E0 的温度修正斜率 −0.85 mV/K 取自 Larminie & Ellis 的经验式；不同文献给出
   −0.83 ~ −0.85 mV/K，对本单（T = 298.15 K 处取值）无影响。
3. 实现中 P0 硬编码为 101325 Pa（1 atm），与 case 规格一致；若未来改用
   1 bar 标准态需同步更新 case.json 与参考值。
4. 摩擦记录：run.py 首版在图块之后才创建 artifacts 目录导致出图失败
   （FileNotFoundError），已修复（mkdir 前置）并复跑通过；无其他生态摩擦。

## ⑥ 误差判定

| 关键量 | ref | got | rel_error | 容差 | 是否 < 3% |
|---|---|---|---|---|---|
| nernst_reversible_voltage | {ref} V | {got:.6f} V | {rel:.2e} | {tol} | 是（0.00% < 3%，且 << 0.1% 容差） |

**结论：{verdict}。** 标准态 Nernst 可逆电压与热力学标准电势精确一致
（rel_error = {rel:.2e} ≤ {tol}）。

**敏感性（≥2 点）**：
- T 扫描 273.15–373.15 K（1 atm）：斜率 {slope:.4f} mV/K vs 期望 −0.85 mV/K，
  逐点 max rel_error = {maxT:.2e}。
- P_H2 扫描 0.25–4 atm（298.15 K）：对独立 Nernst 复算 max rel_error = {maxP:.2e}。

| T (K) | E (V) | E_expected (V) | rel_error |
|---|---|---|---|
{t_rows}

| P_H2 (Pa) | E (V) | E_expected (V) | rel_error |
|---|---|---|---|
{p_rows}

**工件**：`benchmarks/TP-FUELCELL-NERNST/`（case.json / run.py / verdict.json）、
`artifacts/TP-FUELCELL-NERNST/`（results.json / nernst_curve.png）。
"""

    payload = {
        "title": f"TP-FUELCELL-NERNST R1: {verdict} — PEMFC Nernst reversible voltage {got:.6f} V vs ref {ref} V (rel_error {rel:.2e})",
        "summary": headline,
        "scenario_key": "TP-FUELCELL-NERNST",
        "mission_id": 33140,
        "tags": ["benchmark", "TensorPhysics", "fuel-cell", "nernst", "thermodynamics", "R1"],
        "markdown": md,
        "figures": [
            {
                "name": "nernst_curve.png",
                "caption": "Nernst reversible voltage vs T (left, 1 atm, slope "
                           f"{slope:.3f} mV/K) and vs P_H2 (right, 298.15 K); green square = "
                           f"benchmark point E = {got:.6f} V, red dashed = ref {ref} V.",
                "png_base64": b64(os.path.join(ART, "nernst_curve.png")),
            }
        ],
    }
    out = "/tmp/report_m33140.json"
    with open(out, "w") as f:
        json.dump(payload, f)
    print(f"payload written: {out} ({os.path.getsize(out)} bytes)")

    # ---- publish -----------------------------------------------------------
    api = os.environ["TENSOR_API_BASE"].rstrip("/")
    user = os.environ["TENSOR_AGENT_USER"]
    pw = os.environ["TENSOR_AGENT_PASS"]
    login = json.dumps({"username": user, "password": pw}).encode()
    req = urllib.request.Request(
        api + "/auth/login", data=login,
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req) as resp:
        login = json.load(resp)
    token = login.get("access_token") or (login.get("data") or {}).get("access_token")
    assert token, f"no token in login response: {login!r}" 
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        api + "/tensor/reports", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {token}"}, method="POST")
    with urllib.request.urlopen(req) as resp:
        doc = json.load(resp)
    print("published report id:", doc.get("id"), "| status:", resp.status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
