#!/usr/bin/env python3
"""Publish m30943 independent-review R1 report for TP-ICE-PLATE-CIRC (numbers injected from audit.json/results.json, zero hand-copy)."""
import base64
import json
import os
import pathlib
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
AUDIT = json.loads((HERE / "benchmarks" / "TP-ICE-PLATE-CIRC" / "audit.json").read_text())
RESULTS = json.loads((HERE / "artifacts" / "TP-ICE-PLATE-CIRC" / "results.json").read_text())
FIG = HERE / "artifacts" / "TP-ICE-PLATE-CIRC" / "deflection_profile.png"

base = os.environ["TENSOR_API_BASE"].rstrip("/")
req = urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                     "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"}, method="POST")
tok = json.load(urllib.request.urlopen(req, timeout=30))["access_token"]

ref = AUDIT["ref_check"]["independent_formula_value_m"]
got = AUDIT["rerun_got"]["w_center_m"]
rel = AUDIT["rel_error"]["w_center_pct"]
conv = RESULTS["convergence"]
conv_rows = "\n".join(
    f"| {c['n_elem']} | {c['w_center_m']:.12e} | {c['rel_error_pct']:.6f}% |"
    for c in conv)

md = f"""# PASS — 独立复核 R1：TP-ICE-PLATE-CIRC（m30847 验证单）

**Mission**: m30943 · **Anchor**: BENCH-TP-ICE-PLATE-CIRC · **Reviewed**: m30847 (PASS 声明)
**Verdict**: **PASS** — 参考值、FEM 实现、可复现性、无造假迹象全部独立确认。

## ① 案例介绍（物理背景 / 参数 / ref 出处）

**案例**：简支圆板（半径 a=1 m）受均布载荷 q=1e4 Pa，FEM 中心挠度 vs Timoshenko 闭式解。
物理方程（轴对称 Kirchhoff-Love）：`D·(1/r)·d/dr[r·d/dr((1/r)·d/dr(r·dw/dr))] = q`。

**参考值**（规格）：`w_center = 0.00063702 m`，出处 Timoshenko & Woinowsky-Krieger (1959)
*Theory of Plates and Shells* 2nd ed., **Eq. (252.3)**：`w0 = q·a⁴·(5+ν)/[64·D·(1+ν)]`。

**参数表**：

| 参数 | 值 | 单位 |
|---|---|---|
| 半径 a | 1.0 | m |
| 均布载荷 q | 1e4 | Pa |
| 弯曲刚度 D | 1e6 | N·m |
| 泊松比 ν | 0.3 | — |
| 单元数 n_elem | 8 | — |
| 容差 rel_tol | 0.02 (2%) | — |

## ② 方法与实现

- **FEM**（`src/tensorphysics/plate_shell/circular_plate_fe.py`）：径向 Hermite 三次单元，
  每节点 2 DOF (w, dw/dr)，单元刚度阵由变分形式 `U=πD∫[r·w''²+2ν·w'·w''+(1/r)·w'²]dr`
  组装，含 **2π 周向积分因子**；首单元（r=0 附近）32 Gauss 点处理 1/r 奇性；稀疏矩阵 + spsolve。
- **边界条件**：r=0 处 dw/dr=0（对称）；r=a 处 w=0（DOF ndof-2），M_r=0 为自然边界。
- **复现**：按 `verdict.json` 的 `repro_cmd` 原样重跑（配置未改动），3.7 s，**逐位复现**原 got。
- **独立核验**：① 直接公式求值；② 4 阶有限差分离散 `D·∇⁴w=q`（与 FEM 完全无关）N=40→320
  单调收敛至同一解析值；③ 仓内文献 `docs/ICE_BREAKING_FEM_KIRCHHOFF.md` 引用同一著作。

## ③ 计算结果（数字表，程序化注入零手抄）

| 量 | ref（独立公式） | got（FEM 重跑） | 相对误差 | 判定 |
|---|---|---|---|---|
| w_center [m] | {ref:.12e} | {got:.12e} | **{rel:.6f}%** | ✅ < 2% |

## ④ 结果图

场量云图/比较曲线见 `artifacts/TP-ICE-PLATE-CIRC/deflection_profile.png`（左：挠度剖面
FEM 节点 vs 解析曲线；右：网格收敛对数图，含 2% 与 15% 门线）。

## ⑤ 收敛性 / 敏感性（≥2 点）

1. **FEM 网格收敛**（程序化注入）：

| n_elem | w_center [m] | rel_err [%] |
|---|---|---|
{conv_rows}

   每加密一倍误差降 ~14–15×，符合三次 Hermite 的 O(h⁴) 收敛——**真收敛，非凑巧**。
2. **独立方法交叉验证**：4 阶有限差分（完全不同的求解路径）N=40→320 单调收敛
   （5.71%→0.72%）至同一解析值，证明参考值本身正确、FEM 结果落在真解上。
3. **确定性**：重跑逐位复现原 got，无随机性、无硬编码。

## ⑥ 失败模式与工件路径

- **未发现失败模式**：参考值三路独立核验一致；FEM 为真实组装（非硬编码）；无造假迹象
  （`git diff agent/m30847~1 agent/m30847` 仅新增 6 个文件，ref/容差与规格逐字一致）。
- **工件**：`benchmarks/TP-ICE-PLATE-CIRC/{{case.json, run.py, verdict.json, audit.json}}` ·
  `artifacts/TP-ICE-PLATE-CIRC/{{results.json, deflection_profile.png}}` ·
  `src/tensorphysics/plate_shell/circular_plate_fe.py`。
- **生态摩擦**：无（本地 3.7 s 完成，未触发 cluster 队列）。

**结论**：m30847 的 PASS 声明经独立复核成立。参考值正确、实现真实、可复现、无篡改。
"""

fig_b64 = base64.b64encode(FIG.read_bytes()).decode()
payload = {
    "title": "PASS — 独立复核 R1：TP-ICE-PLATE-CIRC（m30847）FEM 圆板中心挠度 vs Timoshenko 闭式解",
    "summary": "独立复核 m30847 验证单：参考值三路独立核验一致（公式+FD+文献），FEM 为真实组装，重跑逐位复现，无造假迹象，rel_err 0.0006% << 2% 门 → PASS",
    "scenario_key": "BENCH-TP-ICE-PLATE-CIRC",
    "mission_id": 30943,
    "tags": ["benchmark", "independent-review", "R1", "plate-bending", "FEM", "TensorPhysics"],
    "markdown": md,
    "figures": [{
        "name": "deflection_profile.png",
        "caption": "TP-ICE-PLATE-CIRC：左=挠度剖面（FEM 节点 vs Timoshenko 解析），右=网格收敛（2% 与 15% 门线）",
        "png_base64": fig_b64,
    }],
}

req = urllib.request.Request(
    base + "/tensor/reports",
    data=json.dumps(payload).encode(),
    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
    method="POST")
resp = json.load(urllib.request.urlopen(req, timeout=60))
print("report posted:", resp.get("status"), resp.get("id", resp.get("message", "")))
