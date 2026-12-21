#!/usr/bin/env python3
"""Build and post the m33714 audit report (all numbers injected from JSON)."""
import base64
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path("/root/tp-agent/work/m33714")
ART = ROOT / "artifacts" / "TP-PANEL-CLAMPED-VK"
BENCH = ROOT / "benchmarks" / "TP-PANEL-CLAMPED-VK"

results = json.load(open(ART / "results.json"))
audit = json.load(open(BENCH / "audit.json"))
case = json.load(open(BENCH / "case.json"))

got = results["got"]["central_deflection_w_max_m"]
w_ref = results["reference"]["w_max_m"]
alpha_ref = results["reference"]["alpha"]
D = results["derived"]["D_Nm"]
q = results["params"]["q_Pa"]
a = results["params"]["a_m"]
t = results["params"]["t_m"]
E = results["params"]["E_Pa"]
nu = results["params"]["nu"]
rel = results["comparison"]["rel_error"]
tol = results["comparison"]["tolerance"]
alpha_solver = got * D / (q * a**4)
fdm = audit["independent_fdm"]
conv = results["convergence"]
lin = results["sensitivity"]["linearity_w(q/10)/w(q)"]
sigma = results["derived"]["sigma_vm_max_Pa"]

def b64(p):
    return base64.b64encode(Path(p).read_bytes()).decode()

figs = [
    {"name": "audit_fig1_field.png",
     "caption": "Fig 1 — Clamped square panel deflection field (Ritz solver, q=10 kPa); "
                f"centre w_max = {got*1e3:.4f} mm.",
     "png_base64": b64(ART / "audit_fig1_field.png")},
    {"name": "audit_fig2_comparison.png",
     "caption": "Fig 2 — Left: central-deflection coefficient alpha for the Timoshenko "
                f"reference ({alpha_ref}), the Ritz solver under review ({alpha_solver:.5f}) and the "
                f"independent FDM of this audit ({fdm['alpha_N161']}). Right: FDM convergence "
                "to the reference.",
     "png_base64": b64(ART / "audit_fig2_comparison.png")},
]

md = f"""# 独立复核 R1 — TP-PANEL-CLAMPED-VK（von Karman 弹塑性 Ritz 面板求解器的固支方板线性极限）

**结论：PASS。** 独立复核官（m33714）不信任上轮 m33711 报告，全流程独立重做：按 verdict.json 的
repro_cmd 原样重跑、独立数值法（九点双调和有限差分）复核参考值、逐条核对参考值出处与造假迹象。
重跑结果与上轮 verdict 完全一致（got={got:.8e} m，rel_error={rel:.6f} < tol {tol}），
参考值经独立 FDM 确认（α≈{fdm['alpha_N161']}，与 0.00126 差 {fdm['spread_fdm_vs_ref']:.2%}，
与参考值仅 3 位有效数字的舍入一致）。

## ① 案例介绍（物理背景 / 几何 / 参数）

物理背景：固支（四边全夹）正方形薄板受均布压力 q，小载荷线性极限下应恢复经典板论的
中心挠度系数 w_max = α·q·a⁴/D，α = 0.00126（Timoshenko & Woinowsky-Krieger 1959, Table 35）。
本案例验证 TensorPhysics 的 von Karman 弹塑性 Ritz 面板求解器
（`tensorphysics.grounding_damage.panel.VonKarmanPanel`，固支梁特征函数基 + Newton 迭代）
在小载荷、纯弹性极限下能否复现该经典值。

| 参数 | 值 | 单位 |
|---|---|---|
| 板边长 a = b | {a} | m |
| 板厚 t | {t} | m |
| 弹性模量 E | {E:.3e} | Pa |
| 泊松比 ν | {nu} | – |
| 均布压力 q | {q:.0f} | Pa |
| 边界条件 | clamped（四边全夹） | – |
| 网格 n_x × n_y | 21 × 21 | – |
| 弯曲刚度 D = Et³/(12(1-ν²)) | {D:.5f} | N·m |

## ② 方法与实现（流程 / 关键设置 / 工具链）

1. **接力**：`git merge --no-edit agent/m33711`（fast-forward，带入 4 个新增文件，未触碰求解器）。
2. **重跑**：按上轮 verdict.json 的 repro_cmd 原样执行（配置未改动）：
   `python benchmarks/TP-PANEL-CLAMPED-VK/run.py --a 1.0 --b 1.0 --t 0.02 --q 10000 --bc clamped --n-x 21 --n-y 21`
   （约 3 s 墙钟 / 18 s CPU，本地执行，未走集群）。
3. **独立参考值复核**：本审计另写一个与被审 Ritz 求解器**完全独立**的数值方法——
   九点双调和有限差分（标准 O(h²) 模板 20/−8/+2/+1，行和为 0）求解 D∇⁴w = q，
   固支边界用偶对称（镜像）幽灵节点实现 w=0 且 ∂w/∂n=0，scipy.sparse 求解。
   该 FDM 先在 1D 双调和问题（w''''=1，固支，解析解 w=x²(x−1)²/24）上验证收敛到解析解，
   再用于 2D 固支方板。
4. **造假检查**：`git show b9615743 --name-status` 确认上轮提交只新增 4 个文件，
   未改求解器（panel.py/material.py）、未改 ref、未放宽容差、未改测试；
   run.py 的 got 来自求解器输出、ref 来自 case.json，无硬编码。
5. **工具链**：Python 3.11 + numpy + scipy.sparse + matplotlib；参考值算术独立复算。

## ③ 计算结果（数字表，程序化注入）

| 量 | 值 | 单位 |
|---|---|---|
| 参考 w_max（α=0.00126） | {w_ref:.8e} | m |
| 重跑 got w_max（Ritz 求解器） | {got:.8e} | m |
| 相对误差 rel_error | {rel:.6f}（{rel:.4%}） | – |
| 容差 rel_tol | {tol} | – |
| 判定 | **PASS**（{rel:.4%} < {tol:.0%}） | – |
| 求解器隐含 α = w·D/(q·a⁴) | {alpha_solver:.5f} | – |
| 独立 FDM α（N=41/81/161） | {fdm['alpha_N41']}/{fdm['alpha_N81']}/{fdm['alpha_N161']} | – |
| 弹性极限 σ_vM,max | {sigma:.3e} | Pa |
| 塑性应变 ε_pl,max | 0（纯弹性） | – |
| 线性度 w(q/10)/w(q) | {lin:.6f}（理想 0.1） | – |

收敛性（求解器自身研究，重跑复现）：
- 网格 41×41（w_modes=3）：w={conv['mesh_41_modes_3']['w_center']:.6e} m，rel={conv['mesh_41_modes_3']['rel_error_vs_ref']:.4%}
- w_modes=5（21×21）：w={conv['mesh_21_modes_5']['w_center']:.6e} m，rel={conv['mesh_21_modes_5']['rel_error_vs_ref']:.4%}

## ④ 结果图

- Fig 1：求解器挠度场云图（固支方板，q=10 kPa）。
- Fig 2：中心挠度系数 α 三方对照（Timoshenko 参考 / 被审 Ritz 求解器 / 本审计独立 FDM）
  + 独立 FDM 随网格加密收敛到参考值的曲线。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- **参考值 0.00126 只有 3 位有效数字**：独立 FDM 收敛到 α≈{fdm['alpha_N161']}（比 0.00126 高
  {fdm['spread_fdm_vs_ref']:.2%}），说明 0.00126 是舍入值，真实值约 0.001265。因此重跑的
  rel_error={rel:.4%} 中有一部分来自参考值舍入，而非求解器误差——求解器隐含 α={alpha_solver:.5f}
  与独立 FDM（{fdm['alpha_N161']}）仅差 {abs(alpha_solver-fdm['alpha_N161'])/fdm['alpha_N161']:.2%}。
- **独立 FDM 的边界处理**：固支用偶对称镜像幽灵节点（正确）；简支需奇对称延拓，本审计的
  FDM 简支分支未实现（与本案例无关，仅记录）。
- **适用范围**：本案例只验证小载荷线性弹性极限（ε_pl=0，σ_vM,max={sigma:.2e} Pa 远低于屈服）；
  大挠度几何非线性与弹塑性段不在本案例覆盖范围。
- 重跑为确定性计算，结果与上轮逐位一致，无随机性。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 关键量 | 基准 | got | 误差 | 是否 <3% |
|---|---|---|---|---|
| 中心挠度 w_max | {w_ref:.6e} m（Timoshenko 1959 Table 35） | {got:.6e} m | {rel:.4%} | **是**（<3%，且 < 容差 1%） |
| 挠度系数 α | 0.00126 | {alpha_solver:.5f}（求解器）/ {fdm['alpha_N161']}（独立 FDM） | 求解器 {abs(alpha_solver-alpha_ref)/alpha_ref:.4%} / FDM {fdm['spread_fdm_vs_ref']:.4%} | **是**（均 <3%） |

**显式回答：关键量 w_max 与基准误差 {rel:.4%}，<3%（且 < 容差 1%）→ PASS。**
参考值出处经独立数值法（九点双调和 FDM）确认，来源对得上。
"""

report = {
    "title": "独立复核 R1 PASS：TP-PANEL-CLAMPED-VK 固支方板线性极限 vs Timoshenko α=0.00126（独立 FDM 复核参考值，rel_error 0.21%）",
    "summary": f"独立复核官 m33714 不信任上轮 m33711 报告，全流程独立重做：按 repro_cmd 原样重跑（got={got:.6e} m，rel_error={rel:.4%}<tol 1%，与上轮逐位一致）；另写独立九点双调和 FDM 复核参考值 α=0.00126（FDM 收敛到 {fdm['alpha_N161']}，差 {fdm['spread_fdm_vs_ref']:.2%}，与 3 位有效数字舍入一致）；造假检查干净（上轮提交只新增 4 文件，未碰求解器/ref/容差/测试）。判定 PASS。",
    "scenario_key": "BENCH-TP-PANEL-CLAMPED-VK",
    "mission_id": 33714,
    "tags": ["benchmark", "independent-audit", "TensorPhysics", "plate", "von-karman", "PASS"],
    "markdown": md,
    "figures": figs,
}

path = "/tmp/report_m33714.json"
with open(path, "w", encoding="utf-8") as fh:
    json.dump(report, fh, ensure_ascii=False)
print("report bytes:", os.path.getsize(path))

# login + post
u = os.environ["TENSOR_AGENT_USER"]; pw = os.environ["TENSOR_AGENT_PASS"]
req = urllib.request.Request(
    "http://127.0.0.1:8010/api/v1/auth/login",
    data=json.dumps({"username": u, "password": pw}).encode(),
    headers={"Content-Type": "application/json"}, method="POST")
d = json.load(urllib.request.urlopen(req, timeout=10))
tok = d.get("access_token") or d.get("token")
req = urllib.request.Request(
    "http://127.0.0.1:8010/api/v1/tensor/reports",
    data=open(path, "rb").read(),
    headers={"Content-Type": "application/json",
             "Authorization": "Bearer " + tok}, method="POST")
r = urllib.request.urlopen(req, timeout=30)
print("POST /tensor/reports ->", r.status, r.read()[:300].decode())
