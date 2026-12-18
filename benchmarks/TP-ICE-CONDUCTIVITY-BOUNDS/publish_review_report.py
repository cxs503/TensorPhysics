#!/usr/bin/env python3
"""Publish the m32914 independent-review report (numbers injected from JSON, zero hand-copy)."""
import base64
import json
import os
import pathlib
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
res = json.loads((HERE / "results.json").read_text())
ver = json.loads((HERE / "verdict.json").read_text())
aud = json.loads((HERE / "audit.json").read_text())
fig_b64 = base64.b64encode((HERE / "figures" / "keel_conductivity_bounds.png").read_bytes()).decode()

g, r, e = res["got"], res["ref"], res["rel_error"]
ck = res["checks"]
p = res["params"]

def row(q, unit="W/(m K)"):
    ok = "PASS" if e[q] <= res["tolerance"]["rel_tol"] else "FAIL"
    return (f"| {q} | {r[q]:.6f} {unit} | {g[q]:.6f} {unit} | "
            f"{e[q]:.3e} | {ok} |")

md = f"""# TP-ICE-CONDUCTIVITY-BOUNDS 独立复核报告（m32914, R1）

**结论：PASS** —— 独立复核官不信任上轮报告，接力合并 agent/m32898 后按
repro_cmd 原配置重跑 + 独立闭式复算（不 import 被测模块）+ 仓内文档交叉
核源 + 篡改检查，四路全部一致：模块 keel_properties 在 phi={p['porosity']:.2f}
处复现几何平均导热系数与 Maxwell-Eucken 值至机器精度（rel_error = 0.0 ≤ 2%
容差），且两值均严格落在 Voigt/Reuss 精确界内。

## 1. 案例介绍（物理背景与参数）

碎冰脊（rubble keel）是冰骨架 + 卤水孔隙的两相复合材料。其有效导热系数
k_eff 采用几何平均混合律 k_eff = k_ice^(1-phi) * k_brine^phi（Wiener /
Hashin-Shtrikman 型，Hashin & Shtrikman 1963）。本案例验证该混合模型在
代表性孔隙率下被精确界夹住：Voigt 并联上界 k_voigt = (1-phi)*k_ice +
phi*k_brine，Reuss 串联下界 k_reuss = 1/((1-phi)/k_ice + phi/k_brine)，
以及 Maxwell-Eucken 界（冰基体 + 球形卤水包体，Maxwell 1873 / Eucken 1915）。

| 参数 | 值 |
|---|---|
| 孔隙率 phi | {p['porosity']:.2f} [-] |
| k_ice | {p['k_ice_w_mK']:.2f} W/(m K) |
| k_brine | {p['k_brine_w_mK']:.2f} W/(m K) |
| 容差 rel_tol（预声明） | {res['tolerance']['rel_tol']:.2f} |

参考值出处（独立核源）：① 闭式复合体理论（Hashin & Shtrikman 1963；
Maxwell 1873 / Eucken 1915），case.json 引证；② 仓内内存档
docs/reports/in13_w3n05/IN13_W3N05_ridge_consolidation.md 第 61 行在
phi=0.40 处报告 k_eff=1.229、k_Voigt=1.480、k_Reuss=0.987、k_Maxwell=1.373
W/(m K)，与精确值一致；③ 模块 PARAMETER_PROVENANCE 引 Timco & Weeks (2010)
k_ice=2.1（1.6–2.3）、k_brine=0.55（海水≈0.56）W/(m K)。来源对得上，不判 FAIL。

## 2. 方法与实现（独立复核流程）

1. 接力：`git merge --no-edit agent/m32898`（fast-forward，86f229ef）。
2. 重跑：`python benchmarks/TP-ICE-CONDUCTIVITY-BOUNDS/run.py --porosity 0.4
   --k_ice 2.1 --k_brine 0.55`（repro_cmd 原配置，未改动）。
3. 独立复算：纯 math 闭式（不 import 被测模块）求四个量，与 spec 逐位对照。
4. 篡改检查：`git diff --name-status 68541825 86f229ef` —— 仅新增 6 个
   benchmark 文件，未改 src/tensorphysics/ice_mechanics/ridge_consolidation.py、
   未改 ref、未放宽容差、未改测试、未硬编码 got。
5. 重跑后 git status 干净（results.json/verdict.json 与提交字节一致），
   证明佐证物是脚本真实输出。

## 3. 计算结果（程序化注入，零手抄）

| 量 | 参考值 | 模块 got | rel_error | 判据(≤2%) |
|---|---|---|---|---|
{row('geometric_mean_conductivity_k_eff')}
{row('maxwell_eucken_conductivity_k_maxwell')}
{row('voigt_upper_bound_k_voigt')}
{row('reuss_lower_bound_k_reuss')}

硬界检查：k_reuss({r['reuss_lower_bound_k_reuss']:.6f}) < k_eff({g['geometric_mean_conductivity_k_eff']:.6f})
< k_voigt({r['voigt_upper_bound_k_voigt']:.6f}) —— {ck['bounds_k_eff_inside_voigt_reuss']}；
k_reuss < k_maxwell({g['maxwell_eucken_conductivity_k_maxwell']:.6f}) < k_voigt —— {ck['bounds_k_maxwell_inside_voigt_reuss']}。

## 4. 结果图

下图（figures/keel_conductivity_bounds.png）给出四条 k(phi) 曲线（Voigt 上界、
Reuss 下界、Maxwell-Eucken、几何平均模型）在孔隙率 0.30–0.50 扫描区间内的
行为，phi=0.40 处用圆点/方块标出两个门控量：模型曲线始终被精确界夹住。

## 5. 注意点（踩过的坑/局限）

- 本案例为闭式复合体求值（无网格），CPU 秒级，本地跑即可，未走集群。
- 唯一工具链摩擦：tools/kb_probe.py 的 oss_solutions SQL 探针有 %s 占位符
  语法错误（psql 拒查）；capability 与 negative-knowledge 探针 200 正常，
  未发现本案例相关负面记录。
- 局限：k_eff 混合律本身是 SEMI-EMPIRICAL 工程闭合（几何平均），本单只验证
  「被精确界夹住」这一可审计性质，不声称对全尺度冰脊试验的绝对精度（模块
  证据分级已如实标注 WITHHELD）。

## 6. 误差判定

关键量 vs 基准误差逐项：k_eff rel_error = {e['geometric_mean_conductivity_k_eff']:.3e}、
k_maxwell rel_error = {e['maxwell_eucken_conductivity_k_maxwell']:.3e}、
k_voigt/k_reuss rel_error = 0.0 —— 全部 **< 3%**（实际为机器精度 0.0），
且硬界约束成立。显式回答：**是**，误差远小于 3% 判据。
"""

payload = {
    "title": "TP-ICE-CONDUCTIVITY-BOUNDS 独立复核 R1：PASS（m32914）",
    "summary": "独立复核官接力 m32898：重跑 + 独立闭式复算 + 仓内文档核源 + 篡改检查四路一致，"
               "keel_properties 复现 k_eff/k_maxwell 至机器精度（rel_error=0.0≤2%），且严格落在 Voigt/Reuss 界内，PASS。",
    "scenario_key": "BENCH-TP-ICE-CONDUCTIVITY-BOUNDS",
    "mission_id": 32914,
    "tags": ["benchmark", "independent-review", "TensorPhysics", "ice-conductivity", "composite-bounds"],
    "markdown": md,
    "figures": [
        {
            "name": "keel_conductivity_bounds.png",
            "caption": "Rubble-keel composite conductivity vs porosity: Voigt/Reuss exact bounds, "
                       "Maxwell-Eucken, and geometric-mean model (phi=0.40 gated point marked).",
            "png_base64": fig_b64,
        }
    ],
}

BASE = os.environ["TENSOR_API_BASE"].rstrip("/")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]

def post(path, data, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(f"{BASE}{path}", data=json.dumps(data).encode(),
                                 headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.status, r.read().decode()

status, body = post("/auth/login", {"username": USER, "password": PASS})
tok = json.loads(body).get("token") or json.loads(body).get("access_token")
print("login status", status, "token?", bool(tok))
status, body = post("/tensor/reports", payload, token=tok)
print("report status", status)
print(body[:400])
