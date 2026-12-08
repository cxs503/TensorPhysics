#!/usr/bin/env python3
"""Post the m30900 independent-review report to the platform."""
import base64
import json
import os
import subprocess
import urllib.request

# load credentials from agent.env (not inline)
env = {}
with open("/root/tp-agent/agent.env", encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if line and "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k] = v

BASE = env.get("TENSOR_API_BASE", "http://127.0.0.1:8010/api/v1").rstrip("/")
USER = env["TENSOR_AGENT_USER"]
PASS = env["TENSOR_AGENT_PASS"]

# login
req = urllib.request.Request(
    f"{BASE}/auth/login",
    data=json.dumps({"username": USER, "password": PASS}).encode(),
    headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=30) as r:
    tok = json.loads(r.read().decode())["access_token"]

HERE = "/root/tp-agent/work/m30900/benchmarks/TP-ICE-HEAT-2D"

def b64(path):
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode()

figs = [
    {"name": "fig_temperature_field.png",
     "caption": "FEM Q4 (32x32) steady temperature field on the unit square, T=1 on top edge, T=0 on other three; centre value 0.250357.",
     "png_base64": b64(f"{HERE}/fig_temperature_field.png")},
    {"name": "fig_convergence.png",
     "caption": "Mesh convergence: FEM centre temperature vs analytic reference 0.25; rel_error 2.39e-02 (N=8) -> 1.43e-03 (N=32) -> 3.56e-04 (N=64), O(h^2).",
     "png_base64": b64(f"{HERE}/fig_convergence.png")},
    {"name": "fig_profile.png",
     "caption": "Centre-line temperature profiles (x=L/2 and y=L/2): FEM Q4 vs analytic Fourier series.",
     "png_base64": b64(f"{HERE}/fig_profile.png")},
]

markdown = """## 独立复核 R1 · BENCH-TP-ICE-HEAT-2D（m30900 复核 m30870）

### ① 案例与参考出处
2-D 稳态导热：单位正方形 [0,1]×[0,1]，顶边 T=1、其余三边 T=0，k=1 W/(m·K)，无内热源。FEM（Q4 双线性，32×32）中心温度 vs Carslaw & Jaeger (1959) Ch.2 Fourier 级数闭式解。
**参考值核验**：设计规格 ref=0.2495 是誊写错误——其自带 locator 公式的 4 项部分和 (n=1,3,5,7) 经独立复算为 **0.249999900939**（非 0.2495），级数收敛值恰为 **0.25**（nmax=21 即达机器精度）；且由正方形 4 重旋转对称严格推出 T_center=1/4。负面知识台账 (id 4426) 独立记录同一结论。设计值 vs 验证值相对差 2.0e-3，远低于 2% 容差，**两种参考下判定不变**。

### ② 方法与实现
- 求解器：`tensorphysics.thermo_mechanical.heat.q4_steady_conduction`（Q4 双线性等参、2×2 Gauss、强节点 Dirichlet、稠密装配+稠密 LU），复用未重造。
- 参考：run.py 运行时由 Fourier 级数重推导（稳定指数形式，非手抄），并交叉验证 5 条独立路线（级数 / 5 点 FD+Richardson / 独立稀疏 LU / 蒙特卡洛随机游走 / 旋转对称恒等式）。
- 复核流程：`git merge --no-edit agent/m30870`（fast-forward）→ 按 repro_cmd 重跑 → 独立复算 got/rel_error → 独立核参考值 → 查造假（git diff main...HEAD）→ 写 audit.json。
- 计算递交：本机 N=32 稠密解 6.8s（numpy 2.4.6），全流程 >120s 本地超时，经计算门递交 **cj8986**（节点 n330，numpy 2.0.1，rc=0，wall=24.1s）。

### ③ 计算结果（数字表）
| 量 | 值 |
|---|---|
| FEM T_center (N=32) | **0.2503570707720604** |
| 参考（验证值） | 0.25（=1/4，精确） |
| 参考（设计值） | 0.2495（誊写错误） |
| rel_error vs 验证值 | **1.428e-03**（<2% ✓） |
| rel_error vs 设计值 | 3.435e-03（<2% ✓） |
| 收敛：N=8/16/32/48/64 | 2.39e-02 / 5.76e-03 / 1.43e-03 / 6.34e-04 / 3.56e-04（O(h²)） |
| 复核重跑（cj8986） | 与 m30870 报告**逐位一致**（got/rel_error/verdict） |

### ④ 结果图
场量云图（fig_temperature_field.png）+ 网格收敛曲线（fig_convergence.png）+ 中心线剖面与解析解对比（fig_profile.png），见附图。

### ⑤ 注意点与局限
- 角点不连续 Dirichlet 处理（hot/cold/mid）使离散中心值差 7.14e-04（N=32），但三种变体均以 O(h²) 收敛到 1/4，连续解不受影响。
- 稠密装配 O(N⁶)/O(N⁴)：N≥128 不实用（生态摩擦，已记录，本单不修）。
- 本机与集群节点 BLAS 差异致单次解耗时差 ~12×，故全流程走计算门。

### ⑥ 误差判定
关键量 T_center：FEM 0.2503570707720604 vs 参考 0.25，rel_error=**1.428e-03（0.14%）**，显式回答：**<3% ✓（且 <2% 容差）**。vs 设计参考 0.2495 亦为 3.435e-03（0.34%）<2% ✓。**结论：m30870 的 PASS 判定经独立复核真实成立，无造假迹象。**
"""

report = {
    "title": "独立复核 R1 · BENCH-TP-ICE-HEAT-2D：FEM 中心温度 vs Fourier 闭式解 PASS 成立（m30900 复核 m30870）",
    "summary": "独立复核确认 m30870 的 PASS 结论真实成立：重跑 repro_cmd（cj8986）逐位复现 got=0.2503570707720604、rel_error=1.428e-03；参考值 0.25 经级数/旋转对称/负面台账三路独立核验（设计值 0.2495 为誊写错误，判定不变）；git diff 无造假。",
    "scenario_key": "BENCH-TP-ICE-HEAT-2D",
    "mission_id": 30900,
    "tags": ["benchmark", "independent-review", "R1", "TensorPhysics", "heat-conduction", "FEM", "Fourier"],
    "markdown": markdown,
    "figures": figs,
}

with open("/tmp/report_m30900.json", "w", encoding="utf-8") as fh:
    json.dump(report, fh)

req = urllib.request.Request(
    f"{BASE}/tensor/reports",
    data=json.dumps(report).encode(),
    headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
    method="POST")
with urllib.request.urlopen(req, timeout=60) as r:
    resp = json.loads(r.read().decode())
print("REPORT_POSTED:", json.dumps(resp)[:300])
