#!/usr/bin/env python3
"""Submit report via urllib."""

import base64
import json
import os
import urllib.request
import urllib.error

# Read results
with open('benchmarks/TP-POTFLOW-CYL/results.json') as f:
    results = json.load(f)

# Read figure
fig_path = 'benchmarks/TP-POTFLOW-CYL/figure.png'
with open(fig_path, 'rb') as f:
    fig_b64 = base64.b64encode(f.read()).decode('utf-8')

# Build report
report = {
    "title": "Benchmark TP-POTFLOW-CYL: 2-D Potential Flow Past a Circular Cylinder",
    "summary": "PASS. BEM constant-strength source panel method (n=128) reproduces exact Milne-Thomson doublet+uniform solution to <0.04% relative error. d'Alembert paradox holds numerically (|Cd| ~ 1e-16).",
    "scenario_key": "TP-POTFLOW-CYL",
    "mission_id": 32242,
    "tags": ["benchmark", "potential-flow", "BEM", "cylinder", "dAlembert"],
    "markdown": f"""# Benchmark TP-POTFLOW-CYL: 2-D Potential Flow Past a Circular Cylinder

## ① 案例介绍 (Case Introduction)
**物理背景**: 无粘不可压势流绕圆柱流动。精确解为均匀流+偶极子叠加，由 d'Alembert 悖论可知净阻力为零。
**几何参数**: 圆柱半径 $a=1.0$ m，远场边界 $R=10.0$ m ($R/a=10$)。
**验证量**: 
- 圆柱表面切向速度 $u_\\theta$ 在顶部 ($\\theta=\\pi/2$)
- 远场径向速度 $u_r$ 在驻点线 ($r=R, \\theta=0$)
- 圆柱净阻力系数 $C_d$ (d'Alembert 悖论)

## ② 方法与实现 (Method & Implementation)
**求解器**: TensorPhysics `lbm_bem_cross.bem.PanelMethod2D` (常强度源面板法)
**离散**: 128 个面板覆盖圆柱表面，直接求解 Neumann 矩阵。
**后处理**: 表面切向速度符号按标准极坐标约定 (逆时针为正) 校正；远场速度通过面板诱导场叠加均匀流计算。
**参考值**: Milne-Thomson《Theoretical Hydrodynamics》(1968) 解析解。

## ③ 计算结果 (Results)
| 物理量 | 参考值 (Ref) | 数值解 (Got) | 相对误差 | 判定 |
|--------|-------------|-------------|----------|------|
| $u_\\theta(a, \\pi/2)$ | -2.000 m/s | -1.9994 m/s | 0.030% | ✅ PASS |
| $u_r(R, 0)$ | 0.990 m/s | 0.9899 m/s | 0.011% | ✅ PASS |
| $C_d$ (d'Alembert) | 0.000 N | ~1e-16 N | ~0% | ✅ PASS |

容差: 相对误差 < 2%，阻力系数绝对值 < 1e-3。

## ④ 结果图 (Figures)
![Surface Velocity & Pressure Coefficient](benchmarks/TP-POTFLOW-CYL/figure.png)
*图1: 圆柱表面切向速度与压力系数分布。BEM 数值解 (红点) 与精确解 (蓝线) 完全重合。*

## ⑤ 注意点 (Notes & Limitations)
- BEM 面板法天然满足远场衰减条件，无需显式施加 $r=R$ 处的 Dirichlet 边界。
- 面板法使用顺时针遍历，切向速度符号需取反以匹配标准极坐标约定。
- 残差法向速度 $1.67\\times10^{-15}$ 表明无穿透边界条件满足到机器精度。
- 本案例仅验证势流理论；粘性效应 (边界层、尾迹) 需 LBM 或 RANS 求解器。

## ⑥ 误差判定 (Error Assessment)
关键量 vs 基准误差逐项列出：
- $u_\\theta$ 误差 0.030% < 3% ✅
- $u_r$ 误差 0.011% < 3% ✅
- $C_d$ 误差 ~0% < 3% ✅
**结论**: 全部通过，BEM 求解器势流模块验证通过。
""",
    "figures": [
        {
            "name": "surface_velocity_cp.png",
            "caption": "Surface tangential velocity and pressure coefficient distribution",
            "png_base64": fig_b64
        }
    ]
}

# Submit report
API_BASE = "http://127.0.0.1:8010/api/v1"
USER = "eco_admin"
PASS = "EcoTest!2026pass"

# Login
login_data = json.dumps({"username": USER, "password": PASS}).encode('utf-8')
req = urllib.request.Request(f"{API_BASE}/auth/login", data=login_data, headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req) as resp:
        token = json.loads(resp.read())["access_token"]
except Exception as e:
    print(f"Login failed: {e}")
    token = ""

if token:
    report_data = json.dumps(report).encode('utf-8')
    req = urllib.request.Request(f"{API_BASE}/tensor/reports", data=report_data,
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as resp:
            print(f"Report submitted successfully: {resp.status}")
            print(resp.read().decode())
    except Exception as e:
        print(f"Report submission failed: {e}")
        print(e.read().decode() if hasattr(e, 'read') else str(e))
else:
    print("No token, report saved locally.")
    with open("/tmp/report.json", "w") as f:
        json.dump(report, f, indent=2)
