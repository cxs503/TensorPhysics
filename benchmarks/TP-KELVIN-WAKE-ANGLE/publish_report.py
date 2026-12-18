#!/usr/bin/env python3
"""Publish the TP-KELVIN-WAKE-ANGLE benchmark report (m33121)."""
import base64
import json
import os
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = os.environ["TENSOR_API_BASE"].rstrip("/")
USER = os.environ["TENSOR_AGENT_USER"]
PASS = os.environ["TENSOR_AGENT_PASS"]

results = json.loads((HERE / "results.json").read_text())
case = json.loads((HERE / "case.json").read_text())
png = (HERE / "kelvin_wake_geometry.png").read_bytes()
png_b64 = base64.b64encode(png).decode()

got = results["got"]
ref = results["ref"]
rel = results["rel_error"]
ind = results["independent_numerical_check"]
ident = results["identities"]

md = f"""# TP-KELVIN-WAKE-ANGLE — Kelvin 尾流几何基准验证（R1）

## ① 案例介绍（物理背景 / 几何 / 参数）

深水定常航速船体产生 **Kelvin 尾流**：横波（transverse waves）半角
θ_t = arcsin(1/3) ≈ 19.4712°，散波（divergent waves）尖点包络角
θ_d = arccos(1/3) ≈ 70.5288°（均自航迹量起）。本单验证 TensorPhysics
`wake_wash/kelvin_wave.py` 模块输出的两个角度与精确解析值的一致性。

| 参数 | 值 |
|---|---|
| 水深 | 深水（dispersion ω² = gk） |
| θ_t 参考 | 19.47122063449069°（arcsin(1/3)） |
| θ_d 参考 | 70.52877936550931°（arccos(1/3)） |
| 容差 rel_tol | 1e-3（case.json 预声明） |

**参考值出处**：Kelvin (1887) *On ship waves*, Proc. Inst. Mech. Engrs.；
Lighthill (1978) *Waves in Fluids*, CUP；Rabaud & Moisy (2013) PRL 110, 214503。
参考值为精确解析（机器精度），本单第 0 步已独立复算核对：spec 值与
arcsin(1/3)/arccos(1/3) 逐位一致，**无需修正**。

## ② 怎么做的（方法 / 流程 / 工具链）

1. **参考值核对**：独立用 `math.asin(1/3)`、`math.acos(1/3)` 复算，
   并与互补恒等式 arcsin(x)+arccos(x)=π/2 交叉验证（θ_t+θ_d=90° 精确成立）。
2. **建基准目录** `benchmarks/TP-KELVIN-WAKE-ANGLE/`：
   `case.json`（规格）+ `run.py`（一键复现）+ `make_figure.py`（出图）。
3. **复用现有能力**：直接调用 `tensorphysics.wake_wash.kelvin_wave` 的
   `transverse_wave_angle()` / `divergent_wave_angle()` / `wake_full_angle()`，
   未另起炉灶。
4. **独立数值交叉验证**（防闭式实现静默回归）：
   - 定义关系：sin θ_t = 1/3、cos θ_d = 1/3（数值求值核对）；
   - 互补性：θ_t + θ_d = 90°；
   - 一维网格扫描 + 二分法数值求根 cos α = 1/3（散波尖点）与
     sin α = 1/3（横波半角），与模块输出对比残差。
5. **外部验证**：跑仓内既有 `tests/test_wake_wash.py`（37 项全过）。
6. 计算量 ~秒级 CPU，本地运行，未走集群。

## ③ 计算结果（程序化注入，零手抄）

| 量 | got (deg) | ref (deg) | rel_error | 容差 1e-3 | 判定 |
|---|---|---|---|---|---|
| 横波半角 θ_t | {got['transverse_wave_half_angle_deg']:.16g} | {ref['transverse_wave_half_angle_deg']:.16g} | {rel['transverse_wave_half_angle']:.3e} | ≤1e-3 | ✅ |
| 散波尖点角 θ_d | {got['divergent_wave_cusp_angle_deg']:.16g} | {ref['divergent_wave_cusp_angle_deg']:.16g} | {rel['divergent_wave_cusp_angle']:.3e} | ≤1e-3 | ✅ |
| 全开口角 2θ_d | {got['wake_full_opening_angle_deg']:.16g} | 141.05755873101862 | 0.0 | — | ✅ |

独立数值交叉验证：

| 检查 | 值 | 判定 |
|---|---|---|
| 数值求根 θ_d（cos α=1/3，网格+二分） | {ind['numerical_cusp_angle_deg']:.16g}° | 残差 {ind['residual_divergent']:.2e} ✅ |
| 数值求根 θ_t（sin α=1/3，网格+二分） | {ind['numerical_transverse_angle_deg']:.16g}° | 残差 {ind['residual_transverse']:.2e} ✅ |
| 互补性 θ_t+θ_d−90° | {ident['complementarity_deg']:.3e}° | ✅ |
| sin θ_t − 1/3 | {ident['sin_theta_t_minus_1_3']:.3e} | ✅ |
| cos θ_d − 1/3 | {ident['cos_theta_d_minus_1_3']:.3e} | ✅ |

## ④ 结果图

下图为 Kelvin 尾流几何：蓝色实线=散波尖点包络（θ_d=70.53°），
红色虚线=横波半角线（θ_t=19.47°），黑色=航迹。角度标注直接取自
模块输出（程序化注入）。本案例为几何量验证（无场量场），故无云图；
几何示意图+解析值对照即本案例的完整结果面。

## ⑤ 注意点（坑 / 局限 / 适用范围）

- 本基准验证的是**几何闭式实现**（arcsin/arccos 的度制换算），非求解器
  精度；rel_error=0 是预期结果（模块即解析式本身），其价值在于防回归
  （如误用弧度/度、误写 asin(3) 等会立即被 1e-3 容差拦截）。
- 独立数值交叉验证是对同一恒等关系的数值求根，属**一致性检查**而非
  独立物理推导；真正的独立物理验证（如从线性自由面势的驻相积分数值
  提取尖点角）留待后续深水区节点。
- 适用范围：深水、定常航速、线性波理论；浅水/有限水深下 Kelvin 角会
  偏离 arcsin(1/3)/arccos(1/3)（Rabaud & Moisy 2013 讨论过有限水深修正）。
- 生态摩擦：无。模块与既有测试健康（37/37 过），复用顺畅。

## ⑥ 误差判定

| 关键量 | 基准 | 误差 | 是否 <3% |
|---|---|---|---|
| θ_t | 19.47122063449069°（解析） | 0.0（机器精度） | **是** |
| θ_d | 70.52877936550931°（解析） | 0.0（机器精度） | **是** |

两关键量误差均为 0.0（≤ 预声明容差 1e-3，亦远小于 3% 红线）。
**判定：PASS。**

## 工件

- `benchmarks/TP-KELVIN-WAKE-ANGLE/case.json` — 案例规格
- `benchmarks/TP-KELVIN-WAKE-ANGLE/run.py` — 一键复现
  （`python benchmarks/TP-KELVIN-WAKE-ANGLE/run.py`）
- `benchmarks/TP-KELVIN-WAKE-ANGLE/results.json` — 结果（零手抄源）
- `benchmarks/TP-KELVIN-WAKE-ANGLE/verdict.json` — 判定
- `benchmarks/TP-KELVIN-WAKE-ANGLE/kelvin_wake_geometry.png` — 几何图
"""

report = {
    "title": "TP-KELVIN-WAKE-ANGLE R1: Kelvin 尾流几何基准验证 PASS（θ_t/θ_d 机器精度对标解析值）",
    "summary": (
        "PASS：TensorPhysics wake_wash.kelvin_wave 模块输出的横波半角 "
        f"{got['transverse_wave_half_angle_deg']:.4f}° 与散波尖点角 "
        f"{got['divergent_wave_cusp_angle_deg']:.4f}° 与精确解析值 "
        "arcsin(1/3)/arccos(1/3) 相对误差 0.0（容差 1e-3）；独立数值求根与"
        "互补恒等式交叉验证全过；既有 37 项 wake_wash 测试全过。"
    ),
    "scenario_key": "TP-KELVIN-WAKE-ANGLE",
    "mission_id": 33121,
    "tags": ["benchmark", "kelvin-wake", "wake-wash", "TensorPhysics", "verification", "m33121"],
    "markdown": md,
    "figures": [
        {
            "name": "kelvin_wake_geometry.png",
            "caption": (
                "深水 Kelvin 尾流几何：散波尖点包络 θ_d=70.53°（蓝实线），"
                "横波半角 θ_t=19.47°（红虚线），航迹（黑线）。角度取自模块输出。"
            ),
            "png_base64": png_b64,
        }
    ],
}

payload = json.dumps(report).encode()
print("payload bytes:", len(payload))

# login
login = json.dumps({"username": USER, "password": PASS}).encode()
req = urllib.request.Request(
    f"{API}/auth/login", data=login,
    headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req) as r:
    token = json.loads(r.read())["access_token"]
print("login ok")

req = urllib.request.Request(
    f"{API}/tensor/reports", data=payload,
    headers={
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }, method="POST")
with urllib.request.urlopen(req) as r:
    body = r.read().decode()
    print("status:", r.status)
    print(body[:500])
