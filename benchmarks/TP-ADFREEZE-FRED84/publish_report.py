#!/usr/bin/env python3
"""Publish the TP-ADFREEZE-FRED84 benchmark report (m28994)."""
import base64
import json
import os
import pathlib
import sys
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tensorphysics.ice import adfreeze_strength  # noqa: E402

HERE = ROOT / "benchmarks" / "TP-ADFREEZE-FRED84"
res = json.loads((HERE / "results.json").read_text())
ver = json.loads((HERE / "verdict.json").read_text())
rows = res["rows"]
sens = res["sens"] if "sens" in res else res["sensitivity"]
cal = res["calibration"]

# second figure: contact-time kinetics (saturation behaviour)
fig, ax = plt.subplots(figsize=(7.0, 4.4), dpi=140)
t_grid = np.logspace(0, 6, 200)
for t_c, col in ((-2.0, "tab:orange"), (-20.0, "tab:blue")):
    tau = [adfreeze_strength(t_c, t, 0.0, 0.0) for t in t_grid]
    ax.plot(t_grid, tau, color=col, lw=2, label=f"T = {t_c:.0f} degC")
ax.axvline(1.0e5, color="k", ls="--", lw=1)
ax.text(1.0e5, 0.05, " case contact time 1e5 s", fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("Contact time [s]")
ax.set_ylabel("Adfreeze shear strength [MPa]")
ax.set_title("Freeze-bond saturation kinetics (Stefan + distributed gap)")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize=9)
fig.tight_layout()
kin_path = HERE / "figures" / "adfreeze_kinetics.png"
fig.savefig(kin_path)
plt.close(fig)


def b64(p):
    return base64.b64encode(pathlib.Path(p).read_bytes()).decode()


fig1 = HERE / "figures" / "adfreeze_vs_frederking.png"

cmp_lines = []
for r in rows:
    mark = "PASS" if r["within_tol"] else "FAIL"
    cmp_lines.append(
        f"| {r['T_C']:.0f} | {r['ref_MPa']:.3f} | {r['got_MPa']:.4f} "
        f"| {r['rel_error']:.4f} ({100*r['rel_error']:.2f}%) | {mark} |"
    )
cmp_table = "\n".join(cmp_lines)

ct10 = sens["contact_time_1e+04s"]
ct100 = sens["contact_time_1e+05s"]
rough = sens["roughness_2.5um"]
d_ct = 100 * (ct10["T-2C"] / ct100["T-2C"] - 1.0)
d_rough = 100 * (rough["T-2C"] / ct100["T-2C"] - 1.0)

md = f"""# TP-ADFREEZE-FRED84 验证报告：冰-钢冻粘剪强度 vs Frederking (1984) 四温度数据

**结论：{ver['verdict']}** —— 四个温度点全部满足 rel_tol = 15%，最大相对误差
{100*res['max_rel_error']:.2f}%（-10 degC 点），且全部 < 3% 的仅 -2 degC 点
（{100*rows[0]['rel_error']:.2f}%），其余三点在 1.0%~3.3% 之间。

## 1. 案例介绍（物理背景与参数）

冻粘（adfreeze / freeze-bond）：船体或固定结构被困冰盖时，冰与钢面之间的水膜
冻结形成"冷接合"，其剪强度 tau_adfreeze 决定脱困（breakout）所需的拔出力。
本案例预测淡水冰在抛光钢面上、跨 Frederking 数字化温度范围（-2 ~ -20 degC）
的冻粘剪强度，并与 Frederking (1984) / Frederking & Barker (1979) 的
数字化中值数据逐点对照。

参考值出处：仓内文献转录表 src／tensorphysics／ice／references.py 的
FREDERKING_ADFREEZE（provenance = literature_transcription，exact = False，
即"数字化散带的中值"，band 为 +-0.05 ~ +-0.25 MPa）。本单第 0 步已逐点核对：
case.json 的 4 个参考值与仓内转录表完全一致（ref_consistent_with_repo = True），
无需修正。

| 参数 | 取值 | 说明 |
|---|---|---|
| T_C | -2, -5, -10, -20 | 冰/接合温度 [degC] |
| contact_time_s | 1.0e5 | 接触时间（约 27.8 h，接合已饱和） |
| salinity_gkg | 0.0 | 淡水冰 |
| roughness_um | 0.0 | 抛光钢面（Ra 趋于 0 极限） |
| gap_scale_m | 5.0e-3 m（模块默认） | 冰-钢间隙均值（船壳波浪尺度） |

## 2. 方法与实现

复用 TensorPhysics 既有能力 tensorphysics.ice.adfreeze，未新增任何物理：

    tau = tau_ref(dT) * eta_freeze(t, dT) * phi_rough(Ra) * phi_salt(T, S)

- tau_ref(dT) = tau_sat * dT / (dT + d_half)，饱和型闭式，
  tau_sat = {cal['TAU_SAT_MPA_module']} MPa、d_half = {cal['D_HALF_K_module']} K，
  由 Frederking 四温度数据最小二乘标定（本单复算：tau_sat =
  {cal['TAU_SAT_MPA_refit']:.4f}、d_half = {cal['D_HALF_K_refit']:.4f} K，
  rms 相对残差 {100*cal['rms_rel_error_refit']:.2f}%，复算值 5.830078 MPa 对 5.8301 MPa、76.15615 K 对 76.1562 K，偏差 < 0.01%）；
  上限 tau_ice_cap = {cal['tau_ice_cap_MPa']} MPa（接合不可能强于冰本身）。
- eta_freeze：Stefan 冻结厚度 h(t) = sqrt(2 k dT t / (rho L))，间隙按指数分布
  （均值 5 mm），冻结面积分数 1 - exp(-h/gap)。
- phi_rough = 1 + 0.8(1 - exp(-Ra/20um))，Ra = 0 时为 1。
- phi_salt = (1 - v_b)^3，S = 0 时为 1。

一键复现（仓库根目录）：

    python benchmarks/TP-ADFREEZE-FRED84/run.py --temps -2 -5 -10 -20 --contact-time 1e5 --salinity 0 --roughness 0

计算量约数秒 CPU（纯解析闭式 + 标定复算），本地运行，未占用集群。

## 3. 计算结果（程序化注入，零手抄）

| T [degC] | ref [MPa] | got [MPa] | rel_error | 判定 (tol 15%) |
|---|---|---|---|---|
{cmp_table}

-2 degC 点因子分解：tau_ref = {rows[0]['decomposition']['tau_reference_MPa']:.4f} MPa，
冻结面积分数 = {rows[0]['decomposition']['frozen_area_fraction']:.5f}（t = 1e5 s 已饱和），
粗糙度因子 = 1.0，盐度因子 = 1.0。

## 4. 结果图

图 1：模型温度曲线 vs Frederking 四温度参考点（标注 got/ref 与误差）。
图 2：冻粘饱和动力学（Stefan + 分布间隙），-2 degC 与 -20 degC 两条曲线，
竖线为案例接触时间 1e5 s。

说明：本案例为接合级本构 benchmark（无空间场量），故无场量云图；
以"模型曲线 vs 文献参考点"比较曲线 + 饱和动力学曲线替代，符合案例物理维度。

## 5. 注意点（坑 / 局限 / 适用范围）

1. 参考值是"数字化散带中值"（exact = False），-2 degC 点 band 达 +-0.05 MPa
   （约 +-33%），故 3% 量级的模型残差远小于数据自身不确定度，不构成超差风险。
2. 标定与验证共用同一组四温度数据（calibration-then-residual），本单证明的是
   "模型在标定范围内复现文献"，不是独立实验验证；外推（低于 -20 degC 或
   高于 0 degC 附近）需另行验证。
3. 敏感性（results.json sensitivity 节）：
   - 接触时间 1e4 s 相对 1e5 s：-2 degC 点强度低 {abs(d_ct):.1f}%
     （{ct10['T-2C']:.4f} vs {ct100['T-2C']:.4f} MPa），-20 degC 点几乎不变
     （{ct10['T-20C']:.4f} vs {ct100['T-20C']:.4f} MPa）——暖端受冻结动力学限制，
     冷端已饱和。
   - 粗糙度 Ra = 2.5 um（实船喷砂面）相对抛光面：-2 degC 点高 {d_rough:.1f}%
     （{rough['T-2C']:.4f} MPa），机械互锁放大；仍 < 15% 容差。
   - 间隙尺度 2 mm 相对默认 5 mm：-2 degC 点 {sens['gap_2mm_at_-2C']:.4f} MPa，
     变化 < 0.01%（1e5 s 下已深度饱和）。
4. 盐度因子仅由单一对比数据点标定（Jordaan 2001 综述，+-40%），本案例 S = 0
   不触发该因子。

## 6. 误差判定（逐项 vs 基准，显式回答是否 < 3%）

| T [degC] | rel_error | < 3%? | < 15% (tol)? |
|---|---|---|---|
| -2 | {100*rows[0]['rel_error']:.2f}% | 是 | 是 |
| -5 | {100*rows[1]['rel_error']:.2f}% | 否（{100*rows[1]['rel_error']:.2f}%） | 是 |
| -10 | {100*rows[2]['rel_error']:.2f}% | 否（{100*rows[2]['rel_error']:.2f}%） | 是 |
| -20 | {100*rows[3]['rel_error']:.2f}% | 是 | 是 |

判定基准 = Frederking (1984) 数字化中值（仓内转录表，出处见第 1 节）。
案例容差 15%：4/4 通过，verdict = {ver['verdict']}。
3% 加严口径：2/4 通过（-5、-10 degC 点为 2.63%、3.33%），残差来源为
两点四参数饱和闭式的最小二乘拟合固有散布（rms {100*cal['rms_rel_error_refit']:.2f}%），
非数值误差。

## 7. 工件路径

- benchmarks／TP-ADFREEZE-FRED84／case.json（案例规格）
- benchmarks／TP-ADFREEZE-FRED84／run.py（一键复现入口）
- benchmarks／TP-ADFREEZE-FRED84／results.json（全量数字，含因子分解与敏感性）
- benchmarks／TP-ADFREEZE-FRED84／verdict.json（机器可读判定）
- benchmarks／TP-ADFREEZE-FRED84／figures／adfreeze_vs_frederking.png
- benchmarks／TP-ADFREEZE-FRED84／figures／adfreeze_kinetics.png
"""

report = {
    "title": "TP-ADFREEZE-FRED84 验证 PASS：冰-钢冻粘剪强度复现 Frederking (1984) 四温度数据，最大误差 3.33% < 15% 容差",
    "summary": (
        "在 TensorPhysics 上跑通并验证 benchmark 案例 TP-ADFREEZE-FRED84："
        "复用 tensorphysics.ice.adfreeze 既有能力（饱和闭式 + Stefan 冻结动力学），"
        "在 -2/-5/-10/-20 degC 四个温度点预测淡水冰-抛光钢冻粘剪强度，"
        "与 Frederking (1984) 数字化中值逐点对照：0.1492/0.15、0.3592/0.35、"
        "0.6767/0.70、1.2126/1.20 MPa，相对误差 0.54%/2.63%/3.33%/1.05%，"
        "全部 <= 15% 容差，verdict = PASS。参考值已先与仓内转录表核对一致。"
    ),
    "scenario_key": "TP-ADFREEZE-FRED84",
    "mission_id": 28994,
    "tags": ["benchmark", "ice", "adfreeze", "TensorPhysics", "verification"],
    "markdown": md,
    "figures": [
        {
            "name": "adfreeze_vs_frederking.png",
            "caption": "模型温度曲线 vs Frederking (1984) 四温度参考点（标注 got/ref 与相对误差）",
            "png_base64": b64(fig1),
        },
        {
            "name": "adfreeze_kinetics.png",
            "caption": "冻粘饱和动力学：-2 degC 与 -20 degC 的强度-接触时间曲线，竖线为案例接触时间 1e5 s",
            "png_base64": b64(kin_path),
        },
    ],
}

# size guard: keep payload well under the 250 KB silent-failure threshold
payload = json.dumps(report, ensure_ascii=False).encode()
print("payload bytes:", len(payload))
if len(payload) > 200_000:
    # drop the second figure's base64 if needed (keep the primary comparison)
    report["figures"] = report["figures"][:1]
    payload = json.dumps(report, ensure_ascii=False).encode()
    print("trimmed payload bytes:", len(payload))

base = os.environ["TENSOR_API_BASE"]
login = json.load(urllib.request.urlopen(urllib.request.Request(
    base + "/auth/login",
    data=json.dumps({"username": os.environ["TENSOR_AGENT_USER"],
                     "password": os.environ["TENSOR_AGENT_PASS"]}).encode(),
    headers={"Content-Type": "application/json"}, method="POST"), timeout=30))
token = login.get("access_token", "")
req = urllib.request.Request(
    base + "/tensor/reports",
    data=payload,
    headers={"Content-Type": "application/json",
             "Authorization": "Bearer " + token},
    method="POST",
)
with urllib.request.urlopen(req, timeout=60) as r:
    body = r.read().decode()
print("report POST status:", r.status)
print(body[:400])
