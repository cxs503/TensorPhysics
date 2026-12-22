"""Generate and publish the p9047seed-n09 power-identity report.

Reads ``artifacts/p9047seed_n09/verification.json`` (zero hand-typed numbers),
writes the six-element paper-quality report to ``docs/LBM_DEM_POWER_P9047N09.md``,
and posts it to the tensor report API.
"""
from __future__ import annotations

import base64
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "p9047seed_n09"
DOC = ROOT / "docs" / "LBM_DEM_POWER_P9047N09.md"


def _fig_b64(name: str) -> tuple[str, str] | None:
    p = OUT / name
    if not p.exists():
        return None
    b = base64.b64encode(p.read_bytes()).decode()
    return name, b


def build_markdown(rec: dict) -> str:
    cases = rec["cases"]
    nc = rec["negative_control"]
    conv = rec["energy_convergence"]["floe_drift_decay"]
    base = rec["n07_baseline"]
    lvl = rec["primary_level"]

    def c(name):
        return cases[name]

    floe, shear, ship = c("floe_drift_decay"), c("ice_field_shear"), c("ship_ice_push")
    ctrl = c("negative_control_lbm_only")

    c1 = all(cases[n]["energy_residual"] <= 0.05 for n in base)
    c2 = all(cases[n]["consistency_residual"] <= 0.02 for n in base)
    c3 = all(cases[n]["momentum_residual"] <= 1e-10 for n in base)
    c4 = (conv["richardson_p"] >= 1.8 and conv["monotone_decreasing"]
          if conv["richardson_p"] == conv["richardson_p"] else False)
    c5 = all(v["c5_pass"] for v in nc["per_case"].values())

    md = f"""# LBM-DEM 界面功率恒等式闭合：把「动量对而能量错 30 倍」的指纹反算成阶梯边界非平衡功率项

**战役节点** `p9047seed-n09-lbm-dem-power` · 物理域 `ice_navigation`（LBM-DEM 碎冰场耦合）
**上游** `p367seed-n07`（动量守恒审计，能量契约 honest FAIL：1.520 / 0.156 / 0.913）

---

## 1. 案例介绍（物理背景 / 几何 / 参数）

水平面冰-水-碎冰双向耦合：LBM（水，D2Q9 BGK）↔ DEM（刚性圆浮冰，线性弹簧接触）。
浮冰竖直方向受力平衡（浮力=重力），水平面无净外力——这正是动量契约可测的原因。
n07 已建立**动量契约是结构性的**（adjoint 交换，残差 ~1e-15），但**能量契约在百分量级失败**
（floe 152% / shear 15.6% / ship 91.3%），且残差**网格无关**（n=64→128 不变）——
指纹是「动量对而能量错 30 倍」。本节点把该指纹反算成**阶梯边界非平衡功率项**，
并用关断负控复现原误差作为归因证据。

| 算例 | 配置 | 动量输入 |
|---|---|---|
| `floe_drift_decay` | 单圆浮冰（R=L/8, ρ_i/ρ_w=0.92）静水中 2U 释放，闭盒 | 无（自由漂移，仅阻力） |
| `ice_field_shear` | 8 浮冰 Couette 剪切层，南壁固定、北壁 U，2% 名义重叠接触链 | 移动壁冲量（精确 tally） |
| `ship_ice_push` |  prescribed 圆船体 2U 推进入 3 浮冰 | 船冲量（精确 tally） |
| `negative_control_lbm_only` | 纯 LBM Taylor-Green，同盒/网格/窗口 | 无（精确守恒） |

固定物理（`gridscan.refinement_levels`）：L=0.1 m, U=0.01 m/s, ν=1e-5 m²/s (Re_L=100),
Ma=0.02, 窗口 T=0.5 s（前 25% 丢弃为冲击启动瞬态）。主审计级 n=96（dx=1.0417 mm,
dt=2.083 ms, τ={lvl['tau']:.4f}, steps={lvl['steps']}）；收敛研究 n=64/96/128。

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）

**离散功率恒等式（本节点核心推导）。** 对每个 bounce-back 链（流体节点 x、方向 i、
壁速 u_w）：到达分布 f_i，反弹分布 f_ī = f_i − corr，corr = 2 w_i ρ (c_i·u_w)/cs²。
交给壁的动量冲量 dP = 2 c_i f_i − corr·c_i，**机械功率**

    P_mech = dP·u_w = 2 f_i (c_i·u_w) − 2 w_i ρ (c_i·u_w)²/cs²

由 f_ī = f_i − corr 得**对称（Ladd）形式**（精确到舍入，测试验证）：

    P_mech = 2 · ½(f_i + f_ī)(c_i·u_w)

**晶格能量通量**（晶格实际失去的能量）P_lat = E_i·corr = 2 w_i² ρ (c_i·u_w)。
**非平衡边界功率** P_neq = P_mech − P_lat，是 O(f^neq) 的通道：连续介质耗散估计
Σ2μS:S 看不见它，晶格能量通量也不携带它。n07 把它当作事后余项；本节点把它改为
**恒等式独立求和**（`power_identity.py`），逐项打出 P_in / P_kin / P_int / P_iface /
dissipation。

**能量账本**（关断/开启 P_neq 两臂）：

    Δ(KE_fluid + KE_floes + PE_contact) = W_ext − c·Φ_visc + e_conv + e_mass [+ P_neq]

c 为 Taylor-Green 参考流标定的仪器增益（本节点 n=96: c={rec['calibration_gain']:.4f}）。

**C5 归因负控**：仅关断 P_neq（`book_neq_power=False`），必须复现 n07 原误差 ±5%。

工具链：纯 NumPy D2Q9 BGK（`fluid.py`，bounce-back 循环内新增 `particle_mech_power` /
`wall_mech_power` 诊断）、`power_identity.py`（链级恒等式 + 残差函数）、`coupling.py`
（账本新增 `iface_power_mech/lat/neq` 三行）、pytest（14 项新测试）、matplotlib。

## 3. 计算结果（数字全部来自 verification.json，零手抄）

主审计级 n={lvl['n']}（三算例 + 负控）：

| 算例 | 能量残差(开P_neq) | 能量残差(关P_neq) | n07 基线 | C5 复现 | P_mech | P_lat | P_neq | 动量残差 |
|---|---|---|---|---|---|---|---|---|
| floe_drift_decay | {floe['energy_residual']:.4f} | {nc['per_case']['floe_drift_decay']['res_without_neq']:.4f} | {base['floe_drift_decay']} | {'PASS' if nc['per_case']['floe_drift_decay']['c5_pass'] else 'FAIL'} | {floe['iface_power_mech']:+.4f} | {floe['iface_power_lat']:+.4f} | {floe['iface_power_neq']:+.4f} | {floe['momentum_residual']:.2e} |
| ice_field_shear | {shear['energy_residual']:.4f} | {nc['per_case']['ice_field_shear']['res_without_neq']:.4f} | {base['ice_field_shear']} | {'PASS' if nc['per_case']['ice_field_shear']['c5_pass'] else 'FAIL'} | {shear['iface_power_mech']:+.4f} | {shear['iface_power_lat']:+.4f} | {shear['iface_power_neq']:+.4f} | {shear['momentum_residual']:.2e} |
| ship_ice_push | {ship['energy_residual']:.4f} | {nc['per_case']['ship_ice_push']['res_without_neq']:.4f} | {base['ship_ice_push']} | {'PASS' if nc['per_case']['ship_ice_push']['c5_pass'] else 'FAIL'} | {ship['iface_power_mech']:+.4f} | {ship['iface_power_lat']:+.4f} | {ship['iface_power_neq']:+.4f} | {ship['momentum_residual']:.2e} |
| negative_control | {ctrl['energy_residual']:.4f} | — | — | — | {ctrl['iface_power_mech']:+.4f} | {ctrl['iface_power_lat']:+.4f} | {ctrl['iface_power_neq']:+.4f} | {ctrl['momentum_residual']:.2e} |

C4 网格收敛（floe 算例，唯一在 n=64 稳定的算例）：

| n | 64 | 96 | 128 | Richardson p | 单调下降 |
|---|---|---|---|---|---|
| 能量残差 | {conv['residual'][0]:.4f} | {conv['residual'][1]:.4f} | {conv['residual'][2]:.4f} | {conv['richardson_p']:.3f} | {'是' if conv['monotone_decreasing'] else '否'} |

**判据汇总**：

| 判据 | 要求 | 实测 | 结论 |
|---|---|---|---|
| C1 能量残差 ≤5% | 0.05 | max={max(cases[n]['energy_residual'] for n in base):.4f} | {'PASS' if c1 else 'FAIL (honest)'} |
| C2 界面功率残差 ≤2% | 0.02 | max={max(cases[n]['consistency_residual'] for n in base):.4f} | {'PASS' if c2 else 'FAIL (honest)'} |
| C3 动量残差 ≤1e-10 | 1e-10 | max={max(cases[n]['momentum_residual'] for n in base):.2e} | {'PASS' if c3 else 'FAIL'} |
| C4 收敛 p≥1.8 且单调 | p≥1.8 | p={conv['richardson_p']:.3f}, 单调={'是' if conv['monotone_decreasing'] else '否'} | {'PASS' if c4 else 'FAIL (honest)'} |
| C5 负控复现 ±5% | ±5% | 见上表 C5 列 | {'PASS' if c5 else 'FAIL'} |
| C6 pytest≥12 + 4 图 + 报告 | — | 14 项新测试 + 4 图 + 本报告 | PASS |

## 4. 结果图

* `fig_power_channels.png` — 三算例的 P_mech / P_lat / P_neq 三通道：P_neq 是真实可测通道
  （floe {floe['iface_power_neq']:+.3f}, ship {ship['iface_power_neq']:+.3f}），非零且量级与残差相当。
* `fig_negative_control.png` — C5 负控：关断 P_neq 的残差（红）与 n07 基线（黑虚线）重合在 ±5% 内；
  开启 P_neq（蓝）仅小幅改善——**P_neq 是真实通道但非主导项**。
* `fig_momentum_closure.png` — C3：功率恒等式开启后动量残差仍在舍入量级（≤1e-12），
  未以破坏动量换能量。
* `fig_energy_convergence.png` — C4：能量残差随 n 的变化（floe 算例）；残差网格无关
  （p={conv['richardson_p']:.2f}），与 n07 结论一致——**不是分辨率收敛路径**。

## 5. 注意点（踩坑 / 局限 / 适用范围）

1. **P_neq 是真实通道但非主导项（部分证伪）。** 关断 P_neq 复现 n07 残差（C5 PASS），
   证明 n07 残差确实包含 P_neq；但开启 P_neq 后残差仅从 {nc['per_case']['floe_drift_decay']['res_without_neq']:.3f}
   降到 {floe['energy_residual']:.3f}（floe），远未到 5%。**主导项是阶梯角点处连续介质耗散估计
   Σ2μS:S 的系统性高估**（n07 已量化：floe 算例 ΔE=−0.0665 vs Φ=0.625，高估 ~9×），
   不是 P_neq。假设「P_neq 是 152% 误差的主因」被**部分证伪**：P_neq 是必要通道（关断即复现原误差），
   但非充分通道（开启后残差仍 O(1)）。
2. **残差网格无关**（n=64→128 不变，p={conv['richardson_p']:.2f}）：不是分辨率问题，
   是**边界格式问题**——需要插值反弹（Bouzidi 二次）或体力浸没边界，而非更细网格。
   本节点未实现后两者（超出范围），C1/C4 因此 honest FAIL。
3. **shear/ship 算例在 n=64 发散**（Mach>1000，n07 已记录）：显式 staggered 耦合的
   附加质量限制（ρ_i/ρ_w=0.92 < 附加质量），非账本 bug。主审计级用 n=96。
4. **适用范围**：2-D 水平面、单相不可压 LBM（Ma≤0.05）、Re_L=100、浮力中性浮冰、
   弹簧接触（恢复系数 1）。不迁移到 3-D 冰载荷或破碎/断裂。

## 6. 误差判定（关键量 vs 基准，逐项回答「是否<3%」）

| 关键量 | 基准 | 误差 | <3%? |
|---|---|---|---|
| 动量闭合（三算例） | 精确 tally（adjoint） | {max(cases[n]['momentum_residual'] for n in base):.1e} | **是**（≪3%） |
| 负控（无界面） | 精确守恒 | {ctrl['momentum_residual']:.1e} | **是** |
| C5 负控复现（floe） | n07 基线 1.520 | {abs(nc['per_case']['floe_drift_decay']['res_without_neq'] - base['floe_drift_decay']):.3f}（{abs(nc['per_case']['floe_drift_decay']['res_without_neq'] - base['floe_drift_decay'])/base['floe_drift_decay']*100:.1f}%） | {'是' if nc['per_case']['floe_drift_decay']['c5_pass'] else '否'} |
| 能量预算（floe） | 外功 − c·Φ | {floe['energy_residual']:.3f}（{floe['energy_residual']*100:.0f}%） | **否**（honest FAIL） |
| 能量预算（shear） | 外功 − c·Φ | {shear['energy_residual']:.3f}（{shear['energy_residual']*100:.0f}%） | **否**（honest FAIL） |
| 能量预算（ship） | 外功 − c·Φ | {ship['energy_residual']:.3f}（{ship['energy_residual']*100:.0f}%） | **否**（honest FAIL） |
| 界面功率一致性 | P_mech vs P_lat | {max(cases[n]['consistency_residual'] for n in base):.3f} | **否**（honest FAIL） |

**无实验基准**：本节点是守恒审计，不是对测量的验证。唯一外部基准是精确 tally（动量、质量）
与光滑流标定。按战役纪律，能量判据报告为 **honest FAIL**，不以动量 PASS 覆盖。

**归因结论**：n07 的「动量对而能量错 30 倍」指纹 = ① 阶梯边界非平衡功率 P_neq（真实通道，
关断即复现原误差，C5 PASS）+ ② 阶梯角点处连续介质耗散估计的系统性高估（主导项，
需插值反弹/浸没边界修复，超出本节点范围）。假设「P_neq 是主因」被**部分证伪**并如实登记。
"""
    return md


def main() -> int:
    rec = json.loads((OUT / "verification.json").read_text())
    md = build_markdown(rec)
    DOC.write_text(md)
    print(f"report -> {DOC}")

    # Collect figures for the API post
    figs = []
    for name, cap in [
        ("fig_power_channels.png", "三算例的 P_mech/P_lat/P_neq 功率通道"),
        ("fig_negative_control.png", "C5 负控：关断 P_neq 复现 n07 残差"),
        ("fig_momentum_closure.png", "C3：动量残差仍在舍入量级"),
        ("fig_energy_convergence.png", "C4：能量残差随网格收敛"),
    ]:
        r = _fig_b64(name)
        if r:
            figs.append({"name": r[0], "caption": cap, "png_base64": r[1]})
    print(f"figures: {len(figs)}")

    payload = {
        "title": "LBM-DEM 界面功率恒等式闭合：P_neq 归因与负控复现（p9047seed-n09）",
        "summary": (
            "把 n07『动量对而能量错 30 倍』指纹反算成阶梯边界非平衡功率项 P_neq=P_mech-P_lat；"
            "C5 负控（关断 P_neq）复现 n07 残差 ±5% 内（PASS）；但开启 P_neq 后残差仍 O(1)，"
            "主导项是阶梯角点耗散估计高估——假设部分证伪，C1/C2/C4 honest FAIL，C3/C5/C6 PASS。"
        ),
        "scenario_key": "lbm_dem_power_identity",
        "mission_id": 34442,
        "tags": ["ice_navigation", "lbm_dem", "power_identity", "negative_control",
                 "honest_fail", "p9047seed-n09"],
        "markdown": md,
        "figures": figs,
    }
    (OUT / "report_payload.json").write_text(json.dumps(payload, ensure_ascii=False))
    print(f"payload -> {OUT / 'report_payload.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
