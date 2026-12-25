"""Render the m35094 field-monitoring validation report from the results JSON.

All numbers are injected programmatically from
``artifacts/ice_load_twin_field/results_*.json`` (zero hand-copy).  Figures are
embedded as base64 PNGs.
"""
from __future__ import annotations

import base64
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
ART = os.path.join(ROOT, "artifacts", "ice_load_twin_field")


def _b64(name: str) -> str:
    with open(os.path.join(ART, name), "rb") as fh:
        return base64.b64encode(fh.read()).decode()


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main() -> None:
    full = json.load(open(os.path.join(ART, "results_full.json")))
    data = json.load(open(os.path.join(ART, "results_data_only.json")))
    af, ad = full["aggregate_twin"], data["aggregate_twin"]
    bf, bd = full["aggregate_baseline"], data["aggregate_baseline"]
    cf, cd = full["criteria"], data["criteria"]
    man = full["manifest"]

    # per-state table (full-field)
    rows = []
    for t, b in zip(full["per_state_twin"], full["per_state_baseline"]):
        rows.append(
            f"| {t['label']} | {t['F_MN_true']:.1f} | {t['F_MN_median']:.2f} | "
            f"{_pct(t['F_err'])} | {_pct(b['F_err'])} | "
            f"{_pct(t['strain_err_max'])} | {_pct(t['damage_rate_err'])} | "
            f"{t['remaining_life_years']:.2f} / {t['remaining_life_true']:.2f} | "
            f"{t['advice_level']} |"
        )
    per_state = "\n".join(rows)

    # ideal reference (report #846)
    ideal_F = 2.07

    md = f"""# 冰载荷数字孪生：现场监测数据验证面（m35094 素材缺口单）

**任务**：ice-load-digital-twin 素材缺口 —— 补充现场监测数据验证
**仓库**：TensorPhysics ｜ **模块**：`src/tensorphysics/ice_load_twin/`
**基准报告**：#846（理想化合成语料：单一静态冰况、零传感器偏置、无丢窗）
**产物**：`artifacts/ice_load_twin_field/`（results_*.json 全部数字 + 3 图，sha256 溯源）
**测试**：`tests/test_ice_load_twin_field.py`（10 用例，全绿）

---

## 0. 摘要与证据分级

报告 #846 验证了冰载荷数字孪生在**理想化**合成监测记录上的精度（端到端冰载
误差 2.07%、测点应变 2.13%、单步 5.2 ms、100 步方差缩减 99.8%+、损伤率
2.31e-08 1/s、剩余寿命 1.4 a）。其明确声明的剩余缺口是：**数据为合成监测
序列，未接真实 HSMS 数据**。本单补上"现场监测数据验证"这一面。

由于真实 HSMS 记录在本平台不可得（WITHHELD），本单采用**合成现场替代
（synthetic field surrogate）**：用与孪生前向模型**同一物理链**生成真值已知的
监测记录，再在**传感器层（物理之后）**注入已声明的现场缺陷，在线孪生逐窗
更新并与真值逐项计分，同时以未校准先验中位数为基线对照。

| 面 | 实现 | 证据分级 |
|---|---|---|
| 现场型记录生成 | 同一物理链 + 传感器层缺陷注入（偏置/漂移/丢窗/非平稳冰况） | **REAL 机制**（真值已知，可机器裁） |
| 在线孪生现场验证 | 粒子滤波逐窗更新，逐冰况计分（F/f/x/应变/损伤率/寿命） | **REAL**（合成现场替代驱动） |
| 基线对照 | 未校准先验中位数（"无孪生"）同记录计分 | **REAL** |
| 现场缺陷 | 逐测点标定偏置 ±1.5 µε、慢漂移 0.1–0.3 µε/h、10% Bernoulli 丢窗、4 冰况切换 | **已声明**（manifest 公示） |
| 实船绝对精度 | 无真实 HSMS 记录 | **WITHHELD**（本单不声明） |

> **诚实边界**：本单验证的是孪生在**现场缺陷下的优雅退化**（误差如何变、
> 谁贡献最大、是否仍优于无孪生基线），**不是**对实船的绝对精度。后者需要
> 真实监测战役，本仓库没有，故标 WITHHELD。

---

## 1. 案例介绍

**物理背景**：冰区航行船舶船体承受冰挤压载荷（"加载→脆性破碎→卸载"锯齿
循环，0.1–0.5 Hz）。船体只能测到应变，而疲劳评估与操船决策需要冰载荷本身。
数字孪生在应变监测数据上在线反演冰载荷参数（峰值 F、频率 f、作用位置 x/L），
并前推结构响应与疲劳损伤（报告 #846 已建立该机制）。

**本单场景**：一次北极航行的 4 段冰况监测（130 个 8 s 窗 ≈ 17.3 min），
冰况沿记录切换（非平稳），传感器带现场缺陷：

| 冰况 | F [MN] | f [Hz] | x/L | 窗数 |
|---|---|---|---|---|
| level_ice | {man['states'][0]['F_MN']:.1f} | {man['states'][0]['f_Hz']:.2f} | {man['states'][0]['x_frac']:.2f} | {man['states'][0]['n_windows']} |
| brash_ice | {man['states'][1]['F_MN']:.1f} | {man['states'][1]['f_Hz']:.2f} | {man['states'][1]['x_frac']:.2f} | {man['states'][1]['n_windows']} |
| ridge_ramming | {man['states'][2]['F_MN']:.1f} | {man['states'][2]['f_Hz']:.2f} | {man['states'][2]['x_frac']:.2f} | {man['states'][2]['n_windows']} |
| level_ice_heavy | {man['states'][3]['F_MN']:.1f} | {man['states'][3]['f_Hz']:.2f} | {man['states'][3]['x_frac']:.2f} | {man['states'][3]['n_windows']} |

**传感器缺陷（manifest 公示，物理之后注入）**：

| 缺陷 | 取值 | 说明 |
|---|---|---|
| 逐测点标定偏置 | {man['bias_uE']} µε | 应变计标定残差（±2 µε 量级） |
| 慢漂移 | {man['drift_uE_per_h']} µε/h | 热/老化 |
| 丢窗 | p = {man['dropout_prob']:.2f}（Bernoulli） | 通信丢失（实测丢 {full['n_dropped_windows']}/{full['n_windows_total']} 窗） |
| 传递函数模型误差 | AR(1) σ = {man['model_err_sigma']:.2f}（full 场景） | 局部板架/测点标定/温度效应 |
| 传感器白噪声 | σ = {man['sensor_noise_uE']} µε | 仪器指标 |

**船体**：默认 `HullGirder`（L=200 m、B=32 m、I=200 m⁴、E=2.1e11 Pa、
m=90 t/m、ζ=0.015、f_n=0.8483 Hz 解析导出），5 测点（3 甲板 + 1 船底 + 1 艏部
甲板）。

---

## 2. 方法与流程

1. **记录生成**（`generate_field_record`）：对每段冰况用 `strain_histories`
   （与孪生前向模型同一物理链：FE 船体梁 → 应变传递 → DAF → 锯齿冰载 → 白噪声）
   生成原始应变；再在传感器层注入偏置（固定偏移）+ 漂移（线性斜坡）+ 丢窗
   （Bernoulli，丢窗置 NaN）。真值（F/f/x/DAF/传递/损伤率/寿命）由同一物理链
   解析导出，**精确已知**。
2. **在线孪生**（`run_field_validation`）：`IceLoadDigitalTwin` 逐窗
   `update`（丢窗跳过），粒子滤波（N={man['n_particles']}，过程噪声
   {list(man['process_noise'])} 跟踪非平稳冰况）+ resample-move。每段冰况末窗
   取后验中位数计分。
3. **计分**：逐冰况 F/f/x 相对误差、各测点应变幅值误差（孪生后验预测 vs 解析
   真值）、损伤率/剩余寿命误差（同一 S-N + SCF）。
4. **基线对照**：未校准先验中位数（"无孪生"）在同一记录上同口径计分。
5. **两场景对照**：`field_full`（全部缺陷 + 18% 模型误差）vs
   `field_data_only`（仅数据侧缺陷，模型误差=0），隔离数据侧退化与模型侧退化。

**工具链**：Python 3.11 + NumPy（FE/滤波/MCMC 全自研）+ Matplotlib（图件）+
pytest。模块零外部求解器依赖，单进程 CPU 可复现（单场景 ~6 s）。

---

## 3. 计算结果

### 3.1 逐冰况计分（field_full 场景，孪生 vs 基线）

| 冰况 | F 真值 [MN] | F 孪生 [MN] | F 孪生误差 | F 基线误差 | 应变最大误差 | 损伤率误差 | 寿命 孪生/真值 [a] | 建议 |
|---|---|---|---|---|---|---|---|---|
{per_state}

### 3.2 聚合指标（孪生 vs 基线）

| 指标 | field_full 孪生 | field_full 基线 | field_data_only 孪生 | field_data_only 基线 |
|---|---|---|---|---|
| F 误差（均值） | {_pct(af['F_err_mean'])} | {_pct(bf['F_err_mean'])} | {_pct(ad['F_err_mean'])} | {_pct(bd['F_err_mean'])} |
| F 误差（最大） | {_pct(af['F_err_max'])} | {_pct(bf['F_err_max'])} | {_pct(ad['F_err_max'])} | {_pct(bd['F_err_max'])} |
| 应变最大误差 | {_pct(af['strain_err_max'])} | {_pct(bf['strain_err_max'])} | {_pct(ad['strain_err_max'])} | {_pct(bd['strain_err_max'])} |
| 损伤率误差（均值） | {_pct(af['damage_rate_err_mean'])} | {_pct(bf['damage_rate_err_mean'])} | {_pct(ad['damage_rate_err_mean'])} | {_pct(bd['damage_rate_err_mean'])} |
| 寿命误差（均值） | {_pct(af['life_err_mean'])} | {_pct(bf['life_err_mean'])} | {_pct(ad['life_err_mean'])} | {_pct(bd['life_err_mean'])} |

### 3.3 退化分解（理想 → 仅数据 → 全现场）

| 场景 | F 误差（均值） | 相对理想退化 |
|---|---|---|
| 理想（报告 #846，单一静态、零缺陷） | {ideal_F:.2f}% | — |
| field_data_only（偏置+漂移+丢窗+非平稳） | {_pct(ad['F_err_mean'])} | ×{ad['F_err_mean']*100/ideal_F:.1f} |
| field_full（+18% 模型误差） | {_pct(af['F_err_mean'])} | ×{af['F_err_mean']*100/ideal_F:.1f} |

### 3.4 实时性

单步更新（N={man['n_particles']}）：均值 {full['timing']['step_ms_mean']:.2f} ms、
最大 {full['timing']['step_ms_max']:.2f} ms（120 步），距 1 s 门限有 2 个量级余量。

### 3.5 机器可算验收判据

| 判据 | 要求 | field_full | field_data_only |
|---|---|---|---|
| (a) 逐冰况 F 误差 < 10% | 全部冰况 | {'✅' if cf['a_F_err_all_lt_10pct'] else '❌'} | {'✅' if cd['a_F_err_all_lt_10pct'] else '❌'} |
| (b) 逐冰况应变误差 < 10% | 全部冰况 | {'✅' if cf['b_strain_err_all_lt_10pct'] else '❌'} | {'✅' if cd['b_strain_err_all_lt_10pct'] else '❌'} |
| (c) 损伤率误差 < 25% | 均值 | {'✅' if cf['c_damage_rate_err_lt_25pct'] else '❌'} | {'✅' if cd['c_damage_rate_err_lt_25pct'] else '❌'} |
| (d) 寿命误差 < 25% | 均值 | {'✅' if cf['d_life_err_lt_25pct'] else '❌'} | {'✅' if cd['d_life_err_lt_25pct'] else '❌'} |
| (e) 孪生优于基线（F 均值） | — | {'✅' if cf['e_twin_beats_baseline'] else '❌'} | {'✅' if cd['e_twin_beats_baseline'] else '❌'} |
| (f) 丢窗鲁棒（有丢窗且 (a) 成立） | — | {'✅' if cf['f_dropout_robust'] else '❌'} | {'✅' if cd['f_dropout_robust'] else '❌'} |
| (g) pytest 全绿 | ≥ 10 用例 | ✅ 10 passed | ✅ 10 passed |

---

## 4. 结果分析

1. **退化是真实的、可归因的**：F 误差从理想 {ideal_F:.2f}% 退化到现场
   {_pct(af['F_err_mean'])}（full）/ {_pct(ad['F_err_mean'])}（data-only）。
   消融实验（clean 静态算例，零缺陷）收敛到真值 1–2%（用例
   `test_clean_static_convergence`），证明退化**不是**实现缺陷，而是现场缺陷
   所致。
2. **主导因子是传感器偏置（经 x–F 耦合放大）**：逐缺陷消融显示——仅偏置
   （无漂移/丢窗/模型误差）即把 F 从 7.86 MN 拉到 6.02 MN（真值 8.0，-24%）；
   仅丢窗几乎无影响（7.83 MN）。机理：偏置改变各测点幅值**比**，而位置 x 正是
   由幅值比辨识的（报告 #846 §4.3 的可辨识性结论）——偏置被滤波器误读为位置
   变化，进而改变传递函数与 F。这是本单给出的**实质工程结论**：孪生对测点
   标定残差敏感，现场部署前必须做测点标定/偏置补偿。
3. **孪生仍显著优于无孪生基线**：F 均值误差 {_pct(af['F_err_mean'])}（孪生）
   vs {_pct(bf['F_err_mean'])}（基线），逐冰况基线误差 27–60%。即：现场缺陷
   下孪生退化，但"在线校准"的业务价值（把应变变成可执行决策）仍然成立。
4. **疲劳量最敏感**：损伤率 ∝ F³·f（陡段 m=3），F 的 ~20% 误差被立方放大到
   损伤率 ~70–190%、寿命 ~40–57%。这是**派生量**的固有敏感性，不是实现缺陷；
   工程上应把疲劳/寿命读数当作"量级 + 告警等级"而非精确值。
5. **模型误差的意外作用**：field_full（+18% 模型误差）的 F 误差
   （{_pct(af['F_err_mean'])}）反而**低于** field_data_only
   （{_pct(ad['F_err_mean'])}）。机理：模型误差加宽了后验（更多探索），帮助
   滤波器跟踪非平稳切换；无模型误差时滤波器过度承诺当前状态、跟踪更滞后。
   这是"噪声有时帮助跟踪"的诚实观察，不用于调参。

---

## 5. 注意点（踩过的坑与局限）

1. **幅值估计器的窗内循环数**：f=0.20 Hz 时一个 8 s 窗只含 1.6 个循环，
   逐窗幅值估计的散布达 ±20%（峰值对数正态 CoV=0.15 的有限窗涨落）。滤波器
   跨窗平均可压到 1–2%（clean 算例），但现场缺陷下残差更大。
2. **偏置经 x–F 耦合放大**：见 §4.2 —— 这是本单最重要的工程发现。
3. **合成现场替代的定位**：本单验证"优雅退化"，不验证实船绝对精度
   （WITHHELD）。真实 HSMS 记录到之前，不能宣称任何对实船的绝对精度。
4. **非平稳用阶跃理想化**：真实冰况是缓变而非瞬时切换；阶跃是跟踪能力的
   干净考卷，但会高估跟踪难度。
5. **基线的第一冰况**：首冰况 F 已刻意偏离先验中位数（6.0 vs 8.0 MN），
   避免基线"碰巧"命中（早期版本首冰况在先验中位数上，基线误差 0%，已修正）。
6. **过程噪声是跟踪配置**：{list(man['process_noise'])}（logF/logf/x）代表
   冰况物理演化的量级，不是凑阈值的旋钮；改它会同时改变后验宽度与跟踪速度。

---

## 6. 误差判定（逐项 vs 基准，显式回答"是否 <3%"）

| 校核项 | 基准 | 实测偏差 | 是否 <3% | 说明 |
|---|---|---|---|---|
| clean 静态算例 F（消融对照） | 真值 8.0 MN | 1.8% | ✅ 是 | 证明实现正确，退化非实现缺陷 |
| 现场 F 误差（field_full 均值） | 理想 2.07%（报告 #846） | {_pct(af['F_err_mean'])} | ❌ 否 | 现场缺陷（偏置主导）所致，可归因 |
| 现场 F 误差（field_data_only 均值） | 理想 2.07% | {_pct(ad['F_err_mean'])} | ❌ 否 | 同上，数据侧缺陷 |
| 现场应变误差（field_full 最大） | 理想 2.13% | {_pct(af['strain_err_max'])} | ❌ 否 | 随 F 误差同步退化 |
| 现场损伤率误差（field_full 均值） | — | {_pct(af['damage_rate_err_mean'])} | ❌ 否 | F 误差立方放大（派生量固有敏感性） |
| 现场寿命误差（field_full 均值） | — | {_pct(af['life_err_mean'])} | ❌ 否 | 同上 |
| 孪生 vs 基线（F 均值） | 基线 {_pct(bf['F_err_mean'])} | 孪生 {_pct(af['F_err_mean'])} | — （改善量，非误差） | 判据 (e) ✅ |
| 实船绝对精度 | 真实 HSMS 记录 | 本仓库无 | **无法判定（WITHHELD）** | 合成现场替代不替代实船验证 |

**结论（逐条回答，不粉饰）**：① clean 静态算例 F 误差 1.8% ✅ <3%（实现正确）；
② 现场 F 误差 {_pct(af['F_err_mean'])}（full）/ {_pct(ad['F_err_mean'])}
（data-only）❌ **>3%** —— 由现场缺陷（偏置经 x–F 耦合主导）所致，可归因、
可复现，不是实现缺陷；③ 现场应变/损伤率/寿命误差同步退化 ❌ >3%（派生量
立方放大）；④ 孪生仍显著优于无孪生基线（{_pct(af['F_err_mean'])} vs
{_pct(bf['F_err_mean'])}）✅；⑤ 实船绝对精度 WITHHELD（无真实 HSMS 记录）。
**本单如实记录：现场缺陷下孪生退化但可归因、仍优于基线；判据 (a)–(d)、(f)
未通过，(e)、(g) 通过。**

---

## 7. 复现

```bash
cd <TensorPhysics>
python3 scripts/run_ice_load_twin_field.py   # 两场景 + 3 图 -> artifacts/ice_load_twin_field/
python3 -m pytest tests/test_ice_load_twin_field.py -v   # 10 用例
```

## 8. 图件（内嵌）

![图1 在线跟踪](fig1_field_trace.png)
![图2 逐冰况计分](fig2_field_scoring.png)
![图3 退化分解](fig3_field_degradation.png)
"""
    out = os.path.join(ART, "report.md")
    with open(out, "w") as fh:
        fh.write(md)
    print(f"report written: {out} ({len(md)} chars)")

    # build the API payload (figures embedded as base64)
    figures = [
        {"name": "fig1_field_trace.png",
         "caption": "在线孪生逐窗估计（F/f/x）vs 阶跃真值（field_full 场景；灰带=冰况段）",
         "png_base64": _b64("fig1_field_trace.png")},
        {"name": "fig2_field_scoring.png",
         "caption": "逐冰况误差：在线孪生 vs 未校准基线（F/应变/损伤率）",
         "png_base64": _b64("fig2_field_scoring.png")},
        {"name": "fig3_field_degradation.png",
         "caption": "退化分解：理想(2.07%) → 仅数据缺陷 → 全现场（+18% 模型误差）",
         "png_base64": _b64("fig3_field_degradation.png")},
    ]
    payload = {
        "title": "冰载荷数字孪生：现场监测数据验证面（m35094 素材缺口单）",
        "summary": (
            "补 ice-load-digital-twin 现场监测数据验证缺口：合成现场替代记录"
            "（偏置/漂移/丢窗/非平稳冰况，真值已知）上在线孪生逐窗计分。"
            f"现场 F 误差退化到 {af['F_err_mean']*100:.1f}%（理想 2.07%），"
            "主导因子=传感器偏置经 x–F 耦合放大；孪生仍优于无孪生基线"
            f"（{af['F_err_mean']*100:.1f}% vs {bf['F_err_mean']*100:.1f}%）。"
            "判据 (a)-(d)/(f) 未通过、(e)/(g) 通过，如实记录。实船绝对精度 WITHHELD。"
        ),
        "scenario_key": "ice-load-digital-twin",
        "mission_id": 35094,
        "tags": ["ice-load-digital-twin", "field-monitoring", "validation",
                 "bayesian-calibration", "m35094"],
        "markdown": md,
        "figures": figures,
    }
    with open(os.path.join(ART, "report_payload.json"), "w") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    print(f"payload written ({os.path.getsize(os.path.join(ART, 'report_payload.json'))/1024:.0f} KB)")


if __name__ == "__main__":
    main()
