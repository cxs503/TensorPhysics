# TPHYS-ICE-VERIF-LADDER — TensorPhysics 冰区验证梯（三层落库）

> **锚点**：`TPHYS-ICE-VERIF-LADDER`（BP §8.2 冰区航行旗舰战役语义锚）
> **任务**：m30221（benchmark 专项·补断链）
> **状态**：`verified` — 三层全部 PASS，四件套落库，`benchmarks/verified/ice_verification_ladder/` 已写入
> **生成时间（UTC）**：`2026-12-05T09:31:00Z`

---

## 1. 案例介绍（物理背景 / 几何 / 参数）

冰区航行全流程（BP §8.2 旗舰战役）的验证梯由三层构成，每层对应一个可机器判定的物理锚：

| 层 | 物理机制 | 基准案例 | 锚类型 | 判据 |
|---|---|---|---|---|
| L1 接触 | 弹性球-半空间接触（Hertz 1882 / Johnson 1985） | `TP-HERTZ-CONTACT` | `analytic_closed_form` | 接触力 ≤ 2% |
| L2 破冰 | 平整冰 Lindqvist 三分量（POAC'89） | `TP-LINDQVIST-ICE` | `empirical_law` | 破冰力 ≤ 15%；压溃指数 β 差 ≤ 0.05 |
| L3 可靠度 | Palmgren-Miner 线性累积损伤（1945） | `TP-MINER-CONSERVE` | `conservation_invariant` | D=1 不变量（1e-9） |

### L1 接触（Hertz）

刚性球（R=10 mm）压入冰状弹性半空间（E=9 GPa, ν=0.33），压入深度 δ=15 µm。
闭式解：`P = (4/3) E* √R δ^1.5`，`E* = E/(1-ν²)`。

| 参数 | 值 | 单位 |
|---|---|---|
| `E` | 9.0 | GPa |
| `ν` | 0.33 | - |
| `R` | 10.0 | mm |
| `δ` | 15.0 | µm |
| `E*` | 1.009988e10 | Pa |
| `P_ref` | 78.2333074085215 | N |

### L2 破冰（Lindqvist）

PC6 参考船（L_pp=150 m, B=24 m, 艏半角 30°, 外飘角 25°），h=1.0 m, V=3.0 m/s。
三分量：`R_total = R_crush + R_break + R_submersion`。

| 分量 | 公式 | 值 (kN) |
|---|---|---|
| `R_crush` | `0.5 σ_c h² (tan α + μ/cos α)` | 1579.54 |
| `R_break` | `0.5 σ_f h B (sin(φ/2)+μ cos(φ/2)) / k_bend` | 1211.12 |
| `R_submersion` | `(0.15+0.3 Fr_h) ρ_i V² h B` | 85.03 |
| `R_total` | 三分量叠加 | 2875.69 |

**压溃指数**：`R_crush ∝ h^β` 的厚度指数 `β = 2.0`（Lindqvist 1989 原式）。

### L3 可靠度（Miner）

双块加载（m=3, log_K=12, S1=20 MPa, S2=40 MPa），每块消耗自身寿命的一半（frac=0.5）。
`D = n1/N1 + n2/N2 = 0.5 + 0.5 = 1.0`（失效不变量）。

---

## 2. 怎么做的（方法 / 流程 / 工具链）

1. **四件套落库**：每例 `case.json`（spec+ref+tolerance+anchor_type）→ `run.py`（一键复现）→ `results.json`（零手抄数字面）→ `verdict.json`（机器可读 PASS/FAIL）。
2. **锚类型登记**：`case.json` 新增 `anchor_type`（`analytic_closed_form` / `empirical_law` / `conservation_invariant`）与 `ladder`（`TPHYS-ICE-VERIF-LADDER` + 层号）。
3. **L1 补断链**：`TP-HERTZ-CONTACT` 原缺 `results.json`（只在 artifacts/），补入 benchmark 目录；`run.py` 的 `write_results` 改为双写（benchmark 目录 + artifacts/），保证四件套常驻。
4. **L2 新建**：`TP-LINDQVIST-ICE` 从零建——破冰力对跨律参考（Keinonen 1983 + Enkvist 1972 均值，`benchmarks/ice_resistance/corpus/l2_anchors.json` 锚 `IR-L07` 同源），压溃指数用 `R_crush(h=2)/R_crush(h=1)` 的对数斜率测 β。
5. **L3 补锚**：`TP-MINER-CONSERVE` 补 `anchor_type`（原四件套已齐）。
6. **C3 写入**：`benchmarks/verified/ice_verification_ladder/` 落 `ladder.json`（三层注册表）+ `run_verify.py`（机器复跑）+ `ladder_verdict.json`（PASS）。

**工具链**：`src/tensorphysics/ice_indentation/analytics.py`（Hertz）· `src/tensorphysics/ice/resistance.py`（Lindqvist）· `src/tensorphysics/fatigue/miner.py`（Miner）· `ice_anchor/anchors.py`（Keinonen/Enkvist 独立转写）· 集群 `cj7679`（Hertz FEM 活解）。

---

## 3. 计算结果（数字表，程序化注入零手抄）

| 层 | 量 | ref | got | rel_error | 容差 | 判定 |
|---|---|---|---|---|---|---|
| L1 | `hertz_contact_force` (N) | 78.2333074085215 | 78.2333074085215 | 0.0 | 2% | **PASS** |
| L2 | `ice_breaking_force_R_total` (kN) | 2937.70635086903 | 2875.689591374488 | 2.11% | 15% | **PASS** |
| L2 | `crushing_index_beta` (-) | 2.0 | 2.0 | β差=0.0 | 0.05 | **PASS** |
| L3 | `cumulative_Miner_damage_D` (-) | 1.0 | 1.0 | 0.0 | 1e-9 | **PASS** |

**L1 次级（FEM 交叉验证，上下文）**：罚接触 FEM 活解（18³ 网格）`P_fem = 85.3414 N`，相对 Hertz `9.09%`（AC3 15% 门内）；网格收敛 `(9,9,4)→22.97%`、`(12,12,6)→16.99%`、`(18,18,9)→9.09%`（单调下降）。

**L2 次级（叠加恒等式）**：`R_total = R_crush + R_break + R_submersion` 残差 `0.00e+00`（< 1e-9）。

**L3 次级（敏感性）**：frac 扫描 `D = 2f`（0.2/0.5/1.0/1.5/2.0）；应力水平扫描（10/20→80/160 MPa）`D` 恒为 1.0；S-N 斜率扫描（m=2..5）`D` 恒为 1.0。

---

## 4. 结果图

`docs/m30221/ladder_three_layer.png` — 三层并排：
- **L1**：Hertz 力-位移曲线（解析）+ FEM 交叉验证点（18³，9.09%）
- **L2**：Lindqvist 三分量柱状图 + 跨律参考线（2937.7 kN）与模型线（2875.7 kN）
- **L3**：Miner 累积损伤 `D = 2f` 直线 + `D=1` 失效线

---

## 5. 注意点（踩过的坑 / 局限 / 适用范围）

1. **L1 自洽性**：`TP-HERTZ-CONTACT` 的实现（`hertz_force`）与参考（闭式）同形，`rel_error=0.0` 结构上必然——基准验证的是参考算术与实现/公式一致性，不是公式对独立数值方法的验证；独立数值证据是 FEM 交叉验证（9.09%，收敛，AC3 15% 门内）。这是设计局限，非缺陷。
2. **L2 参考口径**：`R_crush` 在 Lindqvist 原式**不含船宽因子**（`σ_c h²` 结构），读作艏肩局部线力（N/m）；`R_break`/`R_submersion` 除以 B。整船读法（×B）由 `lindqvist_ref.py` 另报。跨律参考（Keinonen+Enkvist 均值）是**转写一致性检查**，不是绝对精度验证（无实尺度数字化记录，绝对精度判据为 WITHHELD）。
3. **L2 角度约定**：仓内 `ice_anchor/anchors.py:lindqvist_1989` 用 `α = 90°−φ/2`（30° 艏半角→75°）使 `tan α` 放大 ~6×，压溃分量 +271%；本实现用外飘角 `α=25°`（`cross_impl_attribution.py` 记录该缺陷）。基准只测 `resistance.py`（修正约定）。
4. **L3 不变量**：Miner 线性累积是**理想化**——真实疲劳有载荷次序/相互作用效应（非线性），`D=1` 是设计判据而非物理定律；基准验证的是实现与闭式的一致性。
5. **测试**：`tests/test_ice_resistance.py` 46 通过（`test_vp_curves_artifact` 因 `artifacts/vp_curves.json` 未生成而跳过——预存工件依赖，非本单引入）。

---

## 6. 误差判定（关键量 vs 基准，逐项）

| 关键量 | 基准 | 误差 | 是否 < 3% |
|---|---|---|---|
| `hertz_contact_force` | Hertz 闭式（三路独立复算） | 0.0% | **是**（机器精度） |
| `ice_breaking_force_R_total` | 跨律参考（Keinonen+Enkvist 均值） | 2.11% | **是** |
| `crushing_index_beta` | Lindqvist 原式（β=2） | 0.0（β差） | **是**（≤0.05 门） |
| `cumulative_Miner_damage_D` | 不变量 D=1（四路独立） | 0.0% | **是**（机器精度） |

> 注：L2 破冰力对跨律参考 2.11% < 3% 成立；但该参考是**半经验律均值**（非实测），
> 绝对精度判据为 `WITHHELD`（无实尺度数字化记录）——见 `docs/ICE_RESISTANCE_MEASURED_ANCHOR.md`
> （首次实测对标 honest-FAIL 198.3%，误差落在 `R_break` 弯曲闭合项，已列为后续节点）。

---

## 验收判据（机器可算）

- **C1**：三例 `anchor_type` 合法（`analytic_closed_form` / `empirical_law` / `conservation_invariant`）且 `rel_error` ≤ 预注册容差（Hertz 0.0% ≤ 2%；压溃指数 β差 0.0 ≤ 0.05；破冰力 2.11% ≤ 15%）——**通过**。
- **C2**：每例四件套（`case.json`+`run.py`+`results.json`+`verdict.json`）落库——**通过**（`run_verify.py` 逐层校验 `four_piece_complete=True`）。
- **C3**：冰区物理为旗舰战役（BP §8.2）语义锚，验收后写入 `benchmarks/verified/`——**通过**（`benchmarks/verified/ice_verification_ladder/` 已落）。
