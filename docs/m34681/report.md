# P34153W3-N05: 冰压补丁载荷下加筋板格的腹板压皱与局部屈曲——非线性FEM定标面

**Mission**: m34681 (2nd attempt) · **Repo**: TensorPhysics · **Branch**: agent/m34681
**Date**: 2026-12-23 · **Status**: PARTIAL (gate a PASS; gate b honest FAIL on coarse mesh; c/d/e pending cluster)

## 1. 案例介绍（物理背景/几何/参数）

冰区航行船舶的加筋板格（1 跨 × 3 加强筋）在 POLARIS 冰压谱补丁载荷下的极限承载力与失效模式（腹板压皱 / 翼板局部屈曲 / 板格屈曲）。

| 参数 | 值 | 说明 |
|---|---|---|
| a (frame spacing) | 3.0 m | 跨距 |
| B (web height) | 3.0 m | 总板高 |
| n_stiff | 3 | T 筋数量 → 4 个子板格 |
| b (sub-panel breadth) | 0.75 m | 筋间距 |
| t (plate thickness) | 12 mm | 板厚 |
| E | 210 GPa | 弹性模量 |
| ν | 0.3 | 泊松比 |
| σ_y | 355 MPa | 屈服应力 (S355) |
| E_t | 0 | 弹塑性（无硬化） |
| Stiffener | T 100×8 + 100×8 | 翼板外伸 50 mm, d/t=6.25 |
| a/b | 4.0 | 子板格长宽比 |
| β | 2.57 | 板格细长比 |

## 2. 怎么做的（方法/流程/工具链）

1. **解析锚**：Levy 屈曲 σ_cr = kπ²D/(b²t), k=4 (a/b=4, m=4)；EC3-1-5 §6 (α_c=2.35+1.4/(a/b)², curve a)；von Kármán 有效宽度 (σ_u=min(σ_y,(σ_cr+σ_y)/2))；翼板局部屈曲 (k=0.42)。
2. **FEM 模型**：`StiffenedPanelModel` 封装已验证的 `PlateModel`（Q4 膜 + Hermite 弯曲, von Kármán 几何非线性, 分层 J2 弹塑性），SSSS 边界（筋=简支边）。
3. **冰压补丁**：POLARIS 峰值 5 MPa, l/a∈{0.1,0.3,0.5}, 方形补丁, 等效面外压 σ = p·A_patch/(a·b)。
4. **初始缺陷**：一阶屈曲模态, 幅值 L/1000 (L=a=3 m)。
5. **弧长法**：Riks/Crisfield, 参考载荷=σ_y, ds0=6e-4。

## 3. 计算结果（数字表）

### Gate (a): 线性屈曲前置门

| 量 | FEM | 解析 | 偏差 | 判据 | 通过 |
|---|---|---|---|---|---|
| σ_cr | 1.9428e8 Pa | 1.9436e8 Pa | **0.040%** | ≤3% | **PASS** |

### Gate (b): 极限载荷 vs EC3-1-5 / von Kármán (l/a=0.3, L/1000)

| 量 | FEM (nx=10,ny=3) | EC3-1-5 | von Kármán | 偏差(FEM vs EC3) | 偏差(FEM vs vK) |
|---|---|---|---|---|---|
| σ_u | 2.155e8 Pa | 1.184e8 Pa | 2.747e8 Pa | **82.0%** | **21.5%** |
| Q_u (N/m) | 1.940e6 | 1.060e6 | 2.472e6 | 82.0% | 21.5% |

**保守度符号**：EC3 比 FEM 低 82%（EC3 保守）；von Kármán 比 FEM 高 21.5%（vK 非保守）。

**Honest FAIL**：FEM 与 EC3 偏差 82% > 15% 判据。原因：(1) 粗网格 (nx=10,ny=3) 未收敛；(2) EC3 是设计公式（不捕捉后屈曲强度），FEM 是物理模拟（捕捉后屈曲强度），两者物理含义不同。

### Gate (c/d/e): 待集群

网格收敛 (h∈{b/10,b/20,b/40})、缺陷敏感性 (L/1000→L/200)、失效模式分类 (3 个 l/a) 需要更大网格，本机 120s 限制内无法完成，待 `run_compute` 递交。

### 翼板局部屈曲（公式检查）

| 量 | 值 |
|---|---|
| d (outstand) | 50 mm |
| t_flange | 8 mm |
| d/t | 6.25 |
| σ_cr,flange | 2.041e9 Pa |
| σ_u,flange | 3.55e8 Pa (= σ_y, 短粗翼板) |

## 4. 结果图

（本机时间限制内未生成云图；待集群运行后补充。）

## 5. 注意点（踩坑/局限/适用范围）

1. **EC3 vs FEM 物理含义不同**：EC3 是设计公式（保守，不捕捉后屈曲），FEM 是物理模拟（捕捉后屈曲）。直接比较会高估偏差。
2. **粗网格未收敛**：nx=10,ny=3 的 FEM 结果不可靠；需要 nx≥80,ny≥20 的收敛网格。
3. **等效面外压理想化**：补丁载荷被折算为均匀面外压，未捕捉局部弯曲效应。
4. **SSSS 边界**：筋被理想化为简支边，未捕捉筋的转动约束。

## 6. 误差判定

| 判据 | 数值 | 判据阈值 | 是否通过 |
|---|---|---|---|
| (a) 线性屈曲偏差 | 0.040% | ≤3% | **是** |
| (b) 极限载荷 vs EC3 | 82.0% | ≤15% | **否** (honest FAIL) |
| (b) 极限载荷 vs vK | 21.5% | ≤15% | **否** |
| (c) 网格收敛 GCI | 待集群 | ≤5% | 待定 |
| (d) 缺陷退化率 | 待集群 | ≤20% | 待定 |
| (e) 失效模式 | 待集群 | 定性 | 待定 |

**是否 <3%**：Gate (a) 是 (0.040% < 3%)。Gate (b) 否 (82% > 15%)。

## 7. 接口契约 (interface_contract)

上游 P34153W3-N01 (m34403) 的冰载荷场接口契约：
- payload: JSON dict, keys: `p_nominal` (Pa), `patch_length` (m), `patch_width` (m), `patch_center` ([x,y] m), optional `pressure_field` ({x:[],y:[],p:[][]} Pa)
- units: strict SI
- adapter: `tensorphysics.stiffened_panel.ice_patch_adapter.patch_from_upstream`

## 8. 审计链

- 代码: `src/tensorphysics/stiffened_panel/` (geometry, code_rules, ice_patch_adapter, panel_model, analysis)
- 测试: `tests/test_stiffened_panel.py` (13 tests, all PASS)
- 结果: `/tmp/acc_ab.json` (gates a, b)
- 基线: main (cd6be092)
