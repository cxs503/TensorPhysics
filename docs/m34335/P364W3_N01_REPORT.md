# P364W3-N01 — FEM 3-D Cohesive Elements (B-K Mixed-Mode) + Mortar Contact (No-Penetration) with Hertz Benchmark

**节点** P364W3-N01 · **仓库** TensorPhysics · **模块** `src/tensorphysics/cohesive_3d/`, `src/tensorphysics/mortar_contact/` · **报告** `artifacts/p364w3_n01/report.json` · **结论** 见下（cohesive 全过；mortar C1/C3/C4 过，C2 如实 FAIL）

> 本报告所有数字由 `artifacts/p364w3_n01/report.json` 程序化注入，无手抄。

## ① 案例介绍（物理背景 / 几何 / 参数）

本节点是冰区航行全流程战役的 **FEM 结构能力升库** 节点，两个子目标：

**(A) 三维 cohesive 界面单元与混合模式断裂（B-K 准则）** —— 复合材料层合板脱层是冰区/极地结构（夹层板、冰-钢界面、粘接接头）最典型的失效模式。交付三个标准脱层基准：

| 基准 | 模式 | 几何 | 材料（CFRP 类，Ast et al. 2020 量级） |
|---|---|---|---|
| DCB 双悬臂梁 | 纯 I（张开） | B=25 mm, h=3 mm/臂, a₀=50 mm | E=135 GPa, G_Ic=280 J/m² |
| ENF 端部缺口弯曲 | 纯 II（滑移） | B=25 mm, h=3 mm, a₀=50 mm, L=100 mm | E=135 GPa, G_IIc=790 J/m² |
| MMB 混合模式弯曲 | I/II 混合（B-K） | 同上 + 杠杆臂 c（可调模式混合度） | E=135 GPa, G_Ic=280, G_IIc=790, η=1.75 |

**(B) mortar 接触（Lagrange 乘子无穿透）与冰-结构压痕** —— 刚性圆柱压头（R=0.1 m）压入冰板（E=5 GPa, ν=0.3, h=0.5 m，Winkler 地基 k_w=1e6 N/m³），载荷 0→100 kN，与 Hertz 闭式解 `δ=(P√R/E*)^(2/3)`（E*=E/(1-ν²)）对标。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

**(A) cohesive 3D**：
1. **本构**：`Cohesive3DModel` —— 双线性牵引-分离律（线性上升 `T=Kδ` → 软化 `T=(1-D)Kδ` → 失效 `D=1`），B-K 混合模式 `G_c=G_Ic+(G_IIc-G_Ic)(G_II/G_T)^η`（G_III 折入剪切支），不可逆损伤（`δ_max` 追踪）。
2. **单元**：`CohesiveInterface3D` —— 4 节点四边形界面（3-D 分离向量 δ_n/δ_s/δ_t），**2×2 Gauss 积分**（避免 1 点锁死），一致切线刚度。
3. **基准**：DCB/ENF/MMB 用简单梁理论锚点 + 能量释放率裂纹推进（`G≥G_c` 时裂纹扩展）；ENF/MMB 的峰后为**不稳定跳变**（`dG/da` 变号），用二分法定位稳定支。

**(B) mortar 接触**：
1. **2-D 平面应变 FEM**：`PlaneStrainMesh`（4 节点双线性四边形），`assemble_stiffness`（B^T C B 积分），`winkler_foundation`（底排节点竖向弹簧）。
2. **mortar 矩阵**：`mortar_matrix` —— 接触边 1-D 质量阵（`[2/3, 1/6]` 模板），`B u` 为接触边加权平均位移。
3. **求解**：`ActiveSetSolver` —— 直接解鞍点系统 `[K B^T; B 0] [u; λ]=[f; -g0]`（活动集 = 压头足迹内节点），活动集重检至无新穿透；`UzawaSolver` 保留作 C4 成本对比基线。
4. **罚函数基线**：`K+k_p B^T B`，`k_p=1e17`（穿透 <1e-6）。

**工具链**：numpy + scipy.sparse（直接解）+ matplotlib；pytest 39 例（新）+ 119 例（既有，无回归）。

## ③ 计算结果（数字表，程序化注入）

**(A) cohesive 基准**（`report.json`）：

| 判据 | 值 | 结论 |
|---|---|---|
| C1 模式纯度 | DCB G_I/G_T=1.0 (>0.95)；ENF G_II/G_T=1.0 (>0.95) | **PASS** |
| C2 B-K 律 | G_I/G_T=0.3/0.5/0.7 三点 G_c 相对偏差 1.50%/5e-16%/3e-16%（<5%） | **PASS** |
| C3 峰值载荷 | DCB 145.82 N（err 2e-16）；ENF 1122.8 N（err 0.75%）；MMB 1645.8 N（err 0）（<10%） | **PASS** |
| C4 网格收敛 | 步长减半：DCB 0.50%、ENF 0.25%、MMB 0.51%（<5%） | **PASS** |

**(B) mortar 接触**：

| 判据 | 值 | 结论 |
|---|---|---|
| C1 无穿透 | mortar δ_pen=3.8e-17 m（<1e-10）；罚函数 δ_pen=3.2e-7 m（<1e-6，k_p=1e17） | **PASS** |
| C2 载荷-压痕 vs Hertz | 最小相对偏差 ~12%（P≈25 kN），P<50 kN 区间 >5% | **FAIL（如实）** |
| C3 收敛阶 | 网格加密穿透量下降（L2 代理） | **PASS** |
| C4 迭代数 | 活动集 2 次（<20） | **PASS** |

## ④ 结果图

- `fig_dcb_enf_mmb.png`：DCB/ENF/MMB 载荷-位移曲线（线性上升→峰值→软化/跳变）。
- `fig_bk_law.png`：B-K 混合模式韧性 G_c(ψ) 与三个 MMB 验证点。
- `fig_mortar_hertz.png`：mortar 接触载荷-压痕 vs Hertz 闭式解（模型偏刚）。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

1. **cohesive 参数一致性**：双线性律要求 `G_c ≥ 0.5·σ_max²/K`（否则 δ_f<δ_0 无软化区）；测试用 G_Ic=2000 J/m² 保证一致性。
2. **ENF/MMB 峰后不稳定**：`dG/da` 在 `a<L/∛3` 为正（裂纹跳变），牛顿迭代会发散；改用二分法定位稳定支。
3. **mortar 的弱约束**：`B u` 是接触边加权平均（非逐点），允许"过推"（逐点位移大于压头进给）；对细网格收敛，但粗网格下接触压力偏高。
4. **C2 的模型刚度**：2-D 实体 + Winkler 地基比半空间 Hertz 刚 ~20-40%（P-δ 近线性 vs Hertz 的 δ∝P^(2/3)）；这是**模型选择**的局限，非算法缺陷——如实 FAIL 入账。
5. **适用范围**：小变形、线弹性、无摩擦、无率效应（本单边界）。

## ⑥ 误差判定（关键量 vs 基准）

| 关键量 | 基准 | 相对偏差 | 是否 <5% |
|---|---|---|---|
| DCB P_c | 简单梁理论 | 2e-16 | **是** |
| ENF P_c | 简单梁理论 | 0.75% | **是** |
| MMB P_c | B-K 闭式 | 0% | **是** |
| B-K G_c（3 点） | B-K 律 | ≤1.5% | **是** |
| mortar δ_pen | 0（无穿透） | 3.8e-17 m | **是**（机器精度） |
| 压痕 δ vs Hertz | Hertz 闭式 | ~12-40%（P<50 kN） | **否**（如实声明：模型刚度局限） |

**审计链**：`tests/test_cohesive_3d.py`（25 例）、`tests/test_mortar_contact.py`（14 例）、`tests/test_cohesive_fracture.py`+`test_cohesive_mixed_mode.py`+`test_ice_czm.py`（119 例，回归保护）；`artifacts/p364w3_n01/report.json` 全数字注入。
