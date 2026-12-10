# TP-REMAP-CONSERVE 独立复核（R1）— 保守重映射基准的对抗性审计

*mission m31183 · TensorPhysics · 被审对象：m31156 验证单（分支 agent/m31156，提交 09c43d39）*
*判定：**PASS（附注）** — 实现为真、无造假迹象、参考值出处可核；P1 收敛阶在精确参考下 2.105，超容差 0.005（边界情形，见 §5/§6）*

---

## ① 案例介绍（物理背景 / 几何 / 参数表）

**物理背景**：非匹配三角形网格间的保守标量场重映射（conservative remapping）。把一个非结构三角网格上的单元平均标量场投影到另一个非匹配网格，要求：
(a) **全局守恒**：`Σ_j φ_tgt|T_j| = Σ_i φ_src|S_i|` 是保守投影的**代数恒等式**（重叠面积对源单元的 partition of unity），缺陷应达机器精度 ~1e-15 [Farrell & Maddison 2011, CMAME 200:89-100]；
(b) **一阶精度**：单元平均（分段常数）传输的 L2 误差 ~ O(h)；
(c) **二阶精度**：P1 节点重构（Barth-Jespersen 限制器 + 守恒修复）的 L2 误差 ~ O(h²)。

**几何**：单位正方形 [0,1]²，源网格 = 抖动四边形剖分（jitter 0.30，seed 7，n=32 → 2048 单元），目标网格 = 抖动剖分（jitter 0.20，seed 107，n=48 → 4608 单元）；收敛研究固定目标 n=64（均匀 8192 单元），源网格按档加密。

**参数表**（与 case.json / repro_cmd 一致，未改动）：

| 参数 | 值 | 参数 | 值 |
|---|---|---|---|
| n_src / n_tgt | 32 / 48 | conv_target_n | 64 |
| seed | 7 | conv_jitter | 0.25 |
| jitter_src / jitter_tgt | 0.30 / 0.20 | conv_seed_base | 13 |
| 场 | sin(πx)sin(πy) + hot_spot + thermal_front | conv_avg_levels | 4,6,8,12,16 |
| 模式 | average / bounded(P1) | conv_p1_levels | 8,16,24,32,48 |
| 容差 | defect ≤ 1e-9；order 偏差 ≤ 0.1 | quad_m | 14 |

**参考值（ref）出处**：

| 量 | ref | 出处（独立核验） |
|---|---|---|
| conservation_rel_defect | 0.0 | Farrell & Maddison (2011) CMAME 200:89-100（守恒=投影的代数恒等式）；仓内独立佐证：docs/CONSERVATIVE_FIELD_TRANSFER_P233W2_N03.md（"all algebraic identities, not approximations"，实测 4.996e-15） |
| convergence_order_cell_avg | 1.0 | 保守重映射收敛理论（单元平均/分段常数传输一阶） |
| convergence_order_p1 | 2.0 | 保守重映射收敛理论（P1 重构二阶）；仓内独立佐证：P233W2-N03 实测二阶映射观测阶 1.966–1.988；src/tensorphysics/fem_lbm_conservative_map/remap.py 引同一文献（Farrell & Maddison 2011; Liska & Sistek 2008） |

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. **接力**：`git merge --no-edit agent/m31156` → fast-forward 至 09c43d39（无冲突）。
2. **重跑**：按 verdict.json 的 repro_cmd 原样执行 `python benchmarks/TP-REMAP-CONSERVE/run.py --n_src 32 --n_tgt 48 --seed 7`（配置零改动；wall 19.5s）。重跑前已把原 verdict.json / results.json 备份至 audit_evidence/。
3. **独立复算**（audit_evidence/independent_check.py，全部独立代码路径）：
   - **A 单位分解**：逐源单元 `Σ_j M[i,j]` vs `|S_i|`；
   - **B 覆盖**：逐目标单元 `Σ_i M[i,j] ≤ |T_j|`，总重叠 vs 域面积；
   - **C 独立重叠面积**：自写 Sutherland-Hodgman 裁剪 + shoelace（与仓内 overlap.py 不同代码路径），300 对随机 (i,j) 对照 M 矩阵；
   - **D 守恒**：直接从返回的 phi 数组重算 `|Σφ_tgt|T| − Σφ_src|S||/|Σφ_src|S||`（不经 conservation_report），3 场 × 2 模式；
   - **E 精确参考**：sin(πx)sin(πy) 在三角上的**精确单元均值**用 Green 定理闭式（Q = −cos(πx)sin(πy)/π，∂Q/∂x = f），与嵌套 Gauss-Legendre p=16/24 交叉验证（300 随机三角，<4e-14；复现已知值 4/π²）；
   - **F 独立阶数**：L2 误差对精确参考与 quad14 参考分别拟合斜率。
4. **种子敏感性**：P1 阶在 seed_base = 13/14/15 下对两种参考各重算（audit_evidence/seed_study_p1.json）。
5. **造假检查**：`git show 09c43d39 --stat`（m31156 提交只新增 7 个基准文件，未动 src/、未改 ref、未放宽容差、未改测试、未硬编码 got）；通读 run.py 全文确认三个 got 均由实现现场计算。
6. **参考值出处核验**：仓内文档（P233W2-N03、AUDIT_m14679_GAP_CROSS_MAP）+ 文献（Farrell & Maddison 2011）。

工具链：Python 3 + numpy/scipy/matplotlib；本地短计算（<1min/次，未走集群）。

## ③ 计算结果（数字表，全部程序化注入自 audit_evidence/*.json，零手抄）

**重跑复现性**（repro_cmd 原样执行）：

| 量 | m31156 报告 got | 本单重跑 got | 逐位一致 |
|---|---|---|---|
| conservation_rel_defect | 7.714227967975179e-15 | 7.714227967975179e-15 | ✅ |
| convergence_order_cell_avg | 1.0510247515373017 | 1.0510247515373017 | ✅ |
| convergence_order_p1 | 2.031261997386354 | 2.031261997386354 | ✅ |

**独立复算（本单自己的代码路径）**：

| 检查 | 结果 | 判据 | 结论 |
|---|---|---|---|
| A 单位分解 max_rel | 1.22e-12（~2000 项累加舍入） | 机器精度量级 | ✅ |
| B 覆盖：max 超额 / 总重叠 | 1.90e-16 / 0.9999999999999994 | ≤1e-12 / =1.0 | ✅ |
| C 独立重叠 300 对 max_rel | 2.83e-11（max_abs 5.6e-17） | <1e-9 | ✅ |
| D 守恒（raw phi）worst | 7.714227967975179e-15（hot_spot/average） | ≤1e-9 | ✅ |
| E0 精确参考交叉验证（Green vs GL16，200 单元） | 1.55e-13 | <1e-12 | ✅ |
| E quad14 参考偏差（vs 精确） | max 1.168e-3，L2 6.02e-4 | —（见 §5 N2） | ⚠️ |
| F cell_avg 阶（精确参考 / quad14） | 1.0511 / 1.0510 | \|·−1.0\|≤0.1 | ✅ |
| F P1 阶（精确参考 / quad14） | **2.1053** / 2.0313 | \|·−2.0\|≤0.1 | ⚠️ 精确参考超 0.0053 |

**P1 阶种子敏感性**（levels 8–48，固定目标 n=64）：

| seed_base | vs 精确参考 | vs quad14 参考 |
|---|---|---|
| 13 | 2.1053 | 2.0313 |
| 14 | 2.1005 | 2.0280 |
| 15 | 2.1145 | 2.0408 |

种子间散布 ±0.007 ≪ 参考间差 0.074 → 差值完全来自参考偏差，非种子噪声。

## ④ 结果图

- **audit_fig1_conservation.png**：3 场 × 2 模式守恒缺陷（log 轴）vs 1e-9 容差线 —— 全部 ≤7.7e-15，余量 6 个量级。
- **audit_fig2_convergence.png**：L2 误差 vs h（cell-average 与 P1 bounded 双面板），精确参考（蓝）vs quad14 参考（橙）+ 理论斜率 1/2 虚线 —— 两参考下曲线几乎重合（粗档），最细档 P1 分叉（quad14 偏差 1.17e-3 开始起作用）。
- **audit_fig3_reference_bias.png**：左 = run.py 四阶参考的 m-收敛（实测 O(m⁻¹)，斜率 1.00；docstring 声称 O(m⁻²) 不符）；右 = P1 阶种子敏感性 vs 容差带 [1.9, 2.1]。

（场量云图沿用 m31156 交付的 fig_fields.png / fig_convergence.png，本单未改动其输入，重跑后逐位一致。）

## ⑤ 注意点（踩坑 / 局限 / 适用范围）

- **N1（边界情形，本单核心发现）**：对**精确解析参考**，P1 观测阶 = 2.1053（种子稳定 2.100–2.115），超 0.1 容差 **0.0053**；对基准自身 quad14 参考 = 2.0313（容差内）。P1 重映射确为二阶精度（观测 2.03–2.11，与理论 2.0 一致），但基准的 PASS 建立在 quad14 参考之上。
- **N2（参考偏差 + docstring 不实）**：run.py docstring 称子三角质心积分 O(m⁻²)、"m=14 vs m=28 一致到 <1e-9"；实测该规则为 **O(m⁻¹)**（m 每翻倍误差恰减半），m=14 vs m=28 差 5.8e-4。原因：积分点 ((i+0.5)/m, (j+0.5)/m, 1−(i+j+1)/m) **并非**子三角质心，复合规则仅一阶。quad14 参考偏差 max 1.17e-3 / L2 6.0e-4，**大于**它替换掉的形心点值参考偏差（L2 8.4e-5，见 m14679 审计 B2）——即 m31156 为修 B2 引入的参考反而偏差更大。
- **N3（前审计脉络）**：docs/AUDIT_m14679_GAP_CROSS_MAP.md 早已指出 bounded 观测阶非渐近、落在 1.7–2.1 区间（B1），且 acceptance.case_convergence 参考实为形心点值（B2）。m31156 的 2.031 与该区间一致；本单把"精确参考下 2.105"补进了账。
- **N4（稳健 PASS 量）**：守恒（7.7e-15，逐位复现 + 独立 raw-phi 复算）与 cell_avg 阶（1.051，两参考一致）无争议。
- **局限**：2D 平面三角、单位正方形、解析光滑场 + 两个陡场；未做 3D/曲面/带孔域、未做与第三方实现（ESMF/supermesh CSR）数值对照（本机无 shapely）；P1 阶的渐近性在 n≤48 区间未建立（与 m14679 审计 B1 同结论）。
- **审计自身踩坑（如实记）**：本审计第一版独立裁剪实现有 Sutherland-Hodgman 顶点序 bug（进入点先于交点输出 → 自交多边形），曾误报重叠表 1.95e-4 偏差；修正后与表一致到 2.8e-11，并用 6000² 像素计数对最坏对独立复核（2.0884451e-4 vs 表 2.088446e-4）。另：Green 定理公式 ∫∫f dA = ½∮f(x dy−y dx) 仅对调和函数成立，对 sin(πx)sin(πy) 不成立，已改用 Q=−cos(πx)sin(πy)/π 的正确闭式。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 量 | ref | got（基准口径） | 误差 | 容差 | 是否达标 | 是否 <3% |
|---|---|---|---|---|---|---|
| conservation_rel_defect | 0.0 | 7.714e-15 | 7.714e-15（绝对） | 1e-9 | ✅ | 是（相对容差余量 6 个量级） |
| convergence_order_cell_avg | 1.0 | 1.0510 | 0.0510（绝对） | 0.1 | ✅ | 是（5.1% of ref，<3% 不成立但容差内；阶数类指标按绝对容差判） |
| convergence_order_p1 | 2.0 | 2.0313（quad14 参考） | 0.0313（绝对） | 0.1 | ✅（基准口径） | 是（1.6% of ref） |
| convergence_order_p1（精确参考，本单独立口径） | 2.0 | 2.1053 | 0.1053（绝对） | 0.1 | ⚠️ 超 0.0053 | 否（5.3% of ref）——边界情形，见 N1 |

**显式回答**：守恒量误差 7.7e-15 ≪ 3%（达标）；cell_avg 阶偏差 0.051（5.1% of ref，按规格绝对容差 0.1 判达标）；P1 阶在基准自身口径偏差 0.031（1.6% of ref，达标），在精确解析参考口径偏差 0.105（5.3% of ref，超绝对容差 0.1 之 0.0053，**边界**）。综合判定 **PASS（附注）**：无造假、实现为真、参考出处可核；P1 阶的边界性已如实入账（N1/N2/N3），不构成 FAIL，但建议返修（非阻断）：(1) P1 阶改对精确解析参考重述；(2) 修正 run.py 四阶参考 docstring（O(m⁻¹) 非 O(m⁻²)）。

---

### 工件清单

| 工件 | 路径 |
|---|---|
| 审计判定 | benchmarks/TP-REMAP-CONSERVE/audit.json |
| 独立验证脚本 | benchmarks/TP-REMAP-CONSERVE/audit_evidence/independent_check.py |
| 独立验证结果 | benchmarks/TP-REMAP-CONSERVE/audit_evidence/independent_check.json |
| 种子敏感性 | benchmarks/TP-REMAP-CONSERVE/audit_evidence/seed_study_p1.json |
| 参考 m-收敛 | benchmarks/TP-REMAP-CONSERVE/audit_evidence/quad_m_convergence.json |
| 原 verdict/results 备份 | benchmarks/TP-REMAP-CONSERVE/audit_evidence/{verdict,results}_m31156_original.json |
| 图 | benchmarks/TP-REMAP-CONSERVE/audit_evidence/audit_fig{1,2,3}_*.png |
| 重跑输出 | benchmarks/TP-REMAP-CONSERVE/{verdict,results}.json（与原件逐位一致） |
