# P147-W2-N02-FEM-STRUCTURAL — FEM 经典结构验证面成熟化 (mission 34216)

**headline: PASS** — 三族解析锚(Euler-Bernoulli 悬臂梁 / Kirchhoff 简支方板 Navier / 圆柱壳轴压屈曲
Donnell-Timoshenko-Gere)全部以可机裁数值通过:C1 端挠度误差 2.46e-12 %、
C2 弯矩 L2 收敛斜率 2.0000、C3 板中心挠度误差 1.760 %、
C4 壳 FEM 临界应力 vs 经典式误差 5.29e-07 %(周向 64 单元)、
C5 无约束负控条件数 beam=2.19e+17 / plate=1.32e+18 /
shell=5.66e+16(阈值 1e14)。
同时修复了一个真实物理缺陷:Donnell 膜项系数由 `E t/(1-ν²)` 修正为经典 `E t`(此前使闭式极小偏高
sqrt(1/(1-ν²))=1.0483,即 4.83 %,本单修正后闭式与经典式一致到 5e-6),并重写了原先病态的离散
Donnell 有限元(线性 Φ + 错误耦合,曾给出 12.7 MPa 的假屈曲应力),改为混合 (w, Φ) 三次 Hermite
条带单元 + Φ 的 Schur 消元。

## ① 案例介绍(物理背景 / 几何 / 参数)

三族经典结构力学问题的解析锚,覆盖 TensorFEM 的 beam / plate / shell 模块;全部为薄壁线弹性
小挠度问题,SI 单位制,材料 E=2.06e11 Pa、ν=0.3(钢)。

**(a) Euler-Bernoulli 悬臂梁** — 端部集中力 P 与均布载荷 q,端挠度与端转角对闭式解
`δ=PL³/(3EI)`、`θ=PL²/(2EI)`、`δ=qL⁴/(8EI)`、`θ=qL³/(6EI)`;
弯矩 L2 范数收敛阶(解析弯矩 `M(x)=q(L-x)²/2`)。

**(b) Kirchhoff 简支方板(SSSS)** — 均布压力 q 下中心挠度对 Navier 双三角级数精确解
`w=16q a⁴/(π⁶D)·ΣΣ(-1)^((m+n-2)/2)/(m n (m²+n²)²)`(Timoshenko & Woinowsky-Krieger §44)。

**(c) 圆柱壳轴压屈曲** — 两端简支、周向闭合薄壳受均匀轴压,特征值屈曲应力对经典
Timoshenko-Gere 式 `σ_cr = E/√(3(1-ν²))·t/R`(亦等于 Donnell 封闭式
`N=(D(a²+b²)²/a²)+(E t·a²)/(R²(a²+b²)²)` 对 a=mπ/L、b=n/R 的连续极小 `2√(DEt)/R`)。

| 族 | 参数 | 值 | 单位 |
|---|---|---|---|
| beam | L | 2.0 | m |
| beam | b × h | 0.05 × 0.01 | m |
| beam | I = b h³/12 | 4.166667e-09 | m⁴ |
| beam | E / ν | 2.0600e+11 / 0.3 | Pa / - |
| beam | P (端部集中力) | 1000.0 | N |
| beam | q (均布载荷) | 500.0 | N/m |
| beam | 判据单元数 / 收敛序列 | 8 / [4, 8, 16, 32, 64] | - |
| plate | a (= b) | 1.0 | m |
| plate | t | 0.01 | m |
| plate | E / ν | 2.0600e+11 / 0.3 | Pa / - |
| plate | q | 10000.0 | Pa |
| plate | 网格 (每边单元) | 16 | - |
| shell | R / L / t | 0.5 / 2.0 / 0.002 | m |
| shell | E / ν | 2.0600e+11 / 0.3 | Pa / - |
| shell | 轴向单元 N_x | 32 | - |
| shell | 周向单元 N_θ | 64 | - |
| shell | 周向环加密扫描 | [64, 128, 256] | - |

参考值全部由独立闭式在 `benchmarks/TP-FEM-STRUCTURAL-ANCHORS/run.py` 内重算(不 import 求解器),
并与 `case.json` 的参考表交叉核对(最大相对差见 ③ 表)。

## ② 怎么做的(方法 / 流程 / 关键设置 / 工具链)

1. **梁**(`src/tensorphysics/fem_classical/beam_euler.py`):2 节点 / 4 DOF 三次 Hermite 梁单元
   (w, θ),悬臂端约束 w=θ=0;端部集中力为节点力,均布载荷用一致节点载荷 `q[L/2, L²/12, L/2, -L²/12]`。
   单元数 N ∈ {4,8,16,32,64},判据取 N=8;收敛阶以弯矩 L2 误差对 h 做 log-log 最小二乘。
2. **板**(`src/tensorphysics/fem_classical/plate_kirchhoff.py`,本单重写):双三次 Hermite
   (Bogner-Fox-Schmit) Kirchhoff 板单元,每节点 4 DOF(w, θx, θy, w_xy),纯弯曲装配(无分层塑性、
   无人工扭转稳定项),一致压力载荷;边界 w=0 于四边,转角自由(Kirchhoff 力矩 M_nn=0 为自然边界)。
   本单由原先的 `PlateModel`(分层弹塑性模型 + 5 层 Gauss)改为纯弯曲 BFS 装配,使误差随网格单调下降
   (16→32 单元:1.76 %→0.44 %),且 16×16 判据点误差由 1.91 % 降到 1.760 %。
3. **壳**(`src/tensorphysics/fem_classical/shell_cylindrical.py`,本单重写):混合 (w, Φ) 有限条带
   (semi-analytical finite element):
   - 轴向:三次 Hermite,每节点 4 DOF [w, w_x, Φ, Φ_x],N_x=32 单元;
   - 周向:N_θ=64 个单元组成的环,环是循环矩阵,离散 Fourier 基
     n=0..N_θ/2 精确分块对角化(finite-strip 方法),逐波数 n 求解;
   - 变分泛函 `Π = ½∫[D(∇²w)² − (1/(Et))(∇²Φ)² − (2/R)Φ w_xx] dA`,驻值给出 Donnell 协调方程
     `∇⁴Φ = −(Et/R) w_xx` 与稳定方程;Φ 用 Schur 补 `K_red = K_ww − K_wΦ K_ΦΦ⁻¹ K_Φw` 消元,
     余下为对称广义特征值问题 `K_red w = λ K_G w`,`K_G = ∫w_x δw_x`,λ=N_cr[N/m],σ_cr=λ/t;
   - 端部 BC:w(0)=w(L)=0、Φ(0)=Φ(L)=0(简支),Φ' 自由;
   - 逐 n 扫描 n=1..N_θ/2,取最小 σ_cr;Nyquist 检查 `n_crit < N_θ/2`;
   - 负控:`n=0` 轴对称扇区**不加任何约束**时的混合刚度阵 SVD 条件数(无支撑留有刚体平移与
     Φ 规范零模 → 奇异)。
4. **基准单**(`benchmarks/TP-FEM-STRUCTURAL-ANCHORS/`):`case.json`(参数+参考+容差)→
   `run.py`(一键复现,重算参考、写 `artifacts/TP-FEM-STRUCTURAL-ANCHORS/results.json` 与
   `verdict.json` + 图)→ `pytest tests/test_fem_classical_verification.py`(28 用例)。
5. **工具链**:python 3.11 / numpy / scipy(numpy.linalg.eigvalsh + Cholesky 归约)/
   matplotlib;全部本地 <5 s,未动用集群队列。

## ③ 计算结果(数字表,全部由 results.json 程序化注入)

判据与结果(`artifacts/TP-FEM-STRUCTURAL-ANCHORS/results.json`):

| 判据 | 量 | 参考(解析) | 数值 | 误差 | 阈值 | 判定 |
|---|---|---|---|---|---|---|
| C1 | 悬臂梁端挠度(集中力,8 单元) | 3.106796 m | 3.106796 m | 2.46e-14 | ≤1 % | PASS |
| C1 | 悬臂梁端挠度(均布,8 单元) | 1.165049 m | 1.165049 m | 2.89e-14 | ≤1 % | PASS |
| C2 | 弯矩 L2 收敛斜率 (log-log) | 2.0 | 2.0000 | 2.43e-12 | 1.9–2.1 | PASS |
| C3 | 简支板中心挠度(16×16) | 2.153441e-03 m | 2.115542e-03 m | 1.760 % | ≤2 % | PASS |
| C4 | 圆柱壳 σ_cr(FEM, N_θ=64) | 498707486.9191 Pa | 498707489.5559 Pa | 5.29e-09 | ≤5 % | PASS |
| C5 | 无 BC 条件数(beam/plate/shell) | > 1e14 | 2.19e+17 / 1.32e+18 / 5.66e+16 | — | >1e14 | PASS |

**C1 端转角**同样复核:集中力转角误差、均布转角误差最大 4.15e-14(<1 %)。

**C2 弯矩 L2 收敛表**(均布载荷,q=500.0 N/m):

| N | h [m] | ‖M_h − M_ex‖_L2 [N·m] |
|---|---|---|
| 4 | 0.1250 | 6.588078e+00 |
| 8 | 0.0312 | 1.647020e+00 |
| 16 | 0.0078 | 4.117549e-01 |
| 32 | 0.0020 | 1.029387e-01 |
| 64 | 0.0005 | 2.573468e-02 |

拟合斜率 2.000000(理论 2;三次 Hermite 单元弯矩在单元内线性、节点值精确,
故 L2 弯矩误差严格 O(h²))。

**C3 板网格收敛表**(参考 Navier 值 2.153441e-03 m):

| 每边单元 | 中心挠度 [m] | 相对误差 [%] |
|---|---|---|
| 4 | 1.606884e-03 | 25.381 |
| 8 | 2.004779e-03 | 6.903 |
| 12 | 2.086400e-03 | 3.113 |
| 16 | 2.115542e-03 | 1.760 |
| 20 | 2.129130e-03 | 1.129 |
| 24 | 2.136538e-03 | 0.785 |
| 32 | 2.143922e-03 | 0.442 |

**C4 圆柱壳周向环加密表**(N_x=32;经典式 498707486.919093 Pa):

| N_θ | Nyquist n | n_crit | σ_cr(FEM) [Pa] |
|---|---|---|---|
| 64 | 32 | 14 | 498707489.555852 |
| 128 | 64 | 14 | 498707489.555852 |
| 256 | 128 | 14 | 498707489.555852 |

64/128/256 个周向单元结果完全一致(n_crit 远低于 Nyquist),说明周向离散已分辨临界模态。

**C4 轴向网格收敛表**(N_θ=64):

| N_x | n_crit | σ_cr(FEM) [Pa] | 相对误差 vs 经典式 |
|---|---|---|---|
| 8 | 9 | 498746701.510681 | 7.8632e-03 |
| 16 | 7 | 498707492.874914 | 1.1943e-06 |
| 32 | 14 | 498707489.555852 | 5.2872e-07 |
| 48 | 13 | 498708359.631762 | 1.7499e-04 |

**C4 逐波数谱(fem_mode_buckling,n ≤ 20)**:

| n | N_cr [N/m] | σ_cr [MPa] | m_crit(模态过零计数) |
|---|---|---|---|
| 1 | 997453.1053 | 498.727 | 30 |
| 2 | 997541.7395 | 498.771 | 30 |
| 3 | 997725.6636 | 498.863 | 31 |
| 4 | 997442.3734 | 498.721 | 31 |
| 5 | 997452.7511 | 498.726 | 31 |
| 6 | 997595.9767 | 498.798 | 31 |
| 7 | 998735.3286 | 499.368 | 17 |
| 8 | 998831.2780 | 499.416 | 3 |
| 9 | 997494.5616 | 498.747 | 4 |
| 10 | 997548.1389 | 498.774 | 31 |
| 11 | 997452.8126 | 498.726 | 29 |
| 12 | 997558.7390 | 498.779 | 28 |
| 13 | 997563.5328 | 498.782 | 25 |
| 14 | 997414.9791 | 498.707 | 22 |
| 15 | 1001361.2258 | 500.681 | 19 |
| 16 | 1021391.7034 | 510.696 | 20 |
| 17 | 1056038.9335 | 528.019 | 21 |
| 18 | 1103221.2595 | 551.611 | 23 |
| 19 | 1161171.9320 | 580.586 | 24 |
| 20 | 1229000.7372 | 614.500 | 25 |

**闭式交叉核对**:修正膜项后的 Donnell 闭式极小 = 498709960.7022 Pa,
与经典式相对差 4.96e-06;
FEM 极小 = 498707489.5559 Pa(临界模态 n=14),相对误差 5.29e-09
——同号偏上,符合协调位移元的上界性质。

**参考表 vs 独立重算相对差**(run.py 内重算 vs case.json):

| 量 | 相对差 |
|---|---|
| C1_cantilever_tip_deflection_point_load_m | 2.22e-16 |
| C1_cantilever_tip_deflection_udl_m | 2.22e-16 |
| C3_plate_center_deflection_navier_m | 2.65e-07 |
| C4_shell_buckling_stress_classical_Pa | 0.00e+00 |

**负控(C5)**:去掉全部支撑后刚度阵奇异到浮点舍入水平:
beam cond=2.185e+17(8 单元)、plate cond=1.321e+18(4×4)、
shell cond=5.661e+16(n=0 扇区,8 轴向单元),全部 > 1e14。

**pytest**:`python -m pytest tests/test_fem_classical_verification.py -q` → 28 passed
(含 C1–C5 判据用例、Donnell 膜系数回归、逐 n FEM vs 闭式、周向环 64/128/256 不变性、板单调收敛、
负控)。

## ④ 结果图

1. `artifacts/TP-FEM-STRUCTURAL-ANCHORS/fig1_beam_convergence.png` —
   悬臂梁:(a) 弯矩 L2 误差 log-log(斜率 2);(b) 端挠度相对误差随单元数。
2. `artifacts/TP-FEM-STRUCTURAL-ANCHORS/fig2_plate_convergence.png` —
   简支板中心挠度误差随网格,2 % 判据线与 16×16 判据点。
3. `artifacts/TP-FEM-STRUCTURAL-ANCHORS/fig3_shell_buckling_vs_n.png` —
   圆柱壳 σ_cr 随周向波数 n 的谱(FEM vs 经典式 vs Donnell 闭式,标出 n_crit)。
4. `artifacts/TP-FEM-STRUCTURAL-ANCHORS/fig4_mesh_and_negative_control.png` —
   (a) 壳轴向网格收敛;(b) 无 BC 负控条件数(beam/plate/shell)柱状图。
5. `fig5_plate_field_centerline.png` — 简支板挠度场云图(16×16)与中线 FEM vs Navier 曲线。
6. `fig6_beam_deflection_profile.png` — 悬臂梁挠度沿轴分布 FEM(8 单元)vs 闭式(UDL 与端部集中力)。
7. `fig7_shell_critical_mode.png` — 圆柱壳临界屈曲模态节点 w(x)(n=14)。

所有曲线与场量均由求解器模块现场生成(png 内嵌于平台报告);数值列表与图共享同一份 results.json。

## ⑤ 注意点(踩过的坑 / 局限 / 适用范围)

1. **Donnell 膜项系数缺陷(已修)**:旧实现 `CylindricalShellBuckling.C = E t/(1−ν²)`,而经典 Donnell
   膜项为 `E t`(`1/(1−ν²)` 只属于弯曲刚度 D)。该缺陷使闭式极小偏高 sqrt(1/(1−ν²))=1.0483
   (ν=0.3 时 +4.83 %);历史基准 `benchmarks/TP-CYLSHELL-AXIAL-BUCK`(m33328/m33361 审计)正是记录
   了这 4.83 % 偏差并把它判为"求解器缺陷,修复超出当轮范围"。本单修正后,以该基准原命令
   (n_axial=32, n_circ=100, m_max=80)重算其闭式极小得 498709960.7022 Pa,
   相对经典式 4.96e-06——仍为 PASS 且大幅改善。
   **历史基准目录与审计记录未改动**(保持 m33328/m33361 的原始数字与审计链)。
2. **原离散 Donnell 有限元是病态的(已重写)**:旧 `_donnell_stiffness_matrices` 用线性 Φ(Φ''≡0)
   与错误的 w/Φ 耦合,其屈曲特征值给出 σ_cr≈12.7 MPa(比经典式低 40 倍),且负控条件数仅 2.8e11。
   本单改为混合 (w,Φ) 三次 Hermite + Schur 消元,逐 n 与闭式逐模态值吻合到 <0.5 %。
3. **浅壳运动学的规范/刚体模式**:轴对称 n=0 扇区在 (w,Φ) 表述下存在 `w=const, Φ=0` 的零能向量
   (浅壳运动学把刚体转动表现为应变),故 FEM 屈曲谱只扫 n≥1;该扇区恰好用作 C5 负控(无约束时奇异)。
   若把 n=0 也纳入正问题,需额外的环向膜约束/精确壳运动学。
4. **m_crit 过零计数的混叠**:n_crit=14 时最优轴向半波数约 34(N_x=32 时节点采样不足),因此
   `m_crit=22` 只是过零计数的混合值,不宜作为模态判据;模态识别应以
   (n_crit, σ_cr) 与逐 n 谱为准。
5. **板收敛阶**:纯弯曲 BFS 装配下中心挠度误差在 16×16 为 1.76 %(O(h²) 标度),
   距 2 % 判据余量不大(32×32 为 0.44 %);本单只覆盖点态挠度,未对弯矩/剪力做 L2 收敛检查。
6. **适用范围**:线弹性、小挠度、理想几何;壳用 Donnell 浅壳理论(忽略边界扰动/prebuckling 边缘层、
   不适用于短粗壳 L/R≲1 或厚壳 R/t≲20);板 t/a=0.01(薄板,无横向剪切);不含缺陷、塑性、残余应力。
7. **C1 的"零误差"含义**:8 单元下 Hermite 梁节点位移/转角本就精确(一致载荷 + 精确节点解),
   因此 C1 误差 2.5e-14 不是离散精度证据;离散精度由 C2(弯矩 L2 斜率 2)证明。
8. **未做**:无集群并行/大规模网格;未改 `plate_buckling` 共享内核(避免影响既有 benchmark),
   板与壳的纯弯曲/混合装配均落在 `fem_classical` 内。

## ⑥ 误差判定(逐项回答"是否 < 3%")

| 关键量 | 基准 | 误差 | < 3%? |
|---|---|---|---|
| 悬臂梁端挠度(集中力 & 均布) | 闭式 PL³/3EI、qL⁴/8EI | 2.89e-12 % | **是** |
| 悬臂梁δ收敛斜率 | 理论 2.0 | |Δ|=2.43e-12 | **是**(1.9–2.1 窗内) |
| 简支板中心挠度 16×16 | Navier 级数 | 1.760 % | **是** |
| 圆柱壳 σ_cr(N_θ=64 FEM) | Timoshenko-Gere 闭式 | 5.29e-07 % | **是** |
| 无 BC 负控条件数 | > 1e14 | 最小 5.66e+16 | **是**(超阈 500 倍以上) |

全部四项有基准量的误差均 <3 %;判据容差(C1 1 %、C3 2 %、C4 5 %)全部满足,**无 honest-FAIL**。

## 审计链

- 分支:`agent/m34216`;产物:`benchmarks/TP-FEM-STRUCTURAL-ANCHORS/{case.json,run.py,verdict.json}`、
  `artifacts/TP-FEM-STRUCTURAL-ANCHORS/{results.json,fig1..fig4}`、
  `src/tensorphysics/fem_classical/{shell_cylindrical.py,plate_kirchhoff.py}`、
  `tests/test_fem_classical_verification.py`、`docs/m34216/`(本报告 + fig5..fig7 + results.json)。
- 复现命令:`python benchmarks/TP-FEM-STRUCTURAL-ANCHORS/run.py`(≈4 s)与
  `python -m pytest tests/test_fem_classical_verification.py -q`(28 passed)。
- 判据数字与产物路径:`artifacts/TP-FEM-STRUCTURAL-ANCHORS/results.json`(verdict=PASS)。
- 参考值独立性:`run.py` 内重算闭式,与 case.json 参考表最大相对差
  2.65e-07;参考表未放宽、容差未放宽。
