# 张量系列跨求解器 HPC 能力路线图与共性模块议程（2026-12 → 2027-Q1）

> 锚点：**VISION-B1**｜仓库：TensorPhysics｜性质：**文档 + 机器可读议程，不改代码**
> 议程正文：`docs/research/hpc_agenda_2026-12.json`（11 条可证伪假设）；自检：`docs/research/check_hpc_agenda_2026-12.py`
> 姊妹单 VISION-A1（TensorBench 侧）从「基准验准」看同一批差距；本单从「跨求解器的工程与高性能能力」看。
> 事实来源只认两处：本仓文件 + `/root/tensor-ecosystem/<Repo>/` 只读兄弟仓（2026-12-28 快照）。
> **口径**：文中每个数字都带「文件路径#章节/表名」；无出处的数字不写，查不到的写「未核实」。
> **性质**：本议程是**可证伪假设清单**，不是承诺；HONEST-FAIL 是合法结局。

---

## 1. 摘要（三句话）

1. **共性模块层太薄**：矩阵乘（GEMM）与它的反向在三仓各写一遍，且只有 TensorLBM 一处可选地调用本仓 `tensorphysics.mixed_vjp`（`TensorLBM/src/tensorlbm/mixed_ad.py:37-38`）；自动微分在 7 个求解器里覆盖为 7/7 不齐（src 内 `autograd|requires_grad` 文件数：TensorLBM 52、TensorFEM 34、TensorSPH 9、TensorFVM 5、TensorDEM 2、TensorDG 0、TensorBEM 0，2026-12-28 目录普查）。
2. **性能证据已真实但分散、且有多处 HONEST-FAIL**：小 K GEMM 未达 3x 目标（`TensorLBM/docs/small_k_gemm.md` 结果段）；608 核节点利用率 0.7417 未达 0.80（`TensorLBM/docs/hybrid_scale.md` 摘要）；强扩展效率 P=32 仅 0.337（`TensorPhysics/docs/FEM_MPI_SCALING_N07.md` §3）；Re_tau=180 槽道在 Δy+=5.81 下层流化（`TensorLBM/docs/P106W3A2_N01_BACKEND_EQUIVALENCE_LADDER.md` §3.3）。这些失败是最值钱的路线图输入。
3. **基准面几乎空**：TensorBench 只有 3 个阻力案例，且都跑相关式工作负载 `resistance_ittc78.py`（`TensorBench/benchmarks/cases/*/spec.json` 的 `workload.command`），**没有任何求解器吞吐 / 网格收敛 / 精度档 / 扩展性案例**。因此 11 条议程里 10 条是 `add_case`（先补基准案例，再谈改进），1 条 `dev` 锚在既有 `suboff_fr02`。

---

## 2. 能力盘点（十项能力 × 求解器仓）

评级：**有** = 有实现且有可复现证据；**部分** = 有实现但覆盖/精度/规模受限；**无** = 未找到实现；**未核实** = 本轮未读到证据。
「已知性能数字」只列本轮在文件中读到的，均带到解墙钟（s）或带宽/吞吐。

| # | 能力 | TensorLBM | TensorFEM | TensorFVM | TensorDEM / SPH / BEM / DG | 已知性能数字（出处） |
|---|---|---|---|---|---|---|
| 1 | 共性 GEMM（设备无关、可微、单一来源） | **部分**：`src/tensorlbm/gemm_step.py` 自带矩阵 + `small_k_gemm.c` (C+OpenMP，SVE 快路径)；`mixed_ad.py:37-38` 可选 `tensorphysics.mixed_vjp` | 未核实（稀疏装配为主，未找到共用的矩阵乘入口） | **部分**：`src/tensorfvm/local_linalg.py` 用 `torch.bmm`、`sparse_linalg.py` 另起，梯度契约不同（`TensorPhysics/docs/infra751.md` 审计表） | DG **部分**：`tensordg/gemm.py` 自带 `_FlatAxisAD`；DEM/SPH/BEM 未核实 | 小 K 核 vs 框架 `torch.matmul`：0.67–1.82×；45.7M 元胞 fp32 下 1.50–1.82×；1.69M/5.7M 下 0.67–1.21×；步级 0.82–0.98×（148 线程，分裂形式）；访存约 110 GB/s（`TensorLBM/docs/small_k_gemm.md` 结果段与 §6.4/§7） |
| 2 | 自动微分端到端覆盖 | **部分**：52 个 src 文件含 autograd；SUBOFF 形状参数可微，但 FP32 路径偏差 0.4–18%（`TensorLBM/docs/suboff_ad_fp32_gradient.md` §1） | **部分**：34 个 src 文件；拓扑优化有 torch 路径（`src/tensorphysics/topology_optimization/simp/torch_path.py`） | **部分**：5 个 src 文件 | DG 0 / BEM 0（无）；SPH 9、DEM 2（部分） | 一阶混合 VJP 契约：FP64 正向 1e-12、梯度 vs 中心差分 1e-5（`docs/infra751.md` Interpretation）；共享 VJP 集成测试覆盖 LBM 与 DG 的 packed/split/RK4 三种步（同处） |
| 3 | 自适应加密（AMR） | **部分**：`amr2d/`、`amr_block.py`、`amr_capability_contract.py`（fail-closed 契约）、`turbulence/` 下的嵌套壳 | **部分**（几何侧在别仓）：本仓 `src/tensorphysics/adaptive_fem/` 为 T3/CST 平面弹性 h-细化（ZZ/SPR 指示器 + Rivara 二分），**仅 2D**（`docs/ADAPTIVE_FEM_ZZ_HREFINEMENT.md` §1–2） | 未核实 | 未核实 | Re=100 球：3 级嵌套壳 Cd 1.1481，误差 5.16%（Schiller–Naumann 参考 1.0917），省内存 99.4%；均匀 R16 误差 4.45%；cellwise 自适应 636% 失败；checkpoint/resume 逐位一致（`TensorLBM/docs/amr-validation-2026-08.md` 结果矩阵） |
| 4 | GPU kernel（设备核 DSL / 原生核） | **部分**：仓内设备核 DSL 脚本 `benchmarks/triton_fused_bwd_validation.py`、`benchmarks/bench_gpu_core_path.py`；体素化分箱核 `src/tensorlbm/_voxel_kernels.py`（`docs/benchmarks/voxel_accel_benchmark.md`） | 未核实 | 未核实 | 未核实 | 本仓 GPU 全算力示范：03/04 并行加速中位 1.121×（区间 1.076–1.447），03 吞吐 52.89 算例/s、01 64.24 算例/s，峰值 402 MiB，3.16 J/算例，双流重叠 58.2%；稀疏 GEMM 小内核启动受限，占内核时间 25%（小档）/58%（中档）→ 下一轮措施（`examples/a100_full_compute/REPORT-phase2.md` §0、§3.1） |
| 5 | 大核数 CPU 节点（NUMA 分片 + 线程绑定） | **部分**：NUMA 域作为 worker，队列守恒调度；`docs/hybrid_scale.md` §1 | 部分（复用上层调度）；`examples/a100_full_compute/cpu/` 有按域布局 `--numa-layout fem=10,train=3,eval=3` | 未核实 | 未核实 | 608 核 Armv9 / 16 NUMA 域：整轮利用率 0.7417（0.7362–0.7456），稳态 0.7827，有效效率 0.3736，空闲时隙 0.018（`TensorLBM/docs/hybrid_scale.md` 摘要）；CPU 节点编排 0.09 算例/s vs GPU 18.3 算例/s，利用率按 /proc/stat 仅 0.010（`examples/a100_full_compute/REPORT-cpu-node.md` 对照表）；构建对比：两套框架构建线程数 37 vs 24、是否有 OMP 绑核（`TensorLBM/docs/cpu_build_compat_matrix.md` §1） |
| 6 | GPU 之外的加速器可移植 | **部分**：三级等价阶梯 L0/L1/L2 已建，含第二类加速器后端；`src/tensorlbm/hetero_equivalence.py` | 未核实 | 未核实 | 未核实 | L0（64³，200 步）：FP64 四档逐位一致；第二类加速器 FP64 1.811 vs CPU fp64 串行 0.649 Mcell·step/s；FP32 通过 L0（偏差 5.084e-05 / 3.621e-05，舍入预算内）但 L2 守恒失败（质量漂移 2.910e-08 vs 判据 1e-12）（`TensorLBM/docs/P106W3A2_N01_BACKEND_EQUIVALENCE_LADDER.md` §3.1–3.2、§3.5） |
| 7 | 混合精度（训练 BF16/FP16、物理 FP64） | **部分**：混合 VJP 仅一阶、仅常左矩阵（`src/tensorphysics/mixed_vjp.py` 文档串；`TensorLBM/src/tensorlbm/mixed_ad.py`） | 部分（在线训练 BF16 autocast、FP32 优化器） | 未核实 | 未核实 | BF16 反向梯度误差：L=8 9.78e-4 ✓、L=40 1.80e-2 ✗（>1e-2 门禁）、L=60 7.47e-3 ✓；FP32 2.99e-7/3.18e-7；FP64 2.88e-8/2.28e-8；正向各精度相对 FP64 差 0.0e+00（`examples/a100_full_compute/REPORT-phase2.md` §3.3、§6）；BF16 autocast 在小网络上更慢（内存受限）（`REPORT-cpu-node.md` 负结果） |
| 8 | 多节点分布式 | **部分**：`docs/suboff_multinode_fast_report.md`（z-slab 分解 + 光晕交换） | **部分**：`src/tensorphysics/fem_parallel/`（域分解装配 + 延迟缩减 PCG），但宿主缺消息传递库，后端为共享内存（`docs/FEM_MPI_SCALING_N07.md` 环境表） | 未核实 | 未核实 | 棋盘格 L=240（3.66e8 元胞）两节点 × 4 worker（32 域中用 8 域）→ 1.18 s/步 = 310 MLUPS；单节点 L=120 参考 603 MLUPS；L=480（2.93e9 元胞）未跑，峰值内存为模型估计约 1.3 TB（`TensorLBM/docs/suboff_multinode_fast_report.md` §1–2）。有限元：N=1002001 DOF，P=32 时 S=10.788、E=0.337、T_comm/T_solve=0.758；跨窗口 E=0.27/0.34/0.37/0.47；3D 64³ P=8 时 E=0.822；并行 vs 串行 rel L2 ≤2.42e-15（`docs/FEM_MPI_SCALING_N07.md` §3） |
| 9 | 湍流 / 壁面闭合 | **部分**：`src/tensorlbm/turbulence/`（Smagorinsky/WALE/Vreman/动态，`docs/ai_turbulence.md`）、`wall_function_common.py`、`rans_common.py`、`docs/WALL_FUNCTION_SURVEY.md`（文献调研） | 未核实 | 未核实 | 未核实 | Re_tau=180 槽道（32×32×64，10000 步，700 样点，Δy+=5.81，Cs=0.1）golden 相对 Re_tau=180 DNS 归一化偏差 31.098%，雷诺切应力峰值 3.372e-04 vs 0.723，判定 `turbulent_state=False`（层流化，honest FAIL）；高 Re SUBOFF（Re=1.32e7）纯层流 cumulant 发散，部署须切 LES 闭合（`TensorLBM/docs/amr-validation-2026-08.md` 摘要） |
| 10 | Agent 可开发性（测试面 / 分架构 CI / 文档） | 测试文件 1479，工作流 18，docs 1186 篇 | 测试 701，工作流 3，docs 781 | 测试 709，工作流 0，docs 526 | DEM 812/3/908；BEM 487/1/721；SPH 484/3/507；DG 384/4/447；CAD 386/20/464 | 本仓：测试文件 472、工作流 12、docs 320（2026-12-28 目录普查）；**12 个工作流全部 `runs-on: ubuntu-latest`**，Python 矩阵 3.10/3.11/3.12（`.github/workflows/tests.yml`）→ 无第二 ISA 的分架构 CI；跨仓 pin 清单见 `docs/infra751.md`（含源码摘要校验） |

**盘点结论（三条）**
- 能力 1/2/7 有一个共同缺口：**共性矩阵乘与其反向没有单一来源**，导致 6 项下游能力（AMR、设备核、可移植、分布式、壁面闭合、基准锚定）都无法用同一份数值契约串联。
- 能力 3/4/5/6/8 都有**真实且已登记的性能数字**，但散落在 10 余份文档里，且 **TensorBench 里没有任何一条承载它们**——这是「补基准案例」优先的理由。
- 能力 10 的「分架构 CI」是唯一可直接在 CI 机器判读的项，且它与已知的回退风险（向量化路径静默退化为标量）直接相关。

---

## 3. 路线图（2026-12 → 2027-Q1，按 价值 / 成本 / 依赖 排序）

排序原则：先做**能把后续所有条目锁到同一数值契约**的底座（1–3），再做**已有真实数字、只缺机器判据**的条目（4–8），最后做**需要新环境或新模型**的条目（9–11）。
每条给出：依赖、验准方式、成本。完整字段（含容差、交付文件、PR 标题）见 JSON。

| 序 | id | 标题（简） | 类型 | 目标仓 | 锚定 case_id | 依赖 | 验准方式（机器判据） | 成本 GPU·h / CPU节点·h / wall·h |
|---|---|---|---|---|---|---|---|---|
| 1 | AG-01 | 共性 GEMM 单一可微入口 | add_case | TensorPhysics | `TP-GEMM-D3Q19-STEP-AD`（新） | 无 | FP64 正向 ≤1e-12；梯度 vs 中心差分 ≤1e-5；步级墙钟比 ≤1.05；9 次计时取中位、每例独立进程（`docs/infra751.md` Interpretation 口径） | 0 / 6 / 16 |
| 2 | AG-02 | 端到端自动微分覆盖 | add_case | TensorPhysics | `TP-AD-SUBOFF-CT-GEOM-GRAD`（新） | AG-01 | 7 个形状参数 FP64 梯度 ≤1%、FP32 ≤1e-3 vs 中心差分（双步长）；正向 ≤1e-12 不变；测试须断言梯度而非仅执行 | 1 / 4 / 24 |
| 3 | AG-03 | 混合精度门（BF16/FP32） | add_case | TensorPhysics | `TP-MIXED-VJP-GATE-L40L60`（新） | AG-01、AG-02 | 每条轨迹：FP64 正向差 0；梯度 ≤1e-2（BF16）/≤1e-5（FP32）；同一门须拒收被故意污染的反向（负对照） | 1 / 1 / 8 |
| 4 | AG-04 | AMR 精度-内存权衡与守恒契约 | add_case | TensorLBM | `TP-AMR-SPHERE-RE100-CD`（新） | AG-01 | Cd 相对误差 ≤3%（参考 1.0917）且省内存 ≥99%；checkpoint/resume 逐位一致；接口守恒检查；缺元数据时契约仍拒证书 | 0 / 8 / 48 |
| 5 | AG-05 | 设备核下沉 FP64 稀疏装配与求解 | add_case | TensorPhysics | `TP-GPU-FP64-SOLVE-THROUGHPUT`（新） | AG-03、AG-07 | 5 对交替串/并行中位加速 ≥1.5×；残差 ≤1e-8；修正误差 ≤1e-7；场对独立求解 ≤1e-7 相对 L2；计时窗内零合成填充 | 6 / 2 / 24 |
| 6 | AG-06 | 大核数节点 NUMA 分片有效效率 | add_case | TensorLBM | `TP-CPU-NODE-NUMA-UTILIZATION`（新） | 无（可并行） | 整轮利用率 ≥0.80 且有效效率 ≥0.45（三档负载）；三列账（利用率/有效效率/浪费）齐；逐窗记录 load；零合成项 | 0 / 12 / 24 |
| 7 | AG-07 | 后端等价性阶梯推广 | add_case | TensorLBM | `TP-BACKEND-EQUIVALENCE-L0L1L2`（新） | AG-01 | ≥3 算子×(CPU+1 非 GPU 加速器)×(FP64/FP32)；L0 舍入预算比 ≤1；FP64 L2 漂移 ≤1e-12；无静默 CPU 回退；负对照被拒 | 2 / 4 / 32 |
| 8 | AG-08 | 多节点强/弱扩展到解墙钟 | add_case | TensorPhysics | `TP-DIST-SCALING-STRONG-WEAK`（新） | 消息传递库可用；AG-05 先落地 | E(32) ≥0.60 跨 ≥3 个负载窗；并行 vs 串行 ≤2.42e-15；棋盘格 L=240 ≥600 MLUPS 且占用 ≥16 个 NUMA 域 | 0 / 16 / 48 |
| 9 | AG-09 | 湍流/壁面闭合剖面保真 | add_case | TensorLBM | `TP-LES-WALLMODEL-CHANNEL-RE180`（新） | AG-07 | 剖面 vs DNS 最大归一化偏差 ≤5%（先固定插值协议）；`turbulent_state=True`；关闭合的负对照仍失败；原 31.098% honest-FAIL 保留 | 0 / 4 / 32 |
| 10 | AG-10 | 分架构 CI + 案例索引 | add_case | TensorPhysics | `TP-CI-ARCH-MATRIX`（新） | 第二 ISA runner | 同提交在 ≥2 ISA 上核心测试全绿；编译探针断言目标 ISA 上走的是向量核而非标量回退；案例索引列出每个锚定 case 状态 | 0 / 2 / 16 |
| 11 | AG-11 | 既有阻力案例接求解器路线（dev） | dev | TensorLBM | `suboff_fr02`（**已存在**） | AG-09 | 求解器 Ct 与 0.00315 相对差 ≤15%（比 spec 原 27% 容差更严，须同时报告原容差）；网格收敛趋势；几何门前置校验 Cb/L/B；双进程复现 | 2 / 6 / 24 |

**路线依赖图**（`A → B` 表示 A 是 B 的前置）

```
AG-01 ──┬─→ AG-02 ─→ AG-03 ─→ AG-05 ─→ AG-08
        ├─→ AG-04
        └─→ AG-07 ─→ AG-09 ─→ AG-11
AG-06（独立）
AG-10（独立，第三批）
```

**批次建议**
- **2026-12 第 1 批**（底座）：AG-01、AG-02、AG-06（可并行）。机时合计 0 GPU·h + 22 CPU节点·h。
- **2026-12 第 2 批**：AG-03、AG-04、AG-07、AG-10。机时 3 GPU·h + 15 CPU节点·h。
- **2027-Q1 第 3 批**（重算力/强依赖）：AG-05、AG-08、AG-09、AG-11。机时 8 GPU·h + 28 CPU节点·h。
- 合计约 **11 GPU·h + 65 CPU节点·h**，墙钟按批串行估算 ≈ 3 周（并行则取决于调度队列）。

**为什么这样排（价值/成本口径）**
- AG-01 成本最低（0 GPU·h）而解锁 4 条后续条目，置顶；AG-06 与 AG-10 不依赖任何代码改动，可并行插空。
- AG-04/AG-07/AG-09 的基线数字已存在且已登记 HONEST-FAIL，**边际机时最小、可证伪性最强**（目标都是把一个已测数字推进一个明确步长）。
- AG-05/AG-08 成本最高，必须排在精度门（AG-03）与可移植阶梯（AG-07）之后，否则「加速」可能只是换精度或换后端的副作用。
- AG-11 排在 AG-09 之后，因为高 Re 船体阻力必须先把湍流闭合与状态判据做出来，否则求解器 Ct 与实验 15% 的对比没有物理依据。

---

## 4. 验准原则与流程（开发单必须照抄这五步）

**原则（不可协商）**
1. **同精度下的到解墙钟**是唯一速度口径；不认峰值相加、不认利用率凑数；禁止合成填充凑工作量（`TensorLBM/docs/hybrid_scale.md` 摘要明确「无任何填充」）。
2. **判据先于动手**：容差、比较器、参考值出处必须在预声明里写死；超 15% 的实验误差视为不可接受（甲口径），spec 里更宽松的阈值只作为附加报告列，不作为放宽用法。
3. **零手抄**：报告里每个数字由程序从结果 JSON 注入；失败样本原样保留、不覆盖（honest-FAIL 不可覆盖）。
4. **不自批**：执行者只陈述事实；通过与否由异模型复核 + 平台门决定。
5. **精度档不可混用**：物理场用 FP64，训练可用 BF16/FP16；凡声称加速，必须由 AG-03 的门证明「同精度」或明确标注精度变化的账。

**流程（五步 + 两道闸）**
```
① 预声明   ── 写 case_id / metric / reference_value / tolerance / comparator / source
              并声明成本上限（gpu_h, cpu_node_h, wall_h）；未通过预声明的 delta 不受理
② 基线     ── 在变更前，用同一作业、同一环境、同一负载窗测一次基线（A），
              记录 load、pin（提交号 + 源码摘要），至少 9 次计时取中位
③ 变更     ── 最小改动；若改动触及算子/边界条件，须另附守恒或残差证据
④ 复测     ── 同作业 A/B 交替（≥5 对），报中位与区间；
              数值门（FP64 正向、残差、守恒）与精度门（梯度 vs 中心差分）同时跑
⑤ 到解墙钟 ── 主报「到解墙钟」（time-to-solution）或「三列账」
              （利用率 / 有效效率 / 浪费），并附机器时间账（核数 × 墙钟）
闸 A（自洽）── 自检脚本 + 报告六要素；缺门的数据直接判 HONEST-FAIL，不解释
闸 B（异模型复核）── 另一模型按同一 case 重跑并独立复算；
              复核结论与执行者自述分离入账；复核必须给出 approve / approve-with-notes /
              request-changes / escalate 之一
```

**口径细则（按各条目的锚类型）**
- **误差型锚**（`abs_rel_diff<=`，如 AG-02/03/04/09/11）：参考值为解析解、文献实验值或冻结 golden；报告必须写「是否 <15%」以及「是否 <该项容差」两个答案。
- **阈值型锚**（`>=` / `<=`，如 AG-05/06/08/10 与 AG-07 的预算比）：判据是带工况条件的门槛，报告必须附上工况（负载窗、线程/NUMA 布局、精度、引脚），否则不算证据。
- **add_case 型条目**：第一个交付物是 benchmark 案例本身（spec.json + 参考值出处），案例入 TensorBench 并通过 `schemas/benchmark-result.schema.json` 校验后，才允许开始能力开发；case 未入账前，能力改动的结果只能标「预研」。

---

## 5. 风险、未覆盖与局限（如实）

**未覆盖（本轮没读/没做的）**
- TensorFEM / TensorFVM / TensorDEM / TensorSPH / TensorBEM 的**分布式与加速器**实现：只做了文件层面普查与两处文档（`docs/infra751.md` 审计表、`docs/FEM_MPI_SCALING_N07.md`），未系统读其并行与设备代码 → 表中标「未核实」。
- TensorFDM/TensorIce/TensorData/TensorShip 等非求解器仓未列入十项能力盘点。
- TensorBench 的 `benchmarks/reference/`（`stencil2d5pt`、`adnum_wave1`）**只做了存在性核查**，未读其指标定义，因此议程未把它们当作锚点（可作为后续 add_case 的参考实现来源）。
- 未跑任何计算（本单只做分析与写作）；所有数字来自仓内已登记文档。

**已知风险**
1. **绝对值受共享主机污染**：多份文档记录了共享节点 load average 波动（如 `docs/FEM_MPI_SCALING_N07.md` §3 逐行 load 344–367、重复离散度最高 1.75；`TensorLBM/docs/hybrid_scale.md` 提到队列行为而非代码问题）→ 因此第 4 章把「同作业 A/B 交替 + 多窗」写进流程。
2. **硬件计数器权限**：计数器类指标曾被宿主权限挡住，只留下时间线导出（`examples/a100_full_compute/REPORT-phase2.md` §5）→ 重算力条目必须保留计时诊断。
3. **站点信息中性**：本文件与 JSON 只用泛称（ISA、核数、NUMA 域数、精度、内存），具体硬件与站点信息不进仓；`docs/research/check_hpc_agenda_2026-12.py` 在可导入本机闸门模块时会自动扫描本目录 4 个文件。
4. **预算假设**：全部机时估算按「文档已登记的单次作业时长」外推，属估算而非承诺；AG-05/08 的 GPU·h 估算依赖 5 对交替 A/B 的实测时长，未核实。

---

## 6. 证据索引（本路线图引用的主要文件）

| 主题 | 文件#章节 |
|---|---|
| 共性 GEMM / 小 K 核 / 步级墙钟 | `TensorLBM/docs/small_k_gemm.md`（结果段、§1、§6.4、§7）；`TensorLBM/src/tensorlbm/gemm_step.py` |
| 共享混合 VJP 与跨仓集成契约 | `docs/infra751.md`（审计表、Interpretation）；`src/tensorphysics/mixed_vjp.py`；`tools/verify_shared_vjp.py`；`tools/verify_mixed_vjp_mpi.py` |
| 自动微分精度取证 | `TensorLBM/docs/suboff_ad_fp32_gradient.md`（§1–2） |
| GPU 全算力 / 混合精度 / 计数器限制 | `examples/a100_full_compute/REPORT-phase2.md`（§0、§3.1、§3.3、§5、§6）；`examples/a100_full_compute/benchmark.json` |
| CPU 节点 / 过程级利用率局限 | `examples/a100_full_compute/REPORT-cpu-node.md`（尺度阶梯、优化轮、对照表、负结果） |
| 大核数节点利用率三列账 | `TensorLBM/docs/hybrid_scale.md`（摘要、§1） |
| 构建兼容矩阵与线程/绑核差异 | `TensorLBM/docs/cpu_build_compat_matrix.md`（§1–2） |
| 后端等价性阶梯 L0/L1/L2 | `TensorLBM/docs/P106W3A2_N01_BACKEND_EQUIVALENCE_LADDER.md`（§2、§3.1–3.5） |
| AMR 验证矩阵与契约 | `TensorLBM/docs/amr-validation-2026-08.md`（摘要、结果矩阵）；`TensorLBM/src/tensorlbm/amr_capability_contract.py` |
| 有限元自适应细化 | `docs/ADAPTIVE_FEM_ZZ_HREFINEMENT.md`（§1–2） |
| 有限元域分解与扩展性 | `docs/FEM_MPI_PARALLEL_DECOMPOSITION.md`；`docs/FEM_MPI_SCALING_N07.md`（环境表、§3） |
| 多节点棋盘格 | `TensorLBM/docs/suboff_multinode_fast_report.md`（§1–2） |
| 湍流/壁面闭合库存与调研 | `TensorLBM/docs/ai_turbulence.md`；`TensorLBM/docs/WALL_FUNCTION_SURVEY.md` |
| CI 与测试面 | `.github/workflows/tests.yml` 及本仓 12 个工作流；`docs/research/` 目录 |
| 基准案例现状 | `TensorBench/benchmarks/cases/{dtmb5415,kvlcc2,suboff}/spec.json`；`TensorBench/benchmarks/workloads/resistance_ittc78.py`；`TensorBench/schemas/benchmark-result.schema.json` |
