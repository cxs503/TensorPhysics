# REVIEW — 锚点 RV-VISION-B1：2026-12 跨求解器 HPC 路线图与议程 异模型独立复核

- 复核对象（main，只读，未改动）：`docs/research/hpc_agenda_2026-12.json`（11 条）、`docs/research/ROADMAP_2026-12.md`、`docs/research/REPORT_VISION-B1.md`、`docs/research/check_hpc_agenda_2026-12.py`
- 复核性质：异模型独立复核；执行者不自批。判定口径：PASS / FIX / DUPLICATE / DROP。
- 去重依据：the platform benchmark-case ledger snapshot of 2026-12-28（只读快照，789 条；仓内只引用 case code 与 phase）。
- 新颖性依据：兄弟仓只读快照。快照时间（origin/main 提交时间）：TensorLBM 2026-12-28T17:05+08:00、TensorDG 2026-12-28T18:20+08:00、TensorBench 2026-12-28T13:59+08:00、TensorPhysics 2026-12-28T17:01+08:00（与被复核工作树 main 同一提交）；**TensorFVM 快照为 2026-11-25T07:42+08:00，落后约一个月**，涉及 TensorFVM 的陈述按该旧快照核对并注明。
- 机器可读判定：`docs/research/review_hpc_agenda_2026-12.json`；台账检索脚本/输出：`docs/research/review_hpc_agenda_2026-12.py` / `docs/research/review_hpc_agenda_2026-12.ledger.json`；自检：`docs/research/check_review_hpc_agenda_2026-12.py`。

## 0. 判定总表（11 条）

| id | 标题（英） | 目标仓 | 判定 | 一句话理由 |
|---|---|---|---|---|
| AG-01 | One common differentiable GEMM entry shared by TensorLBM, TensorDG and TensorFVM | TensorPhysics | **PASS** | 基线数字全部核实；既有 mixed_vjp 模块真实存在，增量=三仓统一入口+步级墙钟门，非从零新颖性 |
| AG-02 | End-to-end automatic differentiation coverage from shape parameters to drag and stiffness | TensorPhysics | **FIX** | 验收中「FP32 <= 1e-3」未定义参考量（对中心差分还是对 FP64 梯度），按原文不可机器判定 |
| AG-03 | Mixed-precision gate: BF16/FP32 backward admitted only when the FP64 forward is unchanged and the gradient meets the gate | TensorPhysics | **PASS** | 1.80e-2/7.47e-3/2.99e-7/3.18e-7 全部核实；双条件门+负对照+5 次重复，可机器判定 |
| AG-04 | Adaptive mesh refinement: accuracy-memory trade-off and a conservation contract | TensorLBM | **PASS** | 5.16%/99.4%/636% 全部核实；参考值 1.0917 独立复算=1.091731；≤3%@≤1% 内存是真实精度赌注 |
| AG-05 | Device kernels: move the FP64 sparse assembly and collision hot spots into native device kernels | TensorPhysics | **PASS** | 1.121×/58.2%/25%-58% 内核时间占比全部核实；1.5× 高于当前最好对 1.447×，非自证 |
| AG-06 | Large-core CPU node: effective efficiency under NUMA-domain sharding and thread pinning | TensorLBM | **PASS** | 0.7417/0.7827/0.3736/0.018 全部核实；0.80/0.45 为新阈值非反推；禁合成填充显式 |
| AG-07 | Portability beyond the GPU: extend the backend-equivalence ladder to FEM, FVM, DEM and a second accelerator | TensorLBM | **PASS** | 3.908e-11/5.749e-06/1.811/0.649/2.910e-08 全部核实；增量=算子与后端覆盖，非新方法 |
| AG-08 | Multi-node distribution: strong and weak scaling efficiency and time-to-solution | TensorPhysics | **PASS** | S=10.788/E=0.337/2.42e-15/310 MLUPS 全部核实且 E、MLUPS 独立复算一致；注意 FEM 与 LBM 两个子目标须分开报告 |
| AG-09 | Wall model for the Re_tau=180 channel: de-laminarise the golden run and gate against a DNS reference | TensorLBM | **PASS** | 31.098%/3.372e-04/0.723/Δy+=5.81 全部核实；DNS 参考=MKM-1999 已在阶梯文档中锚定，插值协议须写入案例规格 |
| AG-10 | Cross-architecture CI: assert the vectorised kernel path is actually taken on a second ISA | TensorPhysics | **PASS** | 12 个工作流全 ubuntu-latest 直接重数核实；≥2 ISA+路径断言可机器判定，全议程最便宜条目 |
| AG-11 | Wire the three existing TensorBench resistance cases into the solver roadmap (dev on suboff_fr02) | TensorPhysics | **PASS** | suboff_fr02 案例与 Ct_exp 0.00315/27% 容差核实；议程 15% 更严且要求并报原容差；唯一无需拆单的条目 |

**汇总：PASS 10 / FIX 1 / DUPLICATE 0 / DROP 0。** 无条目建议放弃：10 条 add_case 的锚点案例在 TensorBench 均不存在（该仓只有 3 个阻力案例），台账快照中亦无同物理量的 done 案例可复用，故无 DUPLICATE；所有条目假设均可证伪、成本为验准最小集合，故无 DROP。

## 1. 事实核对（维度 E：ROADMAP / REPORT 量化陈述 → 证据）

16 条量化陈述逐条核对，**全部 PASS（有出处且数字一致）**，无「无出处」项：

| # | 陈述 | 判定 | 证据（文件#位置） |
|---|---|---|---|
| 1 | 608 核节点整轮利用率 0.7417 [0.7362–0.7456]、稳态 0.7827、有效效率 0.3736、空闲时隙 0.018 | PASS | TensorLBM/docs/hybrid_scale.md#L16-22, L181, L226 |
| 2 | FEM 强扩展 P=32：t_total 1.003 s、S=10.788、E=0.337、T_comm/T_solve 0.758 | PASS | docs/FEM_MPI_SCALING_N07.md#L68 |
| 3 | 两节点 L=240 约 310 MLUPS；单节点 L=120 基线 603 MLUPS（该基线不在其仓内） | PASS | TensorLBM/docs/suboff_multinode_fast_report.md#L11, L103, L119, L154 |
| 4 | AMR Re=100 球：3 级壳 Cd 1.1481/误差 5.16%/省内存 99.4%；均匀 R16 1.1403/4.45%；cellwise 636% 失败；checkpoint/resume 逐位一致 | PASS | TensorLBM/docs/amr-validation-2026-08.md#L9-13, L22-32 |
| 5 | BF16 反向：L=40 1.80e-2（>1e-2 失败）、L=60 7.47e-3（通过）、L=8 9.78e-4；FP32 2.99e-7/3.18e-7 | PASS | examples/a100_full_compute/REPORT-phase2.md#L93, L96, L119, L134-138 |
| 6 | GPU 03/04 中位加速 1.121×（1.076–1.447）、52.89 vs 64.24 算例/s、峰值 402 MiB、3.16 J/算例、双流重叠 58.2% | PASS | examples/a100_full_compute/REPORT-phase2.md#L76 |
| 7 | 小 K GEMM：步级 0.82–0.98×、核级 0.67–1.82×（45.7M 元胞 fp32 1.50–1.82×）、访存约 110 GB/s、3× 目标未达 | PASS | TensorLBM/docs/small_k_gemm.md#L16-23, L139-202 |
| 8 | Re_tau=180 槽道 Δy+=5.81 下层流化：对 MKM-1999 DNS 偏差 31.098%、峰值 -uv+ 3.372e-04 vs 0.723 | PASS | TensorLBM/docs/P106W3A2_N01_BACKEND_EQUIVALENCE_LADDER.md#L26, L97-103, L204, L211 |
| 9 | 后端等价阶梯：L0 舍入预算 3.908e-11（FP64）、负对照 5.749e-06 FAIL、sdaa_fp64 1.811 vs cpu_fp64 0.649 Mcell·step/s、FP32 过 L0（5.084e-05/3.621e-05）但 L2 守恒失败（2.910e-08 vs 1e-12） | PASS | 同上#L66-72, L84, L123 |
| 10 | 自动微分覆盖（src 内 .py 文件数）：LBM 52 / FEM 34 / SPH 9 / FVM 5 / DEM 2 / DG 0 / BEM 0 | PASS | 本复核直接重数（--include=*.py），与陈述完全一致 |
| 11 | 本仓 12 个工作流全部 runs-on ubuntu-latest（Python 3.10/3.11/3.12） | PASS | 本复核直接重数：12 个文件、13 行 runs-on 全为 ubuntu-latest |
| 12 | TensorBench 只有 3 个阻力案例，工作负载均为相关式 resistance_ittc78.py | PASS | TensorBench/benchmarks/cases/ 目录（dtmb5415/kvlcc2/suboff）+ 各 spec.json 的 benchmark_id 均为 tensorbench.resistance.* |
| 13 | 并行 vs 串行相对 L2 2.42e-15（FEM 弹性补丁 CG） | PASS | docs/FEM_MPI_SCALING_N07.md#L109 |
| 14 | FP64 稀疏 GEMM（csrmm）小内核启动受限：small 档占内核时间 25%、med 档 58% | PASS | examples/a100_full_compute/REPORT-phase2.md#L17 |
| 15 | SUBOFF AD：FP32 偏差 0.4%–18%（短窗更大）、FP64 AD vs FP32 中心差分 0.005%–0.3%、stern_len_mult 21%/23%@L=12 | PASS | TensorLBM/docs/suboff_ad_fp32_gradient.md#L15-22, L45-52 |
| 16 | 共享 GEMM 可选路径仅 TensorLBM 一处调用本仓 tensorphysics.mixed_vjp（mixed_ad.py:37-38） | PASS | TensorLBM/src/tensorlbm/mixed_ad.py（TENSORLBM_VJP_BACKEND=tensorphysics 分支）；本仓 src/tensorphysics/mixed_vjp.py 存在，tests/test_mixed_vjp.py、tests/test_mixed_vjp_cuda.py 存在 |

备注：#10 的普查口径为 .py 文件，按同口径重数一致（若不限 .py，LBM 为 84、FEM 为 61，ROADMAP 未写明口径，属可接受但建议补注）。

## 2. 台账去重与兄弟仓新颖性（D2 / D3）

台账检索脚本 `docs/research/review_hpc_agenda_2026-12.py`（只读快照，关键词打分）输出存 `docs/research/review_hpc_agenda_2026-12.ledger.json`（789 条全量扫描）。判定：

| id | ledger_check | 匹配（code / repo / phase） | sibling_overlap（既有模块，文件路径） |
|---|---|---|---|
| AG-01 | NOVEL | 无（gemm/vjp/differentiable-step 0 命中） | PARTIAL：TensorPhysics/src/tensorphysics/mixed_vjp.py（+tests/test_mixed_vjp.py、test_mixed_vjp_cuda.py、docs/infra751.md）；TensorLBM/src/tensorlbm/gemm_step.py、gemm_collision.py、mixed_ad.py、autograd_path.py、triton_autograd_path.py；TensorDG/tensordg/gemm.py（_FlatAxisAD）+benchmarks/benchmark_gemm_axis.py；TensorFVM/src/tensorfvm/local_linalg.py（torch.bmm）、sparse_linalg.py |
| AG-02 | PARTIAL | CAD-AUTODIFF-GRADCHECK（TensorCAD，done）、CAD-AUTODIFF-GRADCHECK-ORACLE（TensorCAD，parked）——同为「自动微分梯度对解析/复数步校验」模式，但域是 CAD 几何而非求解器形状参数 | PARTIAL：TensorLBM/src/tensorlbm/suboff_ad_shard.py、autograd_path.py、triton_autograd_path.py、autograd_calib.py；TensorPhysics/src/tensorphysics/mixed_vjp.py |
| AG-03 | NOVEL | 无（bf16/vjp 0 命中） | PARTIAL：TensorPhysics/src/tensorphysics/mixed_vjp.py、tests/test_mixed_vjp.py |
| AG-04 | PARTIAL | LBM-SPHERE-DRAG-RE100（TensorLBM，parked）、LBM-SPHERE-DRAG-SN-RE100（TensorLBM，done）、FVM-SPHERE-RE100-DRAG（TensorFVM，parked）——基础球阻力案例已存在；AMR 变体（嵌套壳+守恒契约+≤1% 内存）为新 | PARTIAL：TensorLBM/src/tensorlbm/amr2d/、amr_block.py、amr_capability_contract.py（fail-closed）、turbulence/ 嵌套壳；TensorPhysics/src/tensorphysics/adaptive_fem/（仅 2D，不构成 3D 重叠） |
| AG-05 | NOVEL | 无（throughput/speedup 0 命中） | PARTIAL：TensorPhysics/examples/a100_full_compute/（既有 GPU 基准套件）；TensorLBM/src/tensorlbm/_voxel_kernels.py |
| AG-06 | NOVEL | 无（numa/utiliz 0 命中） | PARTIAL：TensorLBM/docs/hybrid_scale.md（既有整轮测量）、work-conserving 队列 |
| AG-07 | NOVEL | 无（equivalence/backend 仅 2 条噪声命中） | PARTIAL：TensorLBM/src/tensorlbm/hetero_equivalence.py、tests/test_hetero_equivalence.py（既有阶梯，单案例） |
| AG-08 | NOVEL | 无（multinode/mlups 0 命中；「scaling」命中均为 DEM 物理标度律，噪声） | PARTIAL：TensorPhysics/docs/FEM_MPI_SCALING_N07.md、TensorLBM/docs/suboff_multinode_fast_report.md（既有测量） |
| AG-09 | NOVEL | 无（wall model/re_tau/laminaris 0 命中） | PARTIAL：TensorLBM/src/tensorlbm/wall_function_common.py、turbulence/sgs_lbm.c |
| AG-10 | NOVEL | 无 | PARTIAL：TensorPhysics/.github/workflows/（12 个单 ISA 工作流） |
| AG-11 | NOVEL | CAD-ITTC57-FRICTION-LINE（TensorCAD，parked）——CAD 摩擦线案例，非本求解器路线条目的重复 | PARTIAL：TensorBench/benchmarks/cases/suboff/（既有案例，仅相关式工作负载）、benchmarks/workloads/resistance_ittc78.py |

**协调官重点①（AG-01 增量判定）**：兄弟仓确有既有共性 GEMM 模块（TensorPhysics mixed_vjp，一阶 VJP、常左矩阵）与三条求解器侧乘积路径（LBM gemm_step/gemm_collision、DG _FlatAxisAD、FVM torch.bmm）。AG-01 的增量是「三仓统一设备无关入口 + 步级墙钟 ≤1.05 门」，相对既有工作是扩展而非重复，判 PASS 成立。
**协调官重点②（add_case 拆单）**：10 条 add_case 的 target_repo 均非 TensorBench，且 deliverable 字段已把 spec.json 列为兄弟仓文件——单仓 PR 无法同时交付两仓文件，故 10 条全部 wave1.action=split（先 TensorBench 案例规格单，后目标仓实现单）；AG-11 为 dev，单张实现单即可。
**协调官重点③（量化陈述）**：见 §1，16/16 有出处且一致。

## 3. 复算（D1：闭式可算条目，纯 Python）

| 量 | 议程/文档值 | 复算值 | 差异 |
|---|---|---|---|
| Schiller–Naumann Cd(Re=100)=24/Re·(1+0.15·Re^0.687)（AG-04 参考值） | 1.0917 | 1.091731 | 相对差 2.8e-5，一致 |
| AMR L3 壳误差 (1.1481−1.0917)/1.0917 | 5.16% | 5.166% | 一致（舍入） |
| 均匀 R16 误差 (1.1403−1.0917)/1.0917 | 4.45% | 4.452% | 一致（舍入） |
| FEM 强扩展 E(32)=S/P=10.788/32（AG-08 基线） | 0.337 | 0.3371 | 一致 |
| 两节点 MLUPS=3.66e8/1.179 s/1e6（AG-08 子目标基线） | 310 | 310.4 | 一致 |
| AG-11 容差关系：议程 15% vs spec 27% | 更严 | 15<27 | 成立 |

其余条目（AG-01/02/03/05/06/07/09/10）的基线数字均为仓内实测记录（非闭式），按维度 E 逐字核对，见 §1。

## 4. 逐条判定（D3–D6）

完整字段（verdict / reasons / evidence / ledger_check / sibling_overlap / numeric_check / cost_sanity / falsifiability / suggested_fix / wave1）见 `docs/research/review_hpc_agenda_2026-12.json`。要点：

- **成本合理性（D4）**：11 条 cost_estimate 均为「核数×时长」口径的最小验准集合（3 求解器×9 样本、7 参数×2 步长、L∈{8,40,60}×5 重复、P=1..32×≥3 窗口等），无「峰值相加/合成填充」式主张；性能类验收全部绑定精度门与到解墙钟。全部 ok。
- **可证伪性（D5）**：10 条验收可机器判定；**AG-02 的 FP32 子判据缺参考量，不可机器判定 → FIX**（suggested_fix：在案例规格与验收文本中显式定义 FP32 参考——「FP32 梯度 vs FP64 下计算的中心差分」或「FP32 梯度 vs 同次运行 FP64 梯度」，并写明比较器与步长；FP64 判据不动）。AG-08 的 MLUPS 子目标与 FEM 扩展门混在同一条验收里，均可判定，但要求报告时两个工作负载分开给子判定（已写入该条 note，非阻塞）。
- **结构可行性（D6）**：prerequisites 无环（AG-01→AG-02/03/07、AG-02→AG-03、AG-03→AG-05、AG-07→AG-09、AG-05→AG-08 均为单向）；10 条 add_case 需拆「TensorBench 规格单 + 目标仓实现单」两步（见 §2 重点②）；AG-11 单步 dev。

## 5. 自检输出（`python3 docs/research/check_review_hpc_agenda_2026-12.py`）

```
json_parse: OK (review_hpc_agenda_2026-12.json)
reviewed: OK (points at the agenda JSON)
ids_1to1: OK (11/11)
ledger_output: OK (11 items, snapshot entries=789)
RESULT: PASS (0 error(s))
```

## 6. 结论

- **总体判定**：议程质量高——16/16 量化陈述有出处且一致，10/11 条可直接进入 wave-1 建单（其中 10 条 add_case 按「规格单→实现单」两步走），1 条（AG-02）需先补 FP32 参考定义再建单；0 条重复、0 条建议放弃。
- **推荐 wave-1 顺序**：AG-10（最便宜，防静默回退）→ AG-01（底座，解锁 AG-02/03/07）→ AG-03（精度门，解锁 AG-05）→ AG-11（既有案例，边际机时最小）→ AG-04（精度赌注，独立）；AG-02 修复后与 AG-01 同批；AG-05/06/07/08/09 按依赖序随后。
- **给 owner 的建议（≤3 条）**：
  1. 把「add_case 必拆两单（TensorBench 规格 + 目标仓实现）」写进议程约定，避免后续开发单跨仓交付失败。
  2. AG-02 的 FP32 判据补参考定义后再建单；其余 10 条可按本判定直接建单。
  3. 台账快照中 LBM-SPHERE-DRAG-SN-RE100 已 done：AG-04 的 AMR 案例规格应显式引用该基础案例，避免重复设计球阻力基线。
