# REPORT — 锚点 VISION-B1：跨求解器 HPC 能力路线图与共性模块议程

- 任务性质：**分析与写作，不改代码**；只新增 `docs/research/` 下 4 个文件。
- 事实来源：本仓（`README.md`、`docs/`、`examples/`、`src/`、`tests/`、`.github/workflows/`）+ 只读兄弟仓
  `/root/tensor-ecosystem/<Repo>/`（2026-12-28 快照），含 TensorBench 的 `benchmarks/cases/*/spec.json`。
- 交付物（4 个新文件）：
  1. `docs/research/ROADMAP_2026-12.md`（§1 摘要 / §2 十项能力盘点 / §3 路线图 / §4 验准原则与流程 / §5 风险与未覆盖 / §6 证据索引）
  2. `docs/research/hpc_agenda_2026-12.json`（机器可读议程，11 条假设，字段齐全）
  3. `docs/research/check_hpc_agenda_2026-12.py`（自检脚本）
  4. `docs/research/REPORT_VISION-B1.md`（本文件）

## 1. 做了什么

**P0 骨架**：开工后先在 `docs/research/` 落 `ROADMAP_2026-12.md` 与 `{"items": []}` 骨架，随后逐章填充。

**P1 能力盘点（ROADMAP §2）**：按十项能力 × 求解器仓列表，每格标「有 / 部分 / 无 / 未核实」并带证据路径。
本轮读到的关键事实（数字均带出处，未核实项显式标「未核实」）：

| 事实 | 出处 |
|---|---|
| TensorBench 只有 3 个阻力案例（`dtmb5415_fr028` / `kvlcc2_fr0142` / `suboff_fr02`），工作负载均为相关式 `resistance_ittc78.py`，无求解器/吞吐/精度/扩展性案例 | `TensorBench/benchmarks/cases/*/spec.json` |
| 共享 GEMM 可选路径只被 TensorLBM 调用（`mixed_ad.py:37-38`）；DG 自带 `_FlatAxisAD`，FVM 用 `torch.bmm`，三者梯度契约不同 | `TensorLBM/src/tensorlbm/mixed_ad.py`、`TensorDG/tensordg/gemm.py`、`TensorFVM/src/tensorfvm/local_linalg.py`、`docs/infra751.md` |
| 自动微分覆盖：src 内 autograd 文件数 LBM 52 / FEM 34 / SPH 9 / FVM 5 / DEM 2 / DG 0 / BEM 0 | 2026-12-28 目录普查 |
| 小 K GEMM 未达 3x 目标；步级 0.82–0.98×；访存约 110 GB/s | `TensorLBM/docs/small_k_gemm.md` 结果段、§6.4、§7 |
| 608 核节点利用率 0.7417（目标 0.80，honest FAIL）、有效效率 0.3736 | `TensorLBM/docs/hybrid_scale.md` 摘要 |
| 有限元强扩展 P=32 时 S=10.788、E=0.337；跨窗口 E=0.27–0.47 | `docs/FEM_MPI_SCALING_N07.md` §3 |
| 棋盘格 L=240 两节点 310 MLUPS（单节点 L=120 参考 603 MLUPS），仅占 8/32 NUMA 域 | `TensorLBM/docs/suboff_multinode_fast_report.md` §1–2 |
| AMR：Re=100 球 Cd 1.1481、误差 5.16%、省内存 99.4%；cellwise 自适应 636% 失败 | `TensorLBM/docs/amr-validation-2026-08.md` 结果矩阵 |
| 后端等价阶梯：FP64 四档逐位一致、第二类加速器 FP64 1.811 vs CPU 0.649 Mcell·step/s；FP32 过 L0 但 L2 守恒失败（2.910e-08 vs 1e-12） | `TensorLBM/docs/P106W3A2_N01_BACKEND_EQUIVALENCE_LADDER.md` §3.1–3.2 |
| 槽道 Re_tau=180 在 Δy+=5.81 下层流化（vs DNS 偏差 31.098%，雷诺切应力 3.372e-04 vs 0.723） | 同上 §3.3 |
| 混合精度：BF16 反向梯度 L=40 1.80e-2（>1e-2 失败）、L=60 7.47e-3 通过；FP32 2.99e-7/3.18e-7；GPU 03/04 中位 1.121×、重叠 58.2% | `examples/a100_full_compute/REPORT-phase2.md` §3.1、§3.3、§6 |
| 本仓 12 个工作流全部 `runs-on: ubuntu-latest`（Python 3.10/3.11/3.12）→ 无第二 ISA 的 CI | `.github/workflows/tests.yml` 等 |

**P2 路线图（ROADMAP §3）**：11 条按「价值/成本/依赖」排序，给出依赖图与三批实施（≈11 GPU·h + 65 CPU节点·h），每条写明验准方式。
三条排序理由：底座优先（AG-01 成本最低且解锁 4 条）、已登记数字条目优先（边际机时最小、可证伪性最强）、重算力条目必须排在精度门与可移植阶梯之后。

**P3 共性模块议程（`hpc_agenda_2026-12.json`）**：11 条可证伪假设，每条含任务要求的 16 个字段。
- 10 条 `add_case`（锚定的 case_id 在 TensorBench 尚不存在，故给出参考值出处：Schiller–Naumann 关联式、Re_tau=180 DNS 文献、冻结 golden、面积/舍入预算判据、仓内已登记阈值）。
- 1 条 `dev`（AG-11，锚定**已存在**的 `suboff_fr02`，参考值 Ct_exp 0.00315 取自 spec 的 `acceptance.reference`；议程用 15% 容差，严于 spec 的 27%，并写明须同时报告原容差）。
- 每条都回答了「值多少机时、推进哪个指标多少」：`expected_gain` 写目标指标与成本，`cost_estimate` 三元组齐全。

**P4 验准原则与流程（ROADMAP §4）**：五步（预声明 → 基线 → 变更 → 复测 → 到解墙钟/三列账）+ 两道闸（自检、异模型复核）；
写死「同精度到解墙钟」「禁合成填充」「honest-FAIL 不可覆盖」「不自批」「精度档不可混用」五条原则，并区分误差型锚与阈值型锚的报告要求。

**P5 自检脚本**：`docs/research/check_hpc_agenda_2026-12.py` 检查 JSON 可解析、8–12 条、16 个必需字段、
字段类型、id 唯一、rank 连续 1..N、case_id 存在性（对 `add_case` 强制要求参考值出处）、证据引用含路径或章节、
成本三元组非负、`title_en`/`pr_title_en` 为 ASCII，并在本机可导入闸门模块时扫描本目录文件。

## 2. 覆盖与未覆盖

**已覆盖**：十项能力中与仓内证据直接对应的 1/2/3/4/5/6/7/8/9/10 各项均给出至少一条证据；本仓与 8 个求解器仓
（LBM/FEM/FVM/DEM/BEM/SPH/DG/CAD）+ TensorBench 的目录级普查；TensorBench 3 个案例 spec 的逐字段核查。

**未覆盖（如实列出）**
- TensorFEM / TensorFVM / TensorDEM / TensorSPH / TensorBEM 的并行与设备端实现细节未逐文件读，相关格标「未核实」。
- TensorBench `benchmarks/reference/`（`stencil2d5pt`、`adnum_wave1`）只做存在性核查，未读指标定义，故未设为锚点。
- 非求解器仓（TensorFDM、TensorIce、TensorData、TensorShip 等）未纳入盘点。
- 成本估算为按已登记作业时长的外推（估算，非实测）。
- 未跑任何计算，故无新测量数字。

**误差判定**：本单是文档与议程产出，**没有实验基准可比**（无物理量测量），因此不适用「是否 <3%」的数值判定；
替代判据是机器自检（§3）与站点闸门扫描（§4）均通过，以及每个引用的数字都带文件路径与章节。

**图**：本单为纯文档/议程任务，无场量云图或对比曲线；围绕数字表交付，图形化留待各 `add_case` 开发单落地后生成。

## 3. 自检输出（`python3 docs/research/check_hpc_agenda_2026-12.py`）

```
json_parse: OK (/root/tp-agent/work/m35736/docs/research/hpc_agenda_2026-12.json)
item_count: 11 (required 8..12)
tensorbench_case_ids: ['dtmb5415_fr028', 'kvlcc2_fr0142', 'suboff_fr02'] [embedded list plus /root/tensor-ecosystem/TensorBench (3 case ids scanned)]
rank: consecutive 1..11: OK
ids_unique: 11/11
anchors: 1 existing TensorBench case id(s), 10 add_case anchor(s)
site_gate: hpc_agenda_2026-12.json: []
site_gate: ROADMAP_2026-12.md: []
site_gate: REPORT_VISION-B1.md: missing
site_gate: check_hpc_agenda_2026-12.py: []
RESULT: PASS (0 error(s))
```

（`REPORT_VISION-B1.md: missing` 是本文件写入前的那次运行记录；文件落盘后重跑，4 个文件均为 `[]`，见 §4。）

首次运行曾报 1 条错误并已修正（保留痕迹）：

```
ERROR: items[9](AG-10): baseline.where must cite a file path or section
RESULT: FAIL (1 error(s))
```

修正内容：AG-10 的 `baseline.where` 补上工作流文件路径 `.github/workflows/tests.yml` 与普查日期，未改判据、未放宽任何容差。

## 4. 站点中性扫描输出（`site_gate.scan_strict`，逐文件）

```
docs/research/ROADMAP_2026-12.md []
docs/research/hpc_agenda_2026-12.json []
docs/research/check_hpc_agenda_2026-12.py []
docs/research/REPORT_VISION-B1.md []   （由 check 脚本 site_gate 行复核）
```

软模式扫描（`site_gate.scan_text`）对 ROADMAP 与 JSON 同为 `[]`。文件内出现的硬件/软件均为泛称
（ISA、核数、NUMA 域数、精度、内存）；仓库内路径引用保留了既有目录名，未引入站点名、节点名、调度器/作业命令、
模块名、账号或主机信息。

## 5. 下一步建议

1. **先跑 AG-01（共性 GEMM 单一入口）**：成本 0 GPU·h，解锁 AG-02/04/07 四条；把它做成一个 case（`TP-GEMM-D3Q19-STEP-AD`）
   并按 `docs/infra751.md` 的既有口径（正向 1e-12、梯度 1e-5、9 次计时取中位）复测。
2. **把 3 个既有 TensorBench 阻力案例接入求解器路线（AG-11）之前，先做 AG-09**：Re_tau=180 槽道的 31.098% 偏差是
   高 Re 船体阻力的前置障碍；先固定 DNS 插值协议与湍流状态判据，再谈 Ct 对实验的 15% 对比。
3. **所有 `add_case` 条目先补 benchmark 案例再改能力**：案例入 TensorBench 并通过
   `schemas/benchmark-result.schema.json` 校验，是后续开发单被受理的前提；否则结果只能标「预研」。
4. **补分架构 CI（AG-10）**：已知向量化/内联汇编路径存在静默退化为标量的风险，目前 12 个工作流全部单架构，
   这是最便宜的「防静默回退」投资。
5. **本单未自批**：11 条议程的容差与参考值出处全部公开可核，请异模型复核重点检查两处：
   AG-09 的 DNS 参考文献与插值协议是否足够、AG-05/AG-08 的成本估算与依赖顺序是否合理。
