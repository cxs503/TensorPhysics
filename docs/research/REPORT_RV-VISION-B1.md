# REPORT — 锚点 RV-VISION-B1：2026-12 跨求解器 HPC 路线图与议程 异模型独立复核

- 任务性质：异模型独立复核（执行者不自批）；只新增 6 个复核文件，未改动任何被复核文件与代码。
- 复核对象（main，只读）：`docs/research/hpc_agenda_2026-12.json`（11 条）、`docs/research/ROADMAP_2026-12.md`、`docs/research/REPORT_VISION-B1.md`、`docs/research/check_hpc_agenda_2026-12.py`。
- 交付物（6 个新文件）：
  1. `docs/research/REVIEW_VISION-B1.md`（判定总表 + 五节复核正文）
  2. `docs/research/review_hpc_agenda_2026-12.json`（机器可读判定，11 条 × 10 字段）
  3. `docs/research/review_hpc_agenda_2026-12.py`（台账去重检索脚本，只读快照）
  4. `docs/research/review_hpc_agenda_2026-12.ledger.json`（台账检索输出，789 条全量扫描）
  5. `docs/research/check_review_hpc_agenda_2026-12.py`（复核自检脚本）
  6. `docs/research/REPORT_RV-VISION-B1.md`（本文件）

## 1. 案例介绍（复核对象与口径）

被复核议程是 2026-12 跨求解器 HPC 能力路线图：11 条可证伪假设（10 条 add_case + 1 条 dev），
覆盖共性可微 GEMM、端到端自动微分、混合精度门、AMR、GPU 设备核、大核 CPU 节点效率、
后端等价阶梯、多节点扩展、壁面模型、跨架构 CI、既有阻力案例求解器化。
复核维度：E 事实核对（量化陈述→证据）、D1 锚点与参考值、D2 台账去重、D3 兄弟仓新颖性、
D4 成本合理性、D5 可证伪性、D6 结构可行性（拆单/依赖环）。
去重依据为 the platform benchmark-case ledger snapshot of 2026-12-28（789 条，只读）；
新颖性依据为兄弟仓只读快照（TensorLBM/TensorDG/TensorBench 均为 2026-12-28，TensorFVM 为 2026-11-25，已注明）。

## 2. 怎么做的（方法/流程/工具链）

1. **P0 骨架**：先落 11 行判定表与空判定 JSON，提交。
2. **P2 台账去重**：写检索脚本（关键词打分，强/弱两级），对 789 条台账全量扫描，
   输出每条议程的匹配 code/repo/phase；另做 30+ 个定向词检索（amr/numa/scaling/wall model/retau/gemm/vjp/bf16/suboff/ittc 等）交叉验证。
3. **P1 事实核对**：ROADMAP/REPORT 中 16 条量化陈述逐条 grep 到本仓或兄弟仓证据文件的具体行号；
   可重数项（AD 覆盖 .py 文件数、工作流 runs-on）直接重数。
4. **P3 复算**：闭式可算量用纯 Python 独立复算（Schiller–Naumann 关联式、AMR 误差、E=S/P、MLUPS 推导）。
5. **P4 判定**：逐条填 10 字段判定 JSON；**P5 自检**：写自检脚本并运行；**P6 结论**。
   每阶段完成即提交，分支上始终留有可解析的部分成果。

## 3. 计算结果（数字表，全部程序化核对，零手抄）

| 判定 | 条数 | 条目 |
|---|---|---|
| PASS | 10 | AG-01, AG-03, AG-04, AG-05, AG-06, AG-07, AG-08, AG-09, AG-10, AG-11 |
| FIX | 1 | AG-02（FP32 判据缺参考定义，不可机器判定；suggested_fix 已写入判定 JSON） |
| DUPLICATE | 0 | — |
| DROP | 0 | — |

| 事实核对 | 结果 |
|---|---|
| 量化陈述核对 | 16/16 PASS（有出处且数字一致；详见 REVIEW §1 表） |
| 闭式复算 | 5/5 一致（最大相对差 2.8e-5，Schiller–Naumann Cd(Re=100)） |
| 台账去重 | NOVEL 8 / PARTIAL 3（AG-02 CAD 梯度校验模式、AG-04 球阻力基础案例、AG-11 弱相关 CAD 摩擦线） |
| 兄弟仓既有模块 | 11/11 条均列出既有模块文件路径；AG-01 增量=三仓统一入口+步级墙钟门 |
| 成本合理性 | 11/11 ok（最小验准集合，无峰值相加/合成填充） |
| 可证伪性 | 10/11 可机器判定；AG-02 的 FP32 子判据不可判定 → FIX |
| 结构可行性 | prerequisites 无环；10 条 add_case 需拆「TensorBench 规格单 + 目标仓实现单」，AG-11 单步 dev |

## 4. 结果图

本单为纯文档/复核任务，无场量云图或对比曲线可生成（未跑任何求解器计算，无新测量数字）；
判定结果以数字表与机器可读 JSON 交付，图形化留待各开发单落地后生成。

## 5. 注意点（坑/局限/适用范围）

1. **TensorFVM 快照落后**（2026-11-25，约一个月）：涉及 TensorFVM 的陈述（local_linalg.py 用 torch.bmm 等）
   按该旧快照核对，若 main 已变需以新快照复核。
2. **AD 覆盖普查口径**：ROADMAP 的 52/34/9/5/2/0/0 是 .py 文件口径（本复核按同口径重数一致）；
   不限扩展名时 LBM 为 84、FEM 为 61，建议 ROADMAP 补注口径。
3. **台账快照是平台内部台账**：仓内文件只引用 case code 与 phase，未抄录清单原文。
4. **AG-08 混合子目标**：FEM 扩展门与 LBM MLUPS 子目标同条验收，均可判定，但要求分开报告子判定（已写入 note）。
5. 本单未使用远端算力；容器内单条命令均 ≤2 分钟。

## 6. 误差判定

本单是复核任务，无物理量测量，「是否 <3%」的数值判定不适用；替代判据：
- 机器自检 `check_review_hpc_agenda_2026-12.py` 输出 `RESULT: PASS (0 error(s))`（11/11 id 一一对应、
  verdict 四值域、evidence 非空、状态非 UNCHECKED、FIX 有 suggested_fix）；
- 5 项闭式复算与文档值最大相对差 2.8e-5（≪3%）；
- 16 条量化陈述 100% 有出处且逐字一致。
- 站点中性闸门：6 个新文件逐一扫描均为 `[]`（无站点名/节点名/调度器命令/容器路径/模型名）。

## 7. 结论与建议（给 owner，≤3 条）

1. 10 条可直接进 wave-1（add_case 按「规格单→实现单」两步建单）；AG-02 补 FP32 参考定义后再建单。
2. 推荐顺序：AG-10 → AG-01 → AG-03 → AG-11 → AG-04（AG-02 修复后与 AG-01 同批），其余按依赖序随后。
3. AG-04 的 AMR 案例规格应显式引用台账中已 done 的 LBM-SPHERE-DRAG-SN-RE100 基础案例，避免重复设计。
