# A100 Full-Compute Demo · Run 1 报告（40 GB 实机攻关 · 第 1 轮）

**Headline: 阻塞（BLOCKED）——GPU 驱动卡死，等待宿主机重启。阶段 0（纯 CPU 准备件）全部完成。**

- 任务锚点: A100DEMO-1
- 固定提交: TensorPhysics cc19446b0e99ee21055b87ea3575389da0f7227b
- 依赖 pin: TensorFEM a6d81d659c7a888e874fbc85dd89aaf96cc04062 · TensorData 3572e8dd8e846d569db16c64043ccf0f97466ba9 · TensorBench c3992f272f2a24e32e5ae054236f55bf51c33435
- 证据目录: `examples/a100_full_compute/evidence/a100-40g-run1/`

## 1. 案例介绍

单张 A100 上验证「FP64 FEM 求解管线 + BF16 Tensor Core 在线训练」能否真并行、
各自用到什么程度、真正瓶颈是什么。物理算例：单位立方弹性体，x=0 全夹持，
y=0.5 处两相正各向同性材料界面（泊松比 0.3，无量纲单位），x=1 面均匀面力；
每个算例变化两个杨氏模量与三个面力分量，输出三分量节点位移。
求解器为 TensorFEM 的 HEX8 积分 + 稀疏装配 + 独立批量 Jacobi-PCG（FP64），
神经算子为 BF16 autocast 在线训练（FP32 优化器/损失、FP64 快照拟合）。

验收阈值（不可放宽）：相对方程残差 ≤ 1e-8；修正后相对位移误差 ≤ 1e-7；
每个场对 scalar CG 的相对 L2 ≤ 1e-7 且留出集误差相当。

## 2. 怎么做的

### 2.1 GPU 门禁（第一步，容器内）

`cluster_exec.py nodes` 探测 a100 节点：

```
{"id": "a100", "ok": true, "arch": "x86_64", "gpus": 0, "gpu_name": "probe_stuck",
 "info": "... cores=96 load=6011.90 mem_free_G=140 disk_free=2.6T gpus=0 gpu_name=probe_stuck"}
```

gpus=0 且 gpu_name=probe_stuck → **驱动卡死**（所有 CUDA/NVML 调用永久挂起，
需宿主机重启）。按任务退出条件 (a)：只完成阶段 0，如实收尾，不轮询空转，
不把 CPU 结果冒充 GPU 结果。

### 2.2 阶段 0（纯 CPU 准备件）

1. 依赖检出（固定提交）：TensorFEM 三个被直接加载的求解器模块
   （batched_pcg / solid3d / sparse_core）经 GitHub API 取源，
   sha256 与 run.py 内嵌 HASHES 逐一核对一致（该检出无 git 历史，
   以摘要为准）；TensorData、TensorBench 完整克隆并核对 HEAD。
2. 99 容器（loongarch64，Python 3.11.6 / torch 2.7.1）：
   TensorBench 基准（repetitions=2）与 pytest 全量。
3. cpu_campaign 全量复现作为 CPU 作业递交调度器（run_compute 无 arch 参数，
   调度器指派节点 n330，loongarch64，Python 3.11.6 / torch 2.13.0），
   作业内先做 demo 代码摘要校验。首次尝试落在 m22（x86_64，Python 3.10.4 /
   torch 2.14.1+cu130）时 TensorBench 基准失败（详见第 5 节），n330 上全链通过。
4. 节点侧脚本入 PR：gate.sh（门禁/驱动健康）、env_report.sh（环境事实）、
   install_nsight.sh（Nsight 装到 /workspace 持久目录）、job.sh（GPU 独占锁模板）、
   job_cpu.sh（本单 CPU 复现作业）。

## 3. 计算结果

### 3.1 GPU 侧

**无 GPU 测量。** 门禁失败，profile.sh / 五对串并行对照 / 资源画像
（FP64/FP32/Tensor Core/INT32 管线、HBM 带宽、内核重叠、显存/功耗/能耗、
有效算例吞吐、加速比）全部顺延第 2 轮。本轮不报告任何 GPU 数字。

### 3.2 TensorBench 基准（99 容器，loongarch64）

| 判据 | 阈值 | 实测 | 判定 |
| --- | ---: | ---: | --- |
| fem-balance: max_relative_residual | ≤ 1e-8 | 9.93987295197526e-10 | PASS |
| corrected-vs-cold: max_corrected_error | ≤ 1e-7 | 3.7209142465801484e-10 | PASS |

### 3.3 pytest（99 容器）

11 passed, 2 warnings（8.85 s）。

### 3.4 cpu_campaign 全量复现（n330 节点，loongarch64）vs 冻结 CPU 记录

| 网格 | 模式 | DOF | 冷 CG 迭代 | 混合迭代 | 快照迭代 | 修正后最大误差 | 原始最大 L2 | 最大真残差 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| n=4 | 03 | 375 | 2279 | 137 | 137 | 5.476e-10 | 3.160e-08 | 9.960e-10 |
| n=4 | 04 | 375 | 2279 | 137 | 137 | 5.476e-10 | 3.160e-08 | 9.960e-10 |
| n=4 | 06 | 375 | 2279 | 151 | 151 | 6.854e-10 | 3.022e-08 | 1.000e-09 |
| n=8 | 03 | 2187 | 4521 | 261 | 261 | 5.914e-10 | 2.225e-08 | 9.997e-10 |
| n=8 | 04 | 2187 | 4521 | 261 | 261 | 5.914e-10 | 2.225e-08 | 9.997e-10 |
| n=8 | 06 | 2187 | 4521 | 290 | 290 | 6.336e-10 | 2.173e-08 | 9.997e-10 |

### 3.5 与 README 冻结记录逐项对照

| 对照项 | 迭代计数 | 修正误差绝对差 | 残差绝对差 |
| --- | --- | ---: | ---: |
| n=4 mode 03 | 不一致 | 5.281e-13 | 5.370e-12 |
| n=4 mode 04 | 不一致 | 5.281e-13 | 5.370e-12 |
| n=4 mode 06 | 不一致 | 8.234e-12 | 5.248e-12 |
| n=8 mode 03 | 一致 | 3.017e-14 | 5.135e-12 |
| n=8 mode 04 | 一致 | 3.017e-14 | 5.135e-12 |
| n=8 mode 06 | 不一致 | 1.688e-12 | 4.431e-13 |

## 4. 结果图

![Case 0 位移幅值云图（z=0.5 中面，n=8，模式 04，CPU 复现）](figures/fig1-displacement-field.png)

*Case 0 位移幅值云图（z=0.5 中面，n=8，模式 04，CPU 复现）*
![迭代总数对照：本次 n330(loongarch64) 复现（柱）vs 冻结 CPU 记录（虚线）](figures/fig2-iterations.png)

*迭代总数对照：本次 n330(loongarch64) 复现（柱）vs 冻结 CPU 记录（虚线）*
![留出集误差（对数轴）与验收阈值 1e-7 对照](figures/fig3-errors.png)

*留出集误差（对数轴）与验收阈值 1e-7 对照*

## 5. 注意点

- GPU 驱动卡死是本轮唯一阻塞项；宿主机重启后第 2 轮直接跑
  gate.sh → env_report.sh → install_nsight.sh → job.sh 流程。
- 迭代计数与冻结记录存在 1–2 次的小差异（n=4 混合 137 vs 138、n=4 模式 06
  151 vs 153、n=8 模式 06 290 vs 288）：冷 CG 计数严格一致（2279/4521），
  差异全部出现在含神经算子推理的暖启动路径，归因为 torch 版本间浮点微差
  （冻结记录与本次 torch 版本不同），非指令集差异（99 与 n330 同为
  loongarch64）。误差量级不受影响（均远低于阈值）。
- 集群账本的 rc 字段不可靠（两次作业账本记 succeeded 而真实 rc=1），
  真实退出码以 jobs/<作业号>.log 为准。
- README 的「A100 SXM 80 GB / 72 GiB 分配闸」是目标机型假设；
  本机为 A100-PCIE-40GB，第 2 轮按 40 GB 实测显存设定规模参数
  （数值验收阈值不放宽）。
- 99 容器 Python 3.11.6 / torch 2.7.1，n330 节点 Python 3.11.6 / torch 2.13.0，
  均低于 README 标称的 3.12；CPU 复现未受影响，A100 节点侧以 env_report.sh
  实测为准。
- m22 基准失败（未解决异常）：cj15830 在 m22（torch 2.14.1+cu130 / Python
  3.10.4）上 TensorBench 基准判据 not_measured（workload 命令失败），
  详细 runner 日志随节点作业目录清理丢失；同一作业脚本在 n330（torch 2.13.0）
  与 99（torch 2.7.1）上均通过。判定为节点环境相关异常，保留失败记录
  （jobs/cj15830.log），第 2 轮在 A100 节点上以 env_report.sh 实测为准。

## 6. 误差判定

| 关键量 | 基准/阈值 | 实测 | 相对偏差 | 是否 <3% |
| --- | ---: | ---: | ---: | --- |
| 最大相对方程残差 | ≤ 1e-8 | 9.940e-10 | 阈值余量 90.1% | 是（远低于阈值） |
| 修正后最大位移误差（基准） | ≤ 1e-7 | 3.721e-10 | 阈值余量 99.6% | 是（远低于阈值） |
| 修正后最大位移误差（campaign 全量） | ≤ 1e-7 | 6.854e-10 | 阈值余量 99.3% | 是（远低于阈值） |
| 最大真残差（campaign 全量） | ≤ 1e-8 | 1.000e-09 | 阈值余量 90.0% | 是（远低于阈值） |
| 迭代计数 vs 冻结记录 | 冷 CG 严格一致；暖启动路径 1–2 次微差（torch 版本浮点差） | 冷 CG 0%；混合最大 2/288=0.7% | 0.7% | 是（<3%） |

GPU 侧关键量（利用率/带宽/重叠/能耗/吞吐/加速比）：本轮无测量（驱动卡死），
不做任何判定，第 2 轮补齐。

## 7. 交付与 PR 状态

- 分支 agent/m35339 已提交最终成果（50 文件，提交标题以 [A100-DEMO] 开头）；
  按平台纪律分支由平台在验收后自动推送 GitHub，PR 标题应为
  「[A100-DEMO] A100-40G run 1: GPU gate blocked (driver stuck),
  stage-0 CPU reproduction complete」，基于 main，不自行合并。
- 大文件（.nsys-rep/.ncu-rep/.sqlite）：本轮无 GPU 剖析产物，无归档项；
  第 2 轮按 RUNBOOK 第 7 节归档 /workspace/a100_demo/archive/<run>/。
- CI：随 PR 创建后真实运行（本单未合并，CI 结果以 PR 为准）。

## 8. 未完成项与第 2 轮入口

- 未完成：阶段 1（GPU 实机复现 A100-01..06）、阶段 2a（固定工作量对照 +
  资源画像）——全部因 GPU 驱动卡死顺延。
- 第 2 轮入口：宿主机重启 → gate.sh 通过 → env_report.sh 归档 →
  install_nsight.sh → 按 job.sh 模板跑 profile.sh（40 GB 实测规模）。
