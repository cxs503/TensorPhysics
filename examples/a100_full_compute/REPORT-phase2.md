# A100 Full-Compute Demo · Phase 2 报告（40GB 探索模式 · 实机攻关）

> **状态标注（五级如实）**：已实测 / 部分实测 / 仅 CPU 验证 / 未做 / 阻塞。
> 本报告全部 GPU 结果均为 **explore-40g 探索模式**（A100-PCIE-40GB），
> **不构成 80GB SXM 正式验收**。80GB 正式验收门禁（strict-80g）保持不变。

## 0. 每轮回传八项（第九节）

| # | 项 | 值 |
|---|---|---|
| 1 | GPU 实际配置 | NVIDIA A100-PCIE-40GB · 40960 MiB · 驱动 580.65.06 · CUDA 13.0 · 功耗上限 250.00 W · 无 MIG · 无其他 GPU 进程（P0 实测，round1/p0-gpu.txt） |
| 2 | 已完成实验编号 | A100-01~07 × 4 档规模（small/med/best/n32）+ A100-09 冒烟/L=40/L=60（编号见 §3） |
| 3 | 真实测量结果 | §3 数字表（gen_phase2_report.py 从证据 JSON 程序化注入） |
| 4 | 原始证据位置 | a100 节点侧归档目录（round1/round2-sha256.txt 清单，大文件留节点）；本仓 evidence/a100-40g-phase2/ 存脱敏摘要 |
| 5 | GitHub PR 链接 | PR：pusher 推送 agent/m35467 后开 PR |
| 6 | CI 状态 | A100 专项 CPU 链 36 passed（本单容器实测，含 main 侧新增测试与合并后全量复验）；GitHub CI 以 PR 为准 |
| 7 | 当前最大性能瓶颈 | FP64 稀疏 GEMM（csrmm）小内核启动受限：small 档 nsys 实测占内核时间 25%（协调官参考 med 档 58%）；fem_batch 8→32 后每算例时间降至 1/3.2，但 N=32 网格下 CG 迭代数上升重新主导 |
| 8 | 下一轮优化措施 | 更大网格（N≥48）+ 事件依赖双流（去逐组 CPU 同步）+ CUDA Graphs 捕获训练循环 |

### 0.1 代码版本

合并后基线（agent/m35467，merge 8a81252b）包含 main 侧新增提交：

- db7b440c（#775）：job.sh 真实退出码与健康检查、gate.sh/env_report.sh 强化、job_receipt.py 回执
- 11cb0468（#776）：packed 刚度布局校准与 compare_packed.py
- b0f1ab31（#777）：examples/a100_full_compute/cpu/* CPU 战役链（orchestrator/worker/job_cpu01/job_health）

分支侧（agent/m35436，fee54b61/b3de945d/daec2d13）：explore-40g 显式验收模式、
dashboard 同模式配对与「探索」标注、P4 改动（fem_batch/check_every/计时与 nsys 分离）、
evidence/a100-40g-phase2/ 证据与本报告。

## 1. 案例介绍

### 1.1 A100-01~07：三维复合材料多工况 FEM + 神经算子在线训练

单位立方弹性体，x=0 全夹持，y=0.5 两相正各向同性界面（泊松比 0.3，无量纲），
x=1 面均匀面力；每算例变化 2 个杨氏模量 + 3 个面力分量，输出 3 分量节点位移。
求解器=TensorFEM（pin a6d81d65）HEX8 积分 + 稀疏装配 + 独立批量 Jacobi-PCG（FP64）；
神经算子=BF16 autocast 在线训练（FP32 优化器/损失）。七组实验：
01 FP64 独立求解 / 02 神经算子独立训练 / 03 串行 / 04 CUDA 双流并行 /
05 固定工作量负载校准 / 06 神经算子辅助迭代求解 / 07 持续在线训练与稳定性。

验收阈值（不可放宽）：相对方程残差 ≤1e-8；修正后相对位移误差 ≤1e-7；
批量场对独立求解相对 L2 ≤1e-7；留出集误差相当。

### 1.2 A100-09：SUBOFF 裸艇阻力 + 混合精度自动微分

LBM 正向保持 FP64，仅碰撞矩阵反向传播精度可变（float64/float32/bfloat16）。
短程灵敏度筛查，**不是工程阻力验证**。门禁：正向差 ≤1e-12；
梯度相对误差 FP64/FP32 ≤1e-5、BF16 ≤1e-2；中心差分双步长交叉验证。

## 2. 怎么做的

1. **40GB 探索模式（显式）**：`--acceptance explore-40g`（或 `A100_ACCEPTANCE=explore-40g`）
   放行 ≥16 GiB 的 A100；默认 strict-80g 门禁（A100 SXM ≥75 GiB）不变。结果 JSON 写
   `acceptance_mode` 与实测显存；dashboard 只在同一模式内配对并标注「探索」。
   CPU 单测覆盖拒绝/放行两条路径（test_acceptance.py，12 组参数化用例）。
2. **CPU 复现**：pytest 全量 + cpu_campaign + A100-09 CPU（集群作业 cj15938/cj15950）。
3. **规模阶梯**：N=12/CASES=32/G=4/S=8 → N=24/CASES=64/G=8/S=16 →
   N=24/CASES=128/G=32/S=16（P4 最优）→ N=32/CASES=128（网格升级）。
4. **P4 攻关（2 轮）**：round1 基线（small+med+A100-09 冒烟）→ 分析（nsys 内核构成、
   重叠率、调优表）→ round2 优化（GROUP/fem_batch 16/32 扫描 + check_every 4/16 扫描）
   → 复测（5 对 03/04 + nsys + 数值等价检查）。
5. **计时与 Profiler 分离**：profile.sh 先跑全部计时模式，再单独 nsys 时间线；
   ncu 硬件计数器被宿主机权限挡住（ERR_NVGPUCTRPERM，只试一次并记录），
   计数器类指标标「未测量（宿主机权限）」。

## 3. 计算结果（程序化注入）

### 3.1 A100-01~07 规模阶梯（explore-40g）

| 档位 | 规模 | 配对数 | 03/04 中位 | 范围 | 03 算例/s | 01 算例/s | 残差 | 修正误差 | 峰值 MiB | J/算例 | 重叠率 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N=12/CASES=32/G=4/S=8 | n=12 C=32 G=4 b=4 | 5 | 0.940× | 0.736–1.389 | 23.01 | 33.44 | 1.0e-09 | 4.8e-10 | 67 | — | 24.7% |
| N=24/CASES=64/G=8/S=16 | n=24 C=64 G=8 b=8 | 5 | 1.153× | 1.135–1.161 | 15.78 | 19.39 | 1.0e-09 | 6.3e-10 | 262 | — | 57.3% |
| N=24/CASES=128/G=32/S=16 (P4 最优) | n=24 C=128 G=32 b=32 | 5 | 1.121× | 1.076–1.447 | 52.89 | 64.24 | 1.0e-09 | 6.4e-10 | 402 | 3.16 | 58.2% |
| N=32/CASES=128/G=32/S=16 (网格升级) | n=32 C=128 G=32 b=32 | 5 | 1.038× | 0.947–1.059 | 19.99 | 20.23 | 1.0e-09 | 6.4e-10 | 857 | 10.54 | 未测量（PROFILE=0） |

### 3.2 持续在线训练（mode 07 浸泡）

| 档位 | 组数 | 中位算例/s | 计时 s | 累计更新 |
|---|---|---|---|---|
| round1/med | 171 | 18.25 | 602 | 21888 |

### 3.3 A100-09 混合精度（explore-40g）

| 文件 | L | steps | repeats | 模式 | 中位总时 s | 梯度 vs FD | 梯度 vs FP64 | 峰值 MiB | 通过 |
|---|---|---|---|---|---|---|---|---|---|
| suboff-smoke.json | 8 | 3 | 1 | float64 | 0.072 | 4.21e-08 | 0.00e+00 | 58 | ✓ |
| suboff-smoke.json | 8 | 3 | 1 | float32 | 0.068 | 4.54e-08 | 3.30e-09 | 58 | ✓ |
| suboff-smoke.json | 8 | 3 | 1 | bfloat16 | 0.065 | 9.78e-04 | 9.78e-04 | 58 | ✓ |
| suboff09.json | 40 | 10 | 5 | float64 | 0.319 | 2.88e-08 | 0.00e+00 | 9637 | ✓ |
| suboff09.json | 40 | 10 | 5 | float32 | 0.322 | 3.28e-07 | 2.99e-07 | 9637 | ✓ |
| suboff09.json | 40 | 10 | 5 | bfloat16 | 0.322 | 1.80e-02 | 1.80e-02 | 9637 | ✗ |
| suboff09-l60.json | 60 | 10 | 5 | float64 | 0.670 | 2.28e-08 | 0.00e+00 | 32315 | ✓ |
| suboff09-l60.json | 60 | 10 | 5 | float32 | 0.688 | 3.40e-07 | 3.18e-07 | 32315 | ✓ |
| suboff09-l60.json | 60 | 10 | 5 | bfloat16 | 0.683 | 7.47e-03 | 7.47e-03 | 32315 | ✓ |

### 3.4 神经算子 vs 纯快照拟合（独立科学收益）

PhysicsOperator（width=256）在线训练后，留出集 warm-start CG 迭代：
完整算子 [12, 8, 162, 142, 2, 158, 264, 27]；纯快照 [12, 8, 162, 142, 2, 158, 265, 27]。
修正后误差：完整 6.4e-10；纯快照 6.4e-10（门禁 ≤1e-7）。

**结论（负结果，如实保留）**：8 个留出算例中 7 个 CG 迭代数完全相同、最大差 1 次迭代——在当前训练预算下，学习修正项相对纯快照插值未产生可分辨的独立科学收益。

## 4. 结果图

make_phase2_figures.py 生成（证据 JSON → PNG，零手抄）：
speedup-by-pair / throughput-ladder / suboff-precision / power-timeline / stream-overlap。

## 5. 注意点

- 40GB 探索结果不构成 80GB 验收；dashboard 已强制同模式配对并标注「探索」。
- ncu 计数器未测量（宿主机权限 ERR_NVGPUCTRPERM），用 nsys 时间线 + torch 事件计时替代。
- A100-08 单（另一张单）与本单共用一张卡，GPU 独占锁（/tmp/gpu_locks/a100）串行化。
- round1 的 A100-09 段因 job.sh 未绑定变量（$PYTHONPATH 未设）被跳过，round2 补跑并修复。
- round1 的 energy_j=None（nvidia-ml-py 不在 profile.sh 的 PYTHONPATH）；round2 已修复。
- A100-09 BF16 在 L=40/10 步确定性失败（1.80e-2 > 1e-2，5 对完全一致），L=60/10 步通过（7.47e-3）：BF16 碰撞矩阵 VJP 的累积舍入误差处于门禁边界，随轨迹变化；FP64/FP32 全档通过。正向（FP64）各模式完全一致（cd_abs_error=0）。
- n32 档未跑 profiler（PROFILE=0），重叠率未测量；其 03/04 加速比 1.038× 低于 N=24 档，因网格增大后训练占比下降、CG 迭代数上升。

## 6. 误差判定（逐项 vs 基准，显式回答是否达标）

| 关键量 | 基准 | 实测 | 阈值 | 达标 |
|---|---|---|---|---|
| FEM 相对残差 | 门禁 | 1.0e-09（全档位最大） | ≤1e-8 | ✓ |
| 修正后相对位移误差 | 冷启动参考 | 6.4e-10（全档位最大） | ≤1e-7 | ✓ |
| A100-09 suboff-smoke.json 正向差（各模式 vs FP64） | FP64 正向 | 0.0e+00 | ≤1e-12 | ✓ |
| A100-09 suboff-smoke.json float64 梯度 vs FD | 中心差分 | 4.21e-08 | ≤1e-05 | ✓ |
| A100-09 suboff-smoke.json float32 梯度 vs FD | 中心差分 | 4.54e-08 | ≤1e-05 | ✓ |
| A100-09 suboff-smoke.json bfloat16 梯度 vs FD | 中心差分 | 9.78e-04 | ≤1e-02 | ✓ |
| A100-09 suboff09.json 正向差（各模式 vs FP64） | FP64 正向 | 0.0e+00 | ≤1e-12 | ✓ |
| A100-09 suboff09.json float64 梯度 vs FD | 中心差分 | 2.88e-08 | ≤1e-05 | ✓ |
| A100-09 suboff09.json float32 梯度 vs FD | 中心差分 | 3.28e-07 | ≤1e-05 | ✓ |
| A100-09 suboff09.json bfloat16 梯度 vs FD | 中心差分 | 1.80e-02 | ≤1e-02 | ✗ |
| A100-09 suboff09-l60.json 正向差（各模式 vs FP64） | FP64 正向 | 0.0e+00 | ≤1e-12 | ✓ |
| A100-09 suboff09-l60.json float64 梯度 vs FD | 中心差分 | 2.28e-08 | ≤1e-05 | ✓ |
| A100-09 suboff09-l60.json float32 梯度 vs FD | 中心差分 | 3.40e-07 | ≤1e-05 | ✓ |
| A100-09 suboff09-l60.json bfloat16 梯度 vs FD | 中心差分 | 7.47e-03 | ≤1e-02 | ✓ |

## 7. 完成度清单

| 项 | 状态 | 证据 |
|---|---|---|
| P0 硬件检查 | 已实测 | round1/p0-*.txt |
| 40GB 探索模式 + 单测 | 已实测（CPU 单测 30 passed） | test_acceptance.py + 集群 cj15938 |
| A100-01~07 规模阶梯 | 已实测 | round1/small, round1/med, round2/best, round2/n32 |
| 快照拟合对照 | 已实测（负结果） | pair-*-03.json snapshot_only 字段 |
| A100-09 冒烟 + L=40 | 已实测（BF16 L=40 门禁失败，如实） | round2/suboff*.json |
| P4 ≥2 轮攻关复测 | 已实测 | round1 基线 → round2 扫描+复测 |
| 仪表盘 + 图 | 已实测 | dashboard.html（节点端 --require-pairs 5 通过）+ make_phase2_figures.py |
| PR 素材 | 已提交（待 pusher 推送） | 本分支 commit |

