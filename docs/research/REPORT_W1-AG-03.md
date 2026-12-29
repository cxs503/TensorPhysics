# REPORT · W1-AG-03 — Mixed-precision VJP admission gate (TP-MIXED-VJP-GATE-L40L60)

## ① 目标与口径

本单实现 HPC 议程 AG-03 的**混合精度 VJP 准入门测试**：bf16 / fp32 反向只有在
(i) FP64 前向不变（对同一轨迹相对差 ≤ 1e-12）且 (ii) 梯度对中心差分在该精度
容差内时，才被准入。判据与容差（代码常量，见 `src/tensorphysics/mixed_vjp.py`）：

| 量 | 容差 | 说明 |
|---|---|---|
| FP64 前向相对差 | 1e-12 | 条件 (i)；议程验收要求 0，门容忍 ≤ 1e-12 |
| fp32 梯度对中心差分相对误差 | 1e-5 | 条件 (ii) |
| bf16 梯度对中心差分相对误差 | 1e-2 | 条件 (ii)；主指标 `grad_rel_error_bf16_vs_centred_fd` |

负对照：对 bf16 VJP 输出做**确定性 5% 扰动**（各重复相同），门必须在每个 L 拒绝。
轨迹 = SUBOFF 艇体轨迹（`examples/a100_full_compute/evidence/a100-40g-phase2/round2/`
的 `suboff-smoke.json` L=8、`suboff09.json` L=40、`suboff09-l60.json` L=60），
所有精度模式与所有 L 同一条轨迹；长度 {8, 40, 60}、步数 {3, 10, 10}、5 次重复。

## ② 方法

- **门**：`vjp_admission_gate(fp64_forward_diff, grad_rel_error, precision)` 返回
  `(admitted, reasons)`；两条机器可判条件 + 负对照拒绝，容差写在模块常量。
- **工作负载**：`benchmarks/mixed_vjp_gate/workload.py` 对每个 (L, 重复) 跑
  FP64 参考前向、float64 中心差分（h = 1e-4 与 5e-5 双步长交叉验证）、
  fp32 VJP、bf16 VJP，写 `metrics.json`（键 `<metric>::<scope>`）与逐重复证据。
- **CPU 运行**：bf16 在 CPU 上经 `mixed_mm_bf16_cpu`（`torch.mm` 以 bf16 操作数、
  结果提升 FP64）运行；CUDA `out_dtype=float32` 路径在本 torch 版本不可用，
  故 bf16 累积走 CPU bf16 矩阵乘路径（报告写明）。FP64 前向在每种精度模式
  下保持固定（`torch.autocast(enabled=False)`），故 `fp64_forward_diff` 恒为 0。
- **分相执行**：为适配单命令预算，工作负载支持 `fwd` / `fd` / `vjp` 分相；
  全量 3 L × 5 重复在容器 CPU 上分相跑完（每相 < 2 分钟），证据落盘后聚合。

## ③ 结果表

主指标（5 次重复取最差；负对照取最小）：

| scope | bf16 梯度相对误差 | 判 | fp32 梯度相对误差 | 判 | FP64 前向差 | 判 | 负对照拒绝 | 判 |
|---|---|---|---|---|---|---|---|---|
| l8  | 5.72e-4 | PASS | 4.42e-8 | PASS | 0.0 | PASS | 1.0 | PASS |
| l40 | **1.79e-2** | **FAIL** | 3.28e-7 | PASS | 0.0 | PASS | 1.0 | PASS |
| l60 | 7.66e-3 | PASS | 3.40e-7 | PASS | 0.0 | PASS | 1.0 | PASS |

门判定（每 L 每重复一致）：

| 精度 | l8 | l40 | l60 |
|---|---|---|---|
| float64（参考） | 准入 | 准入 | 准入 |
| float32 | 准入 | 准入 | 准入 |
| bfloat16 | 准入 | **拒绝**（1.79e-2 > 1e-2） | 准入 |

与基线（phase-2 round2 证据）对照：l40 bf16 1.79e-2 vs 基线 1.80e-2（同量级、
同判红）；l40 fp32 3.28e-7 vs 基线 3.28e-7（一致）；l8/l60 bf16 与 fp32 均同量级。

## ④ 与议程假设的对照

议程假设：若门表达为两条机器可判条件，则 L=40 的 bf16 失败（1.80e-2）要么被
修复到 1e-2 以下、要么被永久拒绝出生产路径。本单结果：**门正确拒绝/登记了
l40 bf16**（1.79e-2 > 1e-2，5/5 重复一致），未为过线调整步数、重复数或容差；
fp32 与 fp64 全 L 准入，负对照全 L 拒绝。假设的「拒绝」分支成立。

## ⑤ 注意点 / 未做

- bf16 在 CPU 上走 `torch.mm` bf16 操作数路径（非 CUDA `out_dtype` 累积），
  与 GPU 基线数值同量级但非逐位一致；报告按 CPU 路径如实登记。
- 工作负载按「每 (L, 重复) 全新进程」的推荐以分相进程执行（每相独立进程），
  未在单进程内跑全量（受单命令预算约束）。
- 未做：GPU 运行、TensorBench `result.json` 登记（由后续单做）、
  对既有测试断言/兄弟仓文件的任何改动。

## ⑥ 结论

门本身行为正确：fp64 参考全 L 准入、负对照（确定性 5% 扰动）全 L 拒绝、
fp32 全 L 准入；bf16 在 l8/l60 准入、在 **l40 被正确拒绝**（1.79e-2 > 1e-2）。
结论口径：**HONEST-FAIL** —— 门正确拒绝/登记了 l40 bf16，未为过线调整任何参数。
