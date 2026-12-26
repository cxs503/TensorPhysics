# A100-40G Runbook（40 GB 实机 · 节点侧操作手册）

适用节点：NVIDIA A100-PCIE-40GB（40 GB HBM2e、PCIe、sm_80），96 核 x86_64，
251 GB 内存，/workspace 约 2.6 TB。节点可直连 GitHub/PyPI。
**README 与 profile.sh 里的「A100 SXM 80 GB / 72 GiB 分配闸」是目标机型假设，
本机不是**：凡显存相关的闸与规模参数按 40 GB 实测设定（env_report.sh 输出
memory_total_MiB 为准），数值验收阈值不放宽。

## 0. 依赖与环境

- Python 3.12、PyTorch（CUDA 构建）、NumPy、SciPy 节点已有。
- 需安装：Nsight Systems、Nsight Compute、nvidia-ml-py（`install_nsight.sh`，
  装到 /workspace/a100_demo/tools 持久目录；失败则回退 torch.profiler 并标注
  「替代测量」）。
- 依赖检出（固定提交）：
  - TensorFEM a6d81d659c7a888e874fbc85dd89aaf96cc04062
  - TensorData 3572e8dd8e846d569db16c64043ccf0f97466ba9
  - TensorBench c3992f272f2a24e32e5ae054236f55bf51c33435
- 环境变量：
  ```bash
  export TENSORFEM_SOURCE="$(realpath ../TensorFEM-a100)"
  export TENSORDATA_SOURCE="$(realpath ../TensorData-a100)"
  export PYTHONPATH="$(realpath ../TensorBench-a100)"
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  ```

## 1. GPU 门禁（任何 GPU 命令之前）

```bash
bash gate.sh /workspace/a100_demo/gate
echo $?   # 0=健康 74=卡死/失败 75=卡被占
```

驱动卡死时（所有 CUDA/NVML 调用永久挂起）：gate.sh 的 timeout 会把它变成
非零退出，不要轮询空转，按「阻塞：GPU 驱动卡死，等待宿主机重启」收尾。

## 2. 环境事实归档

```bash
bash env_report.sh /workspace/a100_demo/runs/<run>/env
```

产出 env-report.json（型号/显存/功耗墙/CUDA/PyTorch/BF16/cuBLAS/cuDNN/
Nsight 版本/计数器权限 RestrictProfilingToAdminUsers/用户/内存/磁盘）。
硬件性能计数器权限以一次真实 ncu 采集成功为准。

## 3. Nsight 安装（持久目录）

```bash
bash install_nsight.sh   # 失败退出码 3 → 回退 torch.profiler（替代测量）
```

## 4. 作业模板（GPU 独占锁）

```bash
bash job.sh /workspace/a100_demo/runs/<run>
```

- 开头 `mkdir /tmp/gpu_locks/a100 || exit 75`，EXIT trap 释放。
- 每个计时窗口前 `sample_card`：采样显存/功耗/利用率；发现别的进程占卡
  立即停（exit 76）——板上能耗无法隔离同卡其他进程，计时窗口必须独占整卡。

## 5. 基线复现（阶段 1）

输出目录必须全新。pilot（诊断规模，不代表最优批量）：

```bash
export CUDA_VISIBLE_DEVICES=0
N=12 CASES=32 GROUP=4 WIDTH=256 STEPS=8 HOLDOUT=8 MODEL=physics \
  bash profile.sh "$TENSORFEM_SOURCE" /workspace/a100_demo/runs/<run>/pilot
```

更长负载（N 按 40 GB 实测显存余量调整并记录）：

```bash
N=24 CASES=64 GROUP=8 WIDTH=256 STEPS=16 SOAK_SECONDS=1800 \
  bash profile.sh "$TENSORFEM_SOURCE" /workspace/a100_demo/runs/<run>/long
```

profile.sh 内部 nvidia-smi 无超时保护，只允许在门禁通过后运行。
CUDA 兼容/稀疏矩阵/精度/异步流/剖析采集的问题必须定位根因修复，
不得删闸门绕过；修复后仍须满足验收阈值（残差 ≤1e-8、修正误差 ≤1e-7、
每场对 scalar CG 相对 L2 ≤1e-7 且留出集误差相当）。
dashboard 一致性校验一条不能删；「SXM 80GB/72 GiB」写死的机型假设
改为读取实测显存并在报告注明。

## 6. 阶段 2a 必测项（每项附原始数据与采集命令）

1. FP64 管线利用率 2. FP32 管线 3. Tensor Core 实际利用率
4. INT32 5. HBM 带宽 6. 计算流真实内核重叠（nsys SQLite + trace_report.py，
   NVTX 区间 A100_MEASURE）7. 显存/功耗/能耗（NVML）
8. 有效算例吞吐（相同训练预算下每秒被接受的算例数）
9. 串行 vs 并行端到端加速比

工具缺失或计数器无权限时用 torch.profiler（CUPTI）替代并标注「替代测量」
及其局限。不得从数据类型推断利用率；不得只凭 nvidia-smi 利用率判断算力
是否用足；不得把不同精度理论峰值直接相加。能耗按「每有效算例焦耳」报告。

## 7. 证据归档

- 原始 JSON/CSV/日志 → `examples/a100_full_compute/evidence/a100-40g-run<N>/`
- 大文件（.nsys-rep/.ncu-rep/.sqlite）不进 Git：归档
  /workspace/a100_demo/archive/<run>/，PR 给路径/大小/sha256 清单。
- Git 内容不得出现内网 IP/主机名/账号/口令/令牌；硬件只写型号；推送前 grep。
