# 单卡 A100 SXM 80 GB · FEM 调度与验收

本手册用于 A100-01 至 07。历史目录 `evidence/a100-40g-run1/` 中的 40 GB
PCIe 节点探测返回 `probe_stuck`，没有 GPU 数据。该记录不能说明当前节点健康状态。
正式任务要求一张可见、独占、禁用 MIG、支持 BF16 的 A100 SXM 80 GB。
40 GB 节点不通过本入口，禁止将其结果混入正式比较。

## 准备

使用平台已分配的 GPU，保留调度器给出的 CUDA_VISIBLE_DEVICES。
在 TensorPhysics 仓库根目录按照 README.md 检出 TensorFEM
`a6d81d659c7a888e874fbc85dd89aaf96cc04062`。
使用同一个 Python 环境，安装 CUDA 版本 PyTorch、NumPy、SciPy、
nvidia-ml-py、Nsight Systems 和 Nsight Compute。先执行 README 中的 CPU 验证。
使用干净的 Git 检出目录，结果写到新的外部目录。

```bash
export TENSORFEM_SOURCE="$(realpath ../TensorFEM-a100)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd examples/a100_full_compute
out="$(mktemp -d)"
echo "$out"
bash job.sh "$out/pilot"
```

脚本使用原有 `/tmp/gpu_locks/a100` 互斥目录。平台仍须分配独占卡，
本地锁不能排除其他容器。门禁按 CUDA UUID 对应物理卡，先检查驱动、
CUDA 上下文和占用，在每次独立计时进程启动前再次检查。超时或检测失败保留
`run/gate/` 下的诊断，不能凭超时认定驱动卡死。退出 64 表示配置错误，
74 表示硬件或占用探测失败，75 表示锁或显卡不可用，76 表示运行间隔出现占用。
整次 profile 默认限时 14400 秒，可用 A100_JOB_SECONDS 指定正整数秒。
探测诊断与作业归档均应保留，禁止自动重启节点或中止其他任务。

## 实验与结果

默认先校准批量与刚度矩阵布局，再交替执行五组 03/04 配对和 01、02、06，
随后执行 07 和独立 Nsight 采集。job.sh 默认至少运行 1 秒的 07 功能验证，
不能据此判断长期稳定性。SOAK_SECONDS=0 显式跳过 07，回执标记 skipped。
确认试跑质量和显存后可执行持续负载。

```bash
N=24 CASES=64 GROUP=8 WIDTH=256 STEPS=16 SOAK_SECONDS=1800 \
  bash job.sh "$out/long"
```

只有退出码 0、`job-status.json` 的 stage 为 complete 且存在
`run/receipt.json` 才表明所请求的采集完成。PROFILE=0 可显式只做计时，
此时没有内核重叠或硬件管线证据。保留 72 GiB 分配上限和数值门禁，
相对残差 ≤ 1e-8，修正后位移相对误差及每场对标量 CG 的相对 L2 ≤ 1e-7。
资格通过不表示已加速，也不证明工程适用性。

在 `run/dashboard.html` 查看等工作量的中位加速比、留出误差、能耗和
`trace-overlap.json` 的实测重叠。用独立的 ncu 报告判断指令管线，
不能由数据类型或 GPU busy 推断算力。缺测项标记未测量。
结果 PR 中提交脱敏 JSON、日志、代码版本和复现命令。
大文件按平台授权目录归档，附大小与 SHA-256。禁止上传主机名、内网 IP、
设备 UUID、用户信息或凭据。

## 双相刚度矩阵与自动选型

原始 split 路径分别计算两个材料相的 CSR 矩阵乘。packed 路径利用此例
HEX8 网格的节点顺序，把第二相在材料界面上的自由度行附加到主矩阵末端。
每次 PCG 算子应用只做一次稀疏矩阵乘，按工况缩放各行，再将界面贡献相加。
固定行保留单位映射。两个原矩阵保留，独立复算每个工况的真实残差。
额外存储包括一份矩阵、相标记和求解时临时张量。这个布局只用于当前分层网格。

默认 FEM_LAYOUT=auto。05 用独立校准种子，在相同训练组、工况数、优化器步数下
比较标量 CG、半组和整组 PCG，批量大于 1 时同时比较 split 和 packed。
根据各候选的并行时间中位数选出批量与布局，后续所有对照与 Nsight 采集锁定选择。
`mode-05.json` 中的 `layout_medians` 保存各组合，`parallel_median_s` 保存各批量
的最小中位耗时。可设置 FEM_LAYOUT=split 或 packed 限制批量 PCG 的候选，
标量 CG 始终保留。单独调用 run.py 而没有执行 05 时，auto 继续使用 split。
禁止拼接不同布局的 03/04 对照组。

在本目录独立复现 CPU 求解器对比和小规模校准，使用新的输出路径。

```bash
python compare_packed.py --fem "$TENSORFEM_SOURCE" --out "$out/pcg.jsonl"
python run.py --fem "$TENSORFEM_SOURCE" --device cpu --n 6 --cases 12 --group 4 \
  --width 64 --model physics --steps 8 --mode 05 --tune-repeats 5 --out "$out/calibration.json"
```

`packed-pcg-cpu.jsonl` 记录 10 对交错顺序、每批 4 个新工况的 FP64 求解，
包括最终双相残差检查。每对共用相同参数。中位数按各对 split 耗时除以
packed 耗时计算，不含一次性打包。另存含打包时间的累计耗时比。

| 每轴单元 | 自由度总数 | 中位比 | packed 较快 | 打包耗时 | 额外缓存字节 |
|---|---:|---:|---:|---:|---:|
| 6 | 1,029 | 1.117 | 9/10 | 3.41 ms | 664,183 |
| 12 | 6,591 | 1.180 | 10/10 | 41.04 ms | 5,204,215 |

两组共 80 个工况，位移差为零，逐例迭代次数一致，最大真实相对残差小于
9.94e-10。额外缓存只统计矩阵及相标记的张量内容，不代表峰值内存。

`packed-calibration-cpu.json` 记录独立的 FEM 联合训练校准，含每次训练损失、
留出误差、迭代次数和校准用时。固定每组 4 个工况、每轮 12 个工况和 24 次
训练更新，五次校准中位数为 split 136.73 ms、packed 135.21 ms，差距约 1%。
该差异很小，不能据此预设 GPU 胜者。正式结果以独占卡实际校准和五组对照为准。
