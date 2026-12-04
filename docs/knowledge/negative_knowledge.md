# 负知识（append-only；每条 ≤120 字，严禁删改旧条目）

- 2026-11-13 m18417：TensorPhysics 编排层的 `CheckpointStore` 信封不含物理状态
  （payload 232 B、`restartable=False`、库内 0 个 `load` 消费者），**不能**断点续跑；
  真重启靠求解器自带 `IceDEM.snapshot()/from_snapshot()`（164733 B，逐比特相等）。
  另：`run()` 分块后状态回 `initialized` 可插采样，但 `dt` 必须是原生步整数倍。
- 2026-12-04 m29993：TP-FLEXWAVE-SPECTRAL 基准（m29982）的「Chebyshev 谱 BVP」系同义反复——表面行 A[N,N]/B[N,N] 即闭式 omega^2，内部方程解耦（换错方程结果不变），N=16/32/64 逐位相同；1e-16 吻合非谱收敛证据。真谱见 ice_wave/flexural.py::spectral_dispersion（闭式不用，N 依赖 5e-11..2e-13）。
