# TP-RAYLEIGH-PLESSET 独立复核（R1，m33696）—— Rayleigh-Plesset 气泡溃灭/惯性生长 RK4 vs Rayleigh (1917) 闭式解

**Mission**: m33696（独立复核官） · **被复核**: m33693 · **Verdict**: **PASS** · **被复核提交**: `774a5a35a08b`（分支 agent/m33693，fast-forward 接力）

## ① 问题 + ref 出处

**物理背景**：惯性空化极限下的球形汽泡。Rayleigh-Plesset 方程在无粘 μ=0、无表面张力 σ=0、无永久气体时退化为纯惯性形式 `R R'' + 3/2 R'^2 = (p_v − p_inf)/ρ_l`。两个规范算例：(a) 溃灭：R0=0.1 mm 汽泡在过压 dp=10 kPa 下从静止溃灭，判据量=溃灭时间；(b) 生长：R0=1 μm 汽泡在蒸汽压过剩 dp=20 kPa 下惯性生长，判据量=晚期泡壁速度。

**ref 出处与复核**：

- 溃灭：Rayleigh (1917) Phil. Mag. 34(200):94–98；Brennen (1995) *Cavitation and Bubble Dynamics* §2.4，闭式 `t_c = 0.91468 R0 √(ρ_l/dp)`。本轮用**独立解析积分**复核（不依赖仓内函数）：`t_c = R0 √(ρ_l/dp) · √(3/2)/3 · B(5/6,1/2) = 0.9146813565 R0 √(ρ_l/dp)`，规格中的 0.91468 即该常数的 4 位小数截断，对 ref 值 2.8898677327789247e-05 s 的相对影响 1.48e-6。

- 生长：由能量关系 `R'^2 = (2dp/(3ρ_l))(1 − (R0/R)^3)` 得渐近线 `dR/dt = √(2dp/(3ρ_l)) = 3.6547744952641814` m/s。

- 仓内出处：`src/tensorphysics/domains/ice_cavitation_noise/cavitation.py` 文档串与 `RAYLEIGH_COLLAPSE_CONST = 0.91468` 与上述文献一致。case.json 的 ref 与任务规格逐位相同（未改参考值）。

## ② 方法与实现

- 接力 `agent/m33693`（fast-forward，无冲突）；按其 verdict.json 的 `repro_cmd` 原样重跑：
  `python benchmarks/TP-RAYLEIGH-PLESSET/run.py --r0-collapse 0.0001 --dp-collapse 10000 --r0-growth 1e-06 --dp-growth 20000 --dt 1e-09`

- 求解器：`tensorphysics.domains.ice_cavitation_noise.cavitation.bubble_radius_history`（经典 RK4）。溃灭在 R ≤ r_stop 时停机，取到达时刻；生长取 t > 0.8 t_end 区间 R(t) 的线性拟合斜率。

- 独立实现：另写不导入仓库的 RK4 脚本（`/tmp/indep_rp.py`）独立复算两个判据量；并按不完全 Beta 闭式 `t(R)=t_c(1−I_{x³}(5/6,1/2))` 逐点比对整条 R(t) 曲线。

- 造假检查：`git diff origin/main...HEAD`（仅新增 6 个文件，无 src/tests 改动）、run.py 无硬编码 got、verdict 由比较程序生成、容差 0.02 与规格一致、重跑结果与上轮逐位一致。

## ③ 参数表（SI，来自 case.json）

| 参数 | 值 |
|---|---|
| ρ_l | 998.2 kg/m³ |
| p_v | 2339.0 Pa |
| μ | 0.0 Pa·s |
| σ | 0.0 N/m |
| R0_collapse | 0.0001 m |
| dp_collapse | 10000.0 Pa |
| dt_collapse | 1e-09 s |
| r_stop | 2e-06 m |
| R0_growth | 1e-06 m |
| dp_growth | 20000.0 Pa |
| dt_growth | 2e-08 s |
| t_end_growth | 0.0004 s |
| rel_tol | 0.02 |

## ④ 对照表（ref vs 独立重跑 got）

| 量 | ref | 独立重跑 got | rel_error | 容差 | 判定 |
|---|---|---|---|---|---|
| rayleigh_collapse_time [s] | 2.8898677327789247e-05 | 2.8897999999986376e-05 | 2.344e-05 | 0.02 | ✔ |
| rayleigh_growth_velocity [m/s] | 3.6547744952641814e+00 | 3.6547744944525866e+00 | 2.221e-10 | 0.02 | ✔ |

**独立 RK4 复算**（不导入仓库）：溃灭 2.8897999999986376e-05 s，生长斜率 3.6547744944550509e+00 m/s，与上表 got 一致。

**轨迹形状核对**：整条溃灭曲线 max|t_RK4 − t_exact|/t_c = 1.51e-6（仅端点判据之外补充确认）。

## ⑤ 收敛性 / 敏感性（至少两点，全部来自本轮重跑 results.json）

- 溃灭时间步收敛（dt 扫描）：dt=5e-09 → rel 4.577e-05，dt=2e-09 → rel 2.344e-05，dt=1e-09 → rel 2.344e-05
- 溃灭停机半径敏感性（r_stop 扫描）：r_stop=2e-06 → rel 2.344e-05，r_stop=1e-06 → rel 1.117e-05，r_stop=5e-07 → rel 1.117e-05
- 生长时间步收敛（dt 扫描）：dt=8e-08 → rel 2.232e-10，dt=4e-08 → rel 2.221e-10，dt=2e-08 → rel 2.221e-10
- 生长拟合窗敏感性（late_frac 扫描）：late=0.8 → rel 2.221e-10，late=0.9 → rel 1.866e-10，late=0.95 → rel 1.721e-10

## ⑥ 失败模式与局限

- [non_blocking] collapse metric is the first RK4 step at which R <= r_stop = 0.02 R0, so it is quantised to dt=1e-9 s (3.5e-5 relative) and biased low by the un-resolved final approach (exact residual 8.76e-10 s = 3.03e-5 relative). Observed rel_error 2.34e-5 is the net of these two O(1e-5) effects. Far below tol 0.02; no action needed, but the dt plateaus at 2.34e-5 for dt=2e-9 and 1e-9 confirm the error floor is r_stop/dt quantisation, not physics.
- [note] Trajectory shape check (audit): max |t_RK4 - t_exact_beta|/t_c over R > r_stop = 1.51e-6, confirming the whole collapse curve and not only the endpoint agrees with the exact Rayleigh solution.
- 未做项：External online literature lookup not possible in the sandbox; Rayleigh (1917)/Brennen (1995) were verified via the exact analytic integral derivation instead of fetching the paper text.
- 工件路径：`benchmarks/TP-RAYLEIGH-PLESSET/{case,run,results,verdict,audit}.json`，图 `artifacts/TP-RAYLEIGH-PLESSET/*.png`（本地，不上 GitHub）。

## ⑦ 误差判定

- 溃灭时间 rel_error = 2.344e-05 → **<3% ✔**（<0.0001%）
- 生长速度 rel_error = 2.221e-10 → **<3% ✔**
- 双量均远小于任务容差 0.02；独立解析积分对 ref 的影响 1.48e-6 亦远小于容差。**结论：PASS**。
