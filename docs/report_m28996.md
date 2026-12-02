# TP-LOCKIN-SDOF — SDOF 放大因子 vs 线性频响闭式解（benchmark R1 验证）

**Mission**: m28996 · **Round**: 1 · **Verdict**: **PASS**

## ① 案例介绍（物理背景 / 参数表）

冰致振动锁频（lock-in）判据的物理基础：谐波冰载荷 `F_ice = F0 sin(2π f_ice t)`
作用在最低船体梁模态（`f_n`，阻尼比 `zeta`）上，稳态响应幅值为

```
X = (F0 / k) · M(r, zeta),   r = f_ice / f_n
M(r) = 1 / sqrt((1 - r^2)^2 + (2 zeta r)^2)
```

`M` 即动态放大因子：准静态 `M→1`，精确共振 `M = 1/(2 zeta)`。本 benchmark
验证 TensorPhysics 冰振模块 `tensorphysics.ice_vibration.lockin.magnification_factor`
在锁频判据的三个频率比（r=0.5, 1.0, 2.0）处与教科书闭式解（Clough & Penzien 1993）
逐点一致。

| 参数 | 值 | 单位 |
|---|---|---|
| 阻尼比 `zeta` | 0.05 | 无量纲 |
| 频率比 `r = f_ice/f_n` | 0.5 / 1.0 / 2.0 | 无量纲 |
| 放大因子 `M(r)` | 见对照表 | 无量纲 |
| 相对容差 `rel_tol` | 0.02 (2%) | — |

## ② 怎么做的（方法 / 流程 / 工具链）

- **复用**：直接调用仓内已有实现 `tensorphysics.ice_vibration.lockin.magnification_factor`
  （`src/tensorphysics/ice_vibration/lockin.py`，即闭式解本身），不另起炉灶。
- **流程**：`python benchmarks/TP-LOCKIN-SDOF/run.py --zeta 0.05 --ratios 0.5 1.0 2.0`
  一键复现 → 逐点计算 `M(r)` → 与机器入表参考值（`case.json`）逐量求
  `rel_error = |got - ref| / |ref|` → 全部 ≤ 2% 判 PASS → 写 `verdict.json`。
- **附加**：591 点密集频响曲线（报告图）+ 阻尼敏感性扫描（zeta ∈ {0.01…0.10}）。
- **工具链**：Python 3.11 / numpy / matplotlib；本地运行（<10 min，未走集群）。

## ③ 计算结果（数字表，程序化注入零手抄）

| 量 | 参考值 `ref` | 计算值 `got` | `rel_error` | 判定 |
|---|---|---|---|---|
| `M(0.5, 0.05)` | 1.3304 | 1.3303802104754787 | 1.49e-05 | ✅ ≤2% |
| `M(1.0, 0.05)` | 10.0 | 10.0 | 0.0 | ✅ ≤2% |
| `M(2.0, 0.05)` | 0.3326 | 0.3325950526188697 | 1.49e-05 | ✅ ≤2% |

**max rel_error = 1.49e-05**（远小于 2% 容差）。参考值本身已用闭式解独立复算核对：
`M(1.0)=1/(2·0.05)=10.0`（精确）、`M(0.5)=1/sqrt(0.565)=1.33038…`、
`M(2.0)=1/sqrt(9.04)=0.33259…`，与机器入表值一致（原值→核对值无偏差）。

## ④ 结果图

`artifacts/TP-LOCKIN-SDOF/magnification_curve.png`：放大因子 `M(r)` 随频率比
`r ∈ [0.05, 3.0]` 的闭式解曲线（zeta=0.05），三个参考点（r=0.5/1.0/2.0）以红点
标注并附数值；r=1 处共振峰 `M=10` 清晰可见，r>1 后快速衰减（r=2 处 M≈0.33）。
该曲线即「与解析解/文献比较曲线」——本案例无场量云图（纯 SDOF 标量问题）。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

- 本 benchmark 是**闭式解自洽验证**：实现与被测参考是同一公式，故误差为机器精度
  （~1e-5），不构成对数值求解器（如 RK4 时域积分）的独立精度检验——时域路径的
  独立验证见 `tests/test_ice_vibration_lockin.py`（15 项全绿）与
  `docs/ICE_VIBRATION_LOCKIN.md` 的 time-domain vs analytic 对照表。
- 适用边界：线性 SDOF、`0 ≤ zeta < 1`、`r > 0`；Duffing 非线性/多模态/whiplash
  不在本案例覆盖内（属其他 benchmark）。
- 阻尼敏感性显示共振放大 `M(1)=1/(2 zeta)` 对 zeta 高度敏感（zeta=0.01→50，
  zeta=0.10→5），锁频判据的「放大>3」门槛在 zeta<15% 时恒成立——与
  `damping_limit_for_amplification` 的解析结论一致。

## ⑥ 误差判定

| 关键量 | 基准 | 误差 | 是否 <3% |
|---|---|---|---|
| `M(0.5)` | 闭式解 1.3304 | 1.49e-05 (0.0015%) | ✅ 是 |
| `M(1.0)` | 闭式解 10.0 | 0.0 | ✅ 是 |
| `M(2.0)` | 闭式解 0.3326 | 1.49e-05 (0.0015%) | ✅ 是 |

**结论**：三量全部远优于 3% 精度线（实际 ~1e-5），**PASS**。无生态摩擦
（复用现成 `magnification_factor`，零新依赖）。
