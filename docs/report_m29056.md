# TP-LOCKIN-SDOF — 独立复核 R1（audit m29056）：SDOF 放大因子 vs 线性频响闭式解

**Mission**: m29056（独立复核官） · **复核对象**: m28996（上轮 PASS） · **Verdict**: **PASS**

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
逐点一致。本单为**独立复核**：不信任上轮报告，接力 `agent/m28996` 后按
`verdict.json` 的 `repro_cmd` 重跑、独立复算参考值、查造假迹象。

| 参数 | 值 | 单位 |
|---|---|---|
| 阻尼比 `zeta` | 0.05 | 无量纲 |
| 频率比 `r = f_ice/f_n` | 0.5 / 1.0 / 2.0 | 无量纲 |
| 放大因子 `M(r)` | 见对照表 | 无量纲 |
| 相对容差 `rel_tol` | 0.02 (2%) | — |

## ② 怎么做的（方法 / 流程 / 工具链）

- **接力**：`git merge --no-edit agent/m28996`（fast-forward 语义，7 文件入树）；
  上轮工作树 `/root/tp-agent/work/m28996` 只读未改。
- **重跑**：`python benchmarks/TP-LOCKIN-SDOF/run.py --zeta 0.05 --ratios 0.5 1.0 2.0`
  （即 `verdict.json` 的 `repro_cmd`，配置未改动）→ 逐点 `M(r)` → 与 `case.json`
  机器入表参考值求 `rel_error` → 全部 ≤2% → PASS。
- **独立复算参考值**：不 import 被测模块，直接用 `math` 闭式
  `M(r)=1/sqrt((1-r^2)^2+(2 zeta r)^2)` 重算三参考点，并核对共振恒等式
  `M(1)=1/(2 zeta)=10`。
- **参考值出处核验**：① 闭式解为 Clough & Penzien 1993 标准振动理论；
  ② 仓内文档 `docs/ICE_VIBRATION_LOCKIN.md` 将线性放大因子列为解析参考；
  ③ 既有测试 `tests/test_ice_vibration_lockin.py::test_resonance_equals_one_over_two_zeta`
  独立断言 `M(1,zeta)=1/(2 zeta)`（15 项全绿，非本分支新增）。
- **造假检查**：`git diff origin/main...HEAD`（三点 diff，merge-base=origin/main）
  仅 7 个新增文件（benchmark 夹具+工件+报告），**未改**被测实现/参考值/容差/测试，
  无硬编码 `got`（`run.py` 的 `got` 来自实时调用 `magnification_factor(r,zeta)`）。
- **工具链**：Python 3.11 / numpy / matplotlib / pytest；本地运行（<10 min，未走集群）。

## ③ 计算结果（数字表，程序化注入零手抄）

| 量 | 参考值 `ref` | 重跑值 `got` | 独立复算值 | `rel_error` | 判定 |
|---|---|---|---|---|---|
| `M(0.5, 0.05)` | 1.3304 | 1.3303802104754787 | 1.3303802104754787 | 1.49e-05 | ✅ ≤2% |
| `M(1.0, 0.05)` | 10.0 | 10.0 | 10.0 | 0.0 | ✅ ≤2% |
| `M(2.0, 0.05)` | 0.3326 | 0.3325950526188697 | 0.3325950526188697 | 1.49e-05 | ✅ ≤2% |

**max rel_error = 1.49e-05**（远小于 2% 容差）。重跑 `got` 与上轮 `verdict.json`
逐位一致；独立复算与 `got` 逐位一致（参考值本身为闭式解 4 位小数舍入，
`rel_error` 即舍入级误差）。

## ④ 结果图

`artifacts/TP-LOCKIN-SDOF/magnification_curve.png`：放大因子 `M(r)` 随频率比
`r ∈ [0.05, 3.0]` 的闭式解曲线（zeta=0.05），三个参考点（r=0.5/1.0/2.0）以红点
标注并附数值；r=1 处共振峰 `M=10` 清晰可见，r>1 后快速衰减（r=2 处 M≈0.33）。
该曲线即「与解析解/文献比较曲线」——本案例为纯 SDOF 标量问题，无场量云图
（报告图已内嵌，见提交）。

## ⑤ 注意点（踩过的坑 / 局限 / 适用范围）

- 本 benchmark 是**闭式解自洽锁频验证**：实现与被测参考为同一公式，故误差为
  机器精度（~1e-5），不构成对数值求解器（如 RK4 时域积分）的独立精度检验——
  时域路径的独立验证见 `tests/test_ice_vibration_lockin.py`（15 项全绿）与
  `docs/ICE_VIBRATION_LOCKIN.md` 的 time-domain vs analytic 对照表。
- 复核官视角：上轮报告数字与工件路径可溯源（`verdict.json`/`results.json`/
  `case.json` 三处一致），无「改参考值/放宽容差/改测试凑过」迹象；唯一注意点是
  本地 `main` 分支为陈旧分支（`0abb22ea`），三点 diff 需以 `origin/main` 为准
  （本单已用 `origin/main` 核对，7 文件新增无篡改）。
- 适用边界：线性 SDOF、`0 ≤ zeta < 1`、`r > 0`；Duffing 非线性/多模态/whiplash
  不在本案例覆盖内（属其他 benchmark）。
- 阻尼敏感性（上轮附加）：共振放大 `M(1)=1/(2 zeta)` 对 zeta 高度敏感
  （zeta=0.01→50，zeta=0.10→5），与 `damping_limit_for_amplification` 解析一致。

## ⑥ 误差判定

| 关键量 | 基准 | 误差 | 是否 <3% |
|---|---|---|---|
| `M(0.5)` | 闭式解 1.3304 | 1.49e-05 (0.0015%) | ✅ 是 |
| `M(1.0)` | 闭式解 10.0 | 0.0 | ✅ 是 |
| `M(2.0)` | 闭式解 0.3326 | 1.49e-05 (0.0015%) | ✅ 是 |

**结论**：三量全部远优于 3% 精度线（实际 ~1e-5），**独立复核 PASS**。
生态摩擦：开工三查端点（knowledge_base / negative_knowledge_ledger / oss_solutions）
在本环境无 API 路由（与 m29022 审计同况），已用仓内 `docs/knowledge/negative_knowledge.md`
（无本域负面条目）+ 既有测试 + 仓内文档完成等价核验。
