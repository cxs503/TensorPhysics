# PASS — TP-POISEUILLE-CHANNEL 独立复核 R1（audit m33337）

## 1. 问题与参考值出处

本单为 benchmark 专项独立复核：不信任上轮 m33330 的 PASS 报告，独立重跑并核验。案例为两平行无滑移壁面间的稳态平面 Poiseuille 流（D2Q9 LBM），渠道高度 H=41 晶格单位，运动黏度 ν=(τ−0.5)/3=0.1，体力 F=2e-5。稳态解析解

$$u(y)=\frac{F\,y(H-y)}{2\nu},\qquad u_{max}=\frac{F H^2}{8\nu}.$$

参考值 0.042025 的出处：Poiseuille (1840)；Batchelor (1967) *An Introduction to Fluid Dynamics* §4.2（稳态单向流，含平行板间 Poiseuille 流）。**独立来源核验**：① 公式可独立复算——float/Decimal/Fraction/τ 消元四条路径均得 0.042025（Fraction=1681/40000）；② 仓内独立文档 `src/tensorphysics/cross_solver_adjudication/sph_lbm_anchors.py` 以 G（压力梯度）/μ（动力黏度）记同一公式 `u_max = G H²/(8μ)`，与本案 F/ν 记法等价；③ 知识库/OSS 引擎当时离线（engine_offline，已如实记录），故以②+标准文献为独立来源。来源对得上，不判 FAIL。

## 2. 方法与实现（独立复核路径）

- **接力**：`git merge --no-edit agent/m33330` 为 fast-forward（a9710f0a→7d64f36e），上轮 16 个工件全部并入本工作树。
- **重跑**：按 `verdict.json` 的 `repro_cmd` 原样执行（`--tol 1e-12` 与 case.json 默认 tol 一致，配置未改动）：
  `python benchmarks/TP-POISEUILLE-CHANNEL/run.py --nx 4 --ny 41 --tau 0.8 --force 2e-05 --max-steps 200000 --tol 1e-12`
- **求解器**：`src/tensorphysics/cross_solver_attribution/lbm.py::lbm_poiseuille`——真实 D2Q9 BGK 碰撞 + Guo 体积力（前导项）+ 周期 x + 半程反弹壁面；峰值取 x 平均剖面 `max_y u_x(y)`。
- **独立探针**（复核官自加，非上轮内容）：F=1e-5/2e-5/4e-5 三档力标度测试，验证峰值随力线性（比值 4.00000024）且相对误差恒定 ~3.094e-4——这是真实求解器而非硬编码答案的特征。

## 3. 参数表

| 参数 | 值 |
|---|---:|
| nx | 4 |
| ny = H | 41 |
| tau | 0.8 |
| nu | 0.10000000000000002 |
| force F | 2e-05 |
| tol | 1e-12 |
| max_steps | 200000 |
| 实际停止步数 | 29036 |
| 求解器残差 | 1.000137e-12 |
| 重跑耗时 | 18.027 s |
| Python / NumPy | 3.11.6 / 2.4.6 |
| 平台 | loongarch64 (Linux-6.6.52) |

## 4. 对照表（ref vs got + 误差判定）

| 量 | 参考值 | 独立重跑 got | 相对误差 | 阈值 | 判定 |
|---|---:|---:|---:|---:|---|
| peak_velocity_u_max | 0.042025 | 0.0420119982986 | 3.093802e-04 | 1.00% | ✅ |

**是否 <3%：是。** 相对误差 0.030938%，远小于 3%，亦满足本单 1% 验收阈值。上轮 m33330 报告值（got=0.042011998298573855、rel_error=3.093802e-04、steps=29036、residual=1.000137e-12）与本次独立重跑**逐位一致**（确定性复现），无夸大。

## 5. 收敛性与敏感性（至少两点）

1. **网格收敛**：固定解析峰值（F 按 (41/ny)² 缩放）下，ny=21→31→41 峰值相对误差单调下降 1.179e-3 → 5.411e-4 → 3.094e-4，呈收敛趋势；停止步数 8208→17140→29036 随网格增大而增加，符合低力高黏慢弛豫的物理预期。
2. **nx 不变性**：nx=4→8 峰值绝对差 0.000e+00、剖面最大差 0.000e+00，与周期 x 方向不变性一致；同输入重复（repeat_check）峰值差 0.0、步数差 0，完全一致。
3. **力标度**（复核官独立探针）：F 翻倍峰值精确翻倍（比值 4.00000024），相对误差恒定，排除硬编码。

## 6. 失败模式、造假检查与工件路径

- **造假检查**：`git diff a9710f0a..7d64f36e`（上轮提交 vs 其父）仅新增 16 个 benchmark 文件；求解器 `lbm.py` 0 行改动；未改任何 ref/容差；got 非硬编码（见 §5.3 力标度探针）。**未发现造假迹象**。
- **失败模式**：本单无失败。知识库/OSS 引擎离线（engine_offline）已如实记录为三查限制，不构成证据缺口（以仓内公式文档+标准文献补足）。
- **工件**：`benchmarks/TP-POISEUILLE-CHANNEL/audit.json`（本单裁决）、`results.json`/`verdict.json`（重跑）、`profile.csv`、`sensitivity.json`、`repeat_check.json`、`figures/*.png`、`docs/m33337/REPORT.md`。
- **生态摩擦**：知识库与 OSS 检索引擎离线；上轮已记录，本单沿用其 preflight 记录并补充独立探针。
