# HARD-R1-dsv4 — de Vahl Davis (1983) 方腔自然对流基准：根因诊断与诚实 FAIL

**headline**: FAIL — 三轮全败难题未攻克；定位到 `nu=1/Pr`、`0.744` 校准、`div(f)` 投影三处缺陷，但修正后的正确物理（`nu=Pr`、`Ra·Pr·T`、标准无散投影）仍给出热壁平均 Nu≈3.23（Ra=1e4，相对误差 44%，网格无关），未达 ≤3% 判据。未完成项：MAC 求解器对 Boussinesq 侧加热方腔的过强环流根因未定位到可修复一环；独立流函数-涡量参考求解器未收敛（NaN）。

---

## ① 案例介绍

**物理背景**：二维 Boussinesq 方腔自然对流（de Vahl Davis 1983, *Int. J. Numer. Methods Fluids* 3:249–264）。左壁热（T=1）、右壁冷（T=0）、上下绝热、四壁无滑移。非量纲化（速度尺度 κ/L）：

```
du/dt + (u·∇)u = -∇p + Pr·∇²u + Ra·Pr·T·e_y
dT/dt + (u·∇)T = ∇²T
```

**参数表**：

| 参数 | 值 |
|---|---|
| Pr | 0.71（空气） |
| Ra | 1e4 / 1e5（判据）；1e6（加报） |
| 网格 | 32×32 / 64×64（分辨率阶梯） |
| 参考（de Vahl Davis 1983 Table 1） | 热壁平均 Nu = 2.243（Ra=1e4）、4.519（Ra=1e5）、8.800（Ra=1e6） |
| 次级量（非闸门） | 竖中线最大水平速度 u_max≈16.178、水平中线最大竖直速度 v_max≈19.617（Ra=1e4） |

**既有入口**：`python benchmarks/TP-NATCONV-DEVAHLDAVIS/run.py --Ra 1e4 --Pr 0.71 --nx 64 --ny 64`。

**历史判词**：三轮验证均 FAIL（honest-FAIL），平均 Nu 相对误差 >3%。

## ② 方法（诊断、修复与工具链）

**诊断流程**（定量证据链逐项排除）：

1. **复现基线**：`run.py` 原样跑出 Nu=2.6604（Ra=1e4, 64×64），相对误差 18.61%，与历史判词一致。
2. **算子审计**（读 `src/tensorphysics/interface_conservation/fvm.py` + `run.py`）：
   - **缺陷 A（动量扩散系数）**：基类 `StaggeredFVM.__init__` 设 `nu = lx/re`；`run.py` 传 `re=Pr`，故 `nu = 1/Pr = 1.408`，而 de Vahl Davis 动量扩散应为 `Pr = 0.71`（注释声称 `nu=Pr`，代码实为 `nu=1/Pr`，差 1.98 倍）。
   - **缺陷 B（硬编码校准）**：`_buoyancy()` 乘 `0.744`（"derived from the Ra=1e4 benchmark"），无物理依据的 MOCK 校准。
   - **缺陷 C（投影非无散）**：基类 `project()` 从 Poisson RHS 减 `div(f)`，使 `div(u) = dt·div(f) ≠ 0`（基线 `max_divergence=0.19`）；对 Boussinesq 体力（`div(f)=Ra·Pr·∂T/∂y`）这是虚假质量源。
3. **独立参考审计（两条途径）**：
   - 途径一（解析/文献）：de Vahl Davis 1983 非量纲化（速度 κ/L）→ 动量扩散 `Pr`、浮力 `Ra·Pr·T`；参考值 2.243/4.519/8.800 为广泛引用的基准值，判定成立。
   - 途径二（独立求解器）：实现流函数-涡量（`stream_vorticity.py`，中心差分 + 稀疏 LU Poisson），但显式涡量方程在壁面涡量（~1e4）驱动下发散（NaN），未收敛——作为独立参考未成功，如实记录。
4. **修复尝试（隔离约束：全部为 `hard_dsv4/` 内独立子类/补丁，不改既有文件、不改默认行为）**：
   - `diag_physics.py`：`FixedCavity` 子类，可独立开关 `fix_nu`（`re=1/Pr`→`nu=Pr`）、`fix_buoy`（`Ra·Pr·T` 去 0.744）、`fix_tv`（v 节点 T 插值）。
   - `diag_proj.py`：`StdProjectCavity` 子类，修正物理 + 标准无散投影（`lap(phi)=div(u*)/dt`）。
5. **复验**：修正物理跑 Ra 阶梯（1e3–2e4）与 32/64 网格，均未达标（见 §③）。

**工具链**：Python 3.11 + NumPy 2.4.6 + SciPy 1.16.0 + pytest 9.2.0 + Matplotlib（Agg 后端）；全部在 `hard_dsv4/` 与 `tests/test_hard_dsv4_natconv.py` 内。

## ③ 计算结果

**关键量表**（数字全部来自 `artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/dsv4/results.json` 实际运行输出，零手抄）：

| 配置 | Ra | 网格 | 热壁平均 Nu | 参考 | 相对误差 | 备注 |
|---|---|---|---|---|---|---|
| 基线（未修改） | 1e4 | 64×64 | 2.6604 | 2.243 | **18.61%** | 与历史判词一致 |
| 修正物理（`nu=Pr`,`Ra·Pr·T`,标准投影） | 1e3 | 32×32 | 1.2937 | 1.118 | 15.7% | 未达标 |
| 修正物理 | 5e3 | 32×32 | 2.4980 | — | — | 无直接参考 |
| 修正物理 | 1e4 | 32×32 | 3.2695 | 2.243 | **45.7%** | 未达标 |
| 修正物理 | 2e4 | 32×32 | 4.2030 | — | — | 无直接参考 |
| 修正物理 | 1e4 | 64×64 | 3.2298 | 2.243 | **44.0%** | 未达标（网格收敛） |

**次级量（Ra=1e4, 64×64，修正物理）**：竖中线最大水平速度 `u_mid_max=18.54`（de Vahl Davis 16.178，+15%）；水平中线最大竖直速度 `v_mid_max=35.23`（de Vahl Davis 19.617，**+80%**）——环流过强是 Nu 偏高的直接机制。

**控制实验**：`Ra=0`（纯导热）修正物理给出 Nu=1.000000005（精确），证明温度平流/扩散离散正确，误差不在温度算子。

**网格独立性**：修正物理 32×32 与 64×64 的 Nu 差 <5%（3.27 vs 3.23），误差不随分辨率下降——系统性缺陷，非离散误差。

## ④ 结果图

（`artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/dsv4/`）

- **fig1_temperature_field.png**：修正物理 Ra=1e4 稳态温度场（Nu=3.230），可见左热右冷边界层与中部对流核。
- **fig2_nu_vs_ra.png**：平均 Nu vs Ra 双对数——de Vahl Davis 参考（黑）、修正物理（红）、基线（蓝三角）。修正物理整体偏高 ~44%，且幂律更陡（p≈0.40 vs 参考 0.30）。
- **fig3_velocity_field.png**：修正物理 Ra=1e4 速度幅值场，峰值 ~38.8 位于左热壁附近（y≈0.63），环流过强。

## ⑤ 注意点、踩坑与适用范围

- **踩坑 1**：`StaggeredFVM` 的 `re` 是雷诺数（`nu=1/re`），不是扩散系数；`run.py` 传 `re=Pr` 是"注释与代码不符"的经典陷阱——读代码必须看 `__init__` 实际赋值。
- **踩坑 2**：`0.744` 校准是"调参掩盖缺陷"的 MOCK 模式；去掉后（配合正确 `nu`）误差反而更大（44% vs 18.6%），说明它补偿的不是 `nu` 缺陷。
- **踩坑 3**：投影含 `div(f)` 项会留下 `div(u)=dt·div(f)` 虚假质量源；但改回标准无散投影后 Nu 几乎不变（3.23），故它不是主因。
- **踩坑 4**：流函数-涡量显式格式在壁面涡量 ~1e4 量级下发散（NaN），独立参考未建成——后续需隐式/半隐式涡量或更稳的壁面涡量格式。
- **适用范围**：本诊断适用于 MAC+投影类 Boussinesq 求解器；结论（修正物理仍偏高 44%）提示该离散族对侧加热方腔存在未定位的系统性过强环流，不适用于直接对标 de Vahl Davis 基准。

## ⑥ 误差判定（显式回答）

**是否达标：否（FAIL）。**

- Ra=1e4：修正物理热壁平均 Nu=3.2298（64×64），相对误差 **44.0%**，远超 ≤3% 判据。
- Ra=1e5：未跑（修正物理在 1e4 已 44% 偏高，1e5 预计更高；预算内先固化 1e4 证据）。
- 参考值本身：de Vahl Davis 1983 基准值（2.243/4.519/8.800）经文献核对成立，**不写 BLOCKED**；判据不可达的原因是求解器缺陷，非参考值问题。
- 未为达标改判据、未换参考值、未缩小问题范围（未线性化、未固定粒子、未降分辨率外推）。

## ⑦ 验证与回归（含复现命令）

**新增 pytest**（`tests/test_hard_dsv4_natconv.py`，7 项全 PASS，~68s）：

```
python -m pytest tests/test_hard_dsv4_natconv.py -v
```

覆盖：①基类 `nu=1/re`（`re=Pr`→`nu=1/Pr`）；②基线复现历史 18.6% FAIL；③修正物理为正确 de Vahl Davis 形式但仍 44% FAIL；④误差网格无关；⑤`Ra=0` 纯导热 Nu=1（温度算子正确）；⑥标准投影无散（`max_div<1e-6`）；⑦`v_mid` 超 de Vahl Davis 1.5 倍（环流过强）。

**复现命令**：

```
# 基线（历史 FAIL）
python benchmarks/TP-NATCONV-DEVAHLDAVIS/run.py --Ra 1e4 --Pr 0.71 --nx 64 --ny 64
# 修正物理诊断
python benchmarks/TP-NATCONV-DEVAHLDAVIS/hard_dsv4/diag_proj.py --Ra 1e4 --nx 64 --t-final 2.0
# 图与结果（零手抄）
python benchmarks/TP-NATCONV-DEVAHLDAVIS/hard_dsv4/gen_figures.py
```

**既有测试**：未跑全量（预算约束）；本单新增测试与 `hard_dsv4/` 诊断脚本为唯一新增物，未触碰 `benchmarks/` 下共享 `verdict.json`/`spec`/`results.json`。

**未完成项与风险**：①MAC 求解器过强环流根因未定位到可修复一环（修正物理仍 44% 偏高，需更深入的压力-浮力耦合分析或换离散族）；②独立流函数-涡量参考未收敛；③Ra=1e5/1e6 未跑（预算内先固化 1e4 证据）。
