# PASS — 独立复核 R1：TP-ICE-PLATE-CIRC（m30847 验证单）

**Mission**: m30943 · **Anchor**: BENCH-TP-ICE-PLATE-CIRC · **Reviewed**: m30847 (PASS 声明)
**Verdict**: **PASS** — 上轮报告可信，参考值、FEM 实现、可复现性、无造假迹象全部独立确认。

---

## ① 问题 + ref 出处

**案例**：简支圆板（半径 a=1 m）受均布载荷 q=1e4 Pa，FEM 中心挠度 vs Timoshenko 闭式解。
物理方程（轴对称 Kirchhoff-Love）：`D·(1/r)·d/dr[r·d/dr((1/r)·d/dr(r·dw/dr))] = q`。

**参考值**（规格）：`w_center = 0.00063702 m`，出处 Timoshenko & Woinowsky-Krieger (1959) *Theory of Plates and Shells* 2nd ed., **Eq. (252.3)**：
`w0 = q·a⁴·(5+ν)/[64·D·(1+ν)]`。

**独立核验**（三路）：
1. **直接公式求值**：`1e4·5.3/(64·1e6·1.3) = 6.370192307692308e-4 m`（全精度），规格值 0.00063702 即其 5 位有效数字舍入，相对差 1.2e-6（纯舍入）。
2. **独立数值方法**：本审计用 4 阶有限差分离散 `D·∇⁴w=q`（与 Hermite FEM 完全无关），N=40→320 单调收敛至 6.370192e-4 m（N=320 误差 0.72%）。
3. **仓内独立文献**：`docs/ICE_BREAKING_FEM_KIRCHHOFF.md` 参考文献表引用同一著作（Timoshenko & Woinowsky-Krieger 1959, Ch. 8）。

**来源对得上 → 不 FAIL**。

## ② 方法与实现

- **FEM**（`src/tensorphysics/plate_shell/circular_plate_fe.py`）：径向 Hermite 三次单元，每节点 2 DOF (w, dw/dr)，4×4 单元刚度阵由变分形式 `U=πD∫[r·w''²+2ν·w'·w''+(1/r)·w'²]dr` 组装，含 **2π 周向积分因子**；首单元（r=0 附近）用 32 个 Gauss 点处理 1/r 奇性，其余 4 点；稀疏矩阵 + `spsolve`。
- **边界条件**：r=0 处 dw/dr=0（对称）；r=a 处 w=0（DOF ndof-2），M_r=0 为自然边界（斜率 DOF 自由）。
- **复现**：按 `verdict.json` 的 `repro_cmd` 原样重跑（配置未改动），3.7 s 完成，**逐位复现**原报告 got。

## ③ 参数表

| 参数 | 值 | 单位 |
|---|---|---|
| 半径 a | 1.0 | m |
| 均布载荷 q | 1e4 | Pa |
| 弯曲刚度 D | 1e6 | N·m |
| 泊松比 ν | 0.3 | — |
| 单元数 n_elem | 8 | — |
| 容差 rel_tol | 0.02 (2%) | — |

## ④ 对照表（ref vs got + 误差）

| 量 | ref（独立公式） | got（FEM 重跑） | 相对误差 | 判定 |
|---|---|---|---|---|
| w_center [m] | 6.370192307692308e-4 | 6.37023078963528e-4 | **6.04e-6 (0.0006%)** | ✅ < 2% |

收敛性（FEM 自身网格加密）：n=4: 0.0086% → n=8: 0.0006% → n=16: 0.00004% → n=32: 0.000003%，每加密一倍误差降 ~14–15×，符合三次 Hermite 的 O(h⁴) 收敛——**真收敛，非凑巧**。

## ⑤ 收敛性 / 敏感性（≥2 点）

1. **FEM 网格收敛**：4→8→16→32 单元，误差 0.0086%860→0.0006%→0.00004%→0.000003%，单调 O(h⁴) 趋势，n=8 已远低于 2% 门。
2. **独立方法交叉验证**：4 阶有限差分（完全不同的数值路径）N=40→320 单调收敛至同一解析值（5.71%→0.72%），证明解析参考值本身正确、FEM 结果落在真解上。
3. **确定性**：重跑逐位复现原 got（0.000637023078963528），无随机性/无硬编码。

## ⑥ 失败模式与工件路径

- **未发现失败模式**：参考值三路独立核验一致；FEM 为真实组装（非硬编码）；无造假迹象（`git diff agent/m30847~1 agent/m30847` 仅新增 6 个文件，ref/容差与规格逐字一致）。
- **工件**：`benchmarks/TP-ICE-PLATE-CIRC/{case.json, run.py, verdict.json, aud.json}` · `artifacts/TP-ICE-PLATE-CIRC/{results.json, deflection_profile.png}` · `src/tensorphysics/plate_shell/circular_plate_fe.py`。
- **生态摩擦**：无（本地 3.7 s 完成，未触发 cluster 队列）。

**结论**：m30847 的 PASS 声明经独立复核成立。参考值正确、实现真实、可复现、无篡改。
