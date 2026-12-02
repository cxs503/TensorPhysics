# 交差审计 m29178 · GAP-PP-2-ICE-STRUCT-PRESSURE-AREA-CALIB

审计单: m29505（board-audit）· 审计对象: m29178（succeeded, TensorPhysics, PR #429 merged）
审计日期: 2026-12-02 · 审计人: board-audit（m29505 工作树）

## 1. 验收三件套核验（逐项）

| 项 | 声称 | 核验结果 | 证据 |
|---|---|---|---|
| run_artifacts | 3 个工件 | **真存在** | `artifacts/ice_pressure_area/calibration_results.json` (15230 B)、`calibration.json` (32316 B)、`reference_table.md` (3382 B)，m29178 工作树实测 ls |
| benchmark ref vs got | 报告含对标数值 | **基准表为空** | `SELECT ... FROM tensor_benchmark_cases WHERE anchor_slug='GAP-PP-2-ICE-STRUCT-PRESSURE-AREA-CALIB'` → **0 行**（ship 角色实测）。全表仅 JOUR-ICE-STRUCT-GUARD 两行（id 156/157，不同锚点）。无注册 ref/tolerance，got 数值无从裁量 |
| repro_cmd 可执行 | 脚本可复现 | **真可执行** | 审计员亲跑 `PYTHONPATH=src python scripts/run_ice_pressure_area_calibration.py`，exit 0，输出与工件一致：design_rule pooled ex=0.45、measured_local ex=0.6181（90% CI 0.495–0.741）、demand bandwidth 1.32–1.74、area ratio 2.3593 |

## 2. 实现实质（L 级证据）

- 真代码：`src/tensorphysics/ice_pressure_area/`（calibrate.py: dl_pool L160 / leave_one_out L199 / meta_regression L222 / demand_bandwidth_study L377；library.py: PressureAreaEntry L141 / PressureAreaLibrary L315）
- 输入→计算→输出闭环：library JSON → DerSimonian-Laird 分层池化 + LOO + 元回归 + 需求带宽研究 → calibration_results.json
- 单测：`tests/test_ice_pressure_area.py`（26 个 test 函数；mission result 声称 37/37 passed，审计员未重跑全量 pytest，仅重跑 repro 脚本）
- 集成调用方：grep src/examples/tests/scripts 全仓，**仅测试与独立脚本引用该模块，无主求解器/平台调用方**

## 3. 判级

| 级 | 判据 | 结论 |
|---|---|---|
| L2 独立功能实现 | 真代码 输入→计算→输出 | **成立**（repro 亲跑通过 + 单测存在） |
| L3 系统集成 | 接入主求解器/平台 | **不成立**：所谓 integration caller 是独立脚本，非主求解器调用 |
| L4 基准验证 | 完整算例+误差分析+可复现，基准判据裁量 | **不成立**：基准表对该锚点 0 行，唯一裁判缺席 |

**verdict = L2**（mission 自报 L3，降级 1 级，差异已写入 evidence.grade_rationale）

## 4. 流程缺陷（非本单判级依据，供返修参考）

1. 基准表未注册该锚点任何 case → L4 永远无法确认；返修须先注册 ref/tolerance 再跑 got。
2. mission `acceptance_criteria_status=not_declared`，交付经 `TP_AUTO_APPROVE_DEV_ACCEPTANCE` 自动批准——无声明判据的自动放行放过了 L3 虚标。
3. 本地 report.json 为 3103 字符 stub（六段关键词全 0 命中）；正式报告在 tensor_reports id=26519。

## 5. 落表

`INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by) VALUES ('TensorPhysics', 'm29178 GAP-PP-2-ICE-STRUCT-PRESSURE-AREA-CALIB', 29505, 2, <JSON>, 'board-audit')` — 已执行，见 verdict_m29178.sql；maturity_gate 自动裁定（confirmed=消账 / reopened=返修）。
