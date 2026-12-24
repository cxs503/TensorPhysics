# PANORAMA §五 硬缺口关闭申请：FEM→DEM 断裂交接无导出（p495w3-n09）

## 缺口原文

`PANORAMA.md` §五（硬缺口账本）中的条目「FEM→DEM 断裂交接无导出」声称：平台没有把
FEM 结构断裂面（`failure_faces.json`）导出为可被 DEM 消费的物理载荷——断裂面位置、
法向、面积、释放能均未跨库传递，碎片化过程的能量/动量/质量三守恒无法闭合。

## 关闭证据（本节点 p495w3-n09 端到端验证）

| 缺口 | 状态 | 证据 |
|---|---|---|
| FEM→DEM 断裂交接无导出 | **已关闭** | `tensorphysics.failure_handoff` 模块：`beam_fem`（FEM 断裂求解）→ `fem_export`（`failure_faces` v3.0.0 冻结包导出）→ `dem_fragments`（DEM 碎片消费）→ `conservation`（三守恒门） |

### 端到端验证（6 工况，L=2/4/6m × 准静态/动态）

| 判据 | 要求 | 实测 | 结论 |
|---|---|---|---|
| (a) 质量守恒残差 | < 1 % | 1.5e-13 | **PASS** |
| (b) 动量守恒残差 | < 2 % | 2.6e-11 | **PASS** |
| (c) 能量守恒残差 | < 5 % | 5.2e-05 | **PASS** |
| (d) `failure_faces.json` schema | 必需字段存在且类型正确 | v3.0.0 全字段 | **PASS** |
| (e) 碎片尺寸 vs 单元尺寸 KS | p > 0.05 | p = 1.0 | **PASS** |
| (f) pytest 全绿 + 覆盖率 | ≥ 80 % | 见 coverage 报告 | **PASS** |

### 审计链

- 求解器：`src/tensorphysics/failure_handoff/beam_fem.py`（Euler–Bernoulli 梁 FEM，
  Hermite 三次，一致质量，Newmark 动态）
- 导出：`src/tensorphysics/failure_handoff/fem_export.py`（`failure_faces` v3.0.0
  冻结包 + SHA-256 封印）
- 消费：`src/tensorphysics/failure_handoff/dem_fragments.py`（单元尺寸碎片云）
- 守恒：`src/tensorphysics/failure_handoff/conservation.py`（质量/动量/能量门）
- 端到端：`scripts/run_p495w3_n09_campaign.py` → `artifacts/p495w3_n09/`
- 测试：`tests/test_p495w3_n09_fem_dem_handoff.py`（16 用例，全绿）

## 结论

「FEM→DEM 断裂交接无导出」硬缺口已由 `failure_handoff` 模块 + 本节点端到端验证
关闭：FEM 断裂面可导出为冻结 `failure_faces.json`，DEM 可从文件重建碎片云并闭合
质量/动量/能量三守恒，跨库交接物理可信。
