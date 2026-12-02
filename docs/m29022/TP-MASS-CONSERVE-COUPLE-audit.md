# TP-MASS-CONSERVE-COUPLE 独立复核 R1（m29022）——PASS

**锚点**: BENCH-TP-MASS-CONSERVE-COUPLE · **被复核单**: m28997（verdict PASS）· **复核官**: m29022
**结论**: **PASS** —— 独立重跑逐位复现，参考值独立来源核对通过，无造假迹象。

## ① 问题与 ref 出处

案例：双储箱（two-reservoir）耦合总质量守恒（精确不变量）。物理背景：源储箱以恒定速率
rate=1.0 kg/s 经共享场层（FieldStore）向接收储箱转移质量；源每步减去的量与场发布的量、
接收端读回并累加的量是**同一个 float 值（按引用传递）**，故总质量 M(t)=M_src+M_recv 是
耦合系统的精确不变量，参考值 relative_total_mass_drift = 0.0（无量纲）。

- **ref 出处（规格）**: mass conservation law（封闭耦合双储箱系统的精确不变量），
  规格 locator 写的是 `tests/test_coupling_conservation.py`。
- **locator 核对（复核发现）**: `tests/test_coupling_conservation.py` 实为 P189-N01
  跨求解器界面守恒门（FVM-LBM 腔体，Ghia et al. 1982），**不是**双储箱耦合。与本 benchmark
  物理匹配的仓内独立来源是 `tests/test_coupling.py::test_coupled_reservoir_transfers_mass_conservatively`，
  其断言 `source.mass + receiver.mass == approx(initial_total, abs=1e-12)`，与 ref=0.0 及
  1e-9 门一致。ref 数值本身（0.0，精确不变量）正确，无需设计值修正；locator 属规格元数据
  瑕疵，不影响结果。
- **独立解析来源**: 复核官另写纯浮点累加脚本（不经任何 benchmark/编排代码）复算 1000 步
  flux=0.01 的累加漂移，得 5.2864379540551457e-14，与 benchmark 测量**逐位一致**——
  证明漂移纯为浮点舍入（0.01 二进制不可精确表示），场交换层既不丢质量也不重复质量。

## ② 方法与实现

被验对象 = TensorPhysics 编排层（`Simulation` + `CouplingManager` + `FieldStore`，
`src/tensorphysics/{scheduler,coupling,fields}.py`）。机制（读码确认）：

1. 每步：`source.advance` 计算 `flux=min(rate*dt, mass)`，`mass -= flux`；
2. `AFTER_SOLVER(source)` 回调把**同一 float 对象** `source.pending_flux` 发布到
   `FieldStore["transfer.mass"]`（`publish` 按引用存 `data`，不拷贝）；
3. `receiver.advance` 以 `max_age_steps=0` 读回（强制读当前步、拒绝陈旧值），`mass += flux.data`；
4. 总质量漂移 = 两个独立浮点累加器（src 递减 / recv 递增）的舍入残差，与交换层正确性无关——
   交换层若丢/重/陈旧一次，drift 会跳到 ~1e-2 量级（单步 flux/M0），故 1e-9 门对交换缺陷敏感。

复核流程：`git merge --no-edit agent/m28997`（fast-forward，合并提交 dfc292b0）→ 按
verdict.json 的 repro_cmd 配置（steps=1000, dt=0.01，未改任何配置）在本工作树独立重跑 →
独立计算 got 与 rel_error → 核 ref 独立来源 → `git show 32f1835a` 造假检查 → 独立 13 配置
敏感性扫描（不复用上轮 sweep 工件）→ 回归测试。

## ③ 参数表

| 参数 | 值 | 来源 |
|---|---|---|
| steps | 1000 | 规格 suggested_command |
| dt (s) | 0.01 | 规格 suggested_command |
| source_mass0 (kg) | 100.0 | case.json |
| transfer_rate (kg/s) | 1.0 | case.json |
| 单步 flux (kg) | 0.01 | rate×dt |
| 门限 rel_tol | 1e-9 | 规格 tolerance |
| ref | 0.0（精确不变量） | 质量守恒律 |

## ④ 对照表（ref vs got）

| 量 | ref | got（m29022 独立重跑） | 误差 | 判定 |
|---|---|---|---|---|
| relative_total_mass_drift | 0.0 | 5.2864379540551457e-14 | \|got\|=5.29e-14 ≤ 1e-9（ref=0 使相对误差式退化，按已归一化量的绝对漂移判门，余量 7 个量级） | ✅ |
| max_relative_drift（全程轨迹） | 0.0 | 5.2864379540551457e-14 | 同上 | ✅ |
| exchange_balance_abs（recv_received − src_transferred） | 0.0 | 0.0（逐位相等） | 0 | ✅ |
| field_version（发布次数） | steps=1000 | 1000 | 0 | ✅ |
| m_final (kg) | 100.0 | 99.99999999999471 | 5.29e-12 kg（绝对） | ✅ |
| state | finished | finished | — | ✅ |

**与上轮 m28997 verdict 对比**: got 逐位一致（5.2864379540551457e-14），m_final、
source_mass、receiver_mass、exchange_balance_abs、field_version 全部逐位复现。
**是否 <3%**: 是——漂移 5.29e-14 相对 1e-9 门为 5.3e-5（0.0053%），且 ref 为精确不变量
（物理律），无文献数值基准可比，误差判定以门限为准。

## ⑤ 收敛性/敏感性（复核官独立重跑，13 配置）

| 配置 | max_drift | 门内? |
|---|---|---|
| steps=10 / 100 / 1000 / 10000 | 5.68e-16 / 5.12e-15 / 5.29e-14 / **1.70e-13**（最坏） | ✅ 全过 |
| dt=0.001 / 0.01 / 0.1 | 4.77e-14 / 5.29e-14 / 2.29e-14 | ✅ 全过 |
| mass0=1 / 100 / 1e6 | 2.22e-16 / 5.29e-14 / 9.31e-15 | ✅ 全过 |
| rate=0.1 / 1.0 / 5.0 | 4.77e-14 / 5.29e-14 / 2.13e-14 | ✅ 全过 |

两点结论：(a) 漂移随步数增长至多 ~3 个量级（10→10000 步：5.7e-16→1.7e-13），仍比门限低
6 个量级——不变量是**精确的**，不是调参巧合；(b) 所有配置 exchange_balance_abs=0.0，
场交换逐位无损。工件：`runs/TP-MASS-CONSERVE-COUPLE_audit_sweep.json`。

## ⑥ 失败模式、造假检查与工件

**造假检查（git show 32f1835a，m28997 唯一提交）**: 仅新增 6 个文件（benchmarks/ 三件 +
docs/m28997 + runs/ sweep + 回归测试），613 行插入、0 删除；**未改** src/ 编排层、未改任何
既有测试、未改 ref（0.0）或容差（1e-9）、run.py 中 got 由仿真活状态计算
（`abs(m_final-m_initial)/m_initial`）而非硬编码；GATE_REL_TOL=1e-9 与规格一致；
回归测试断言不变量（drift≤1e-9、exchange_balance_abs==0.0、field_version==steps）而非
仅执行代码。**未发现造假迹象。**

**非阻塞观察**（供调度器 owner 参考，不影响本单判定）：
1. dt=0.1×1000 步时调度器以 LIMIT_REACHED 而非 FINISHED 终止（终止判据
   `time+tolerance >= end_time` 的浮点累积边界），守恒仍成立（drift 2.29e-14）；
   规格配置 dt=0.01 正常 FINISHED。
2. 规格 locator 指向错误的测试文件（见①），建议下轮修规格元数据。

**回归测试**: `pytest tests/test_benchmark_mass_conserve_couple.py tests/test_coupling.py`
→ **8 passed**。

**生态摩擦（如实记）**: 开工三查端点（knowledge_base / negative_knowledge_ledger /
oss_solutions）在本环境不可用——:8010 API 无此路由（404），foundation/cq_live_test 库无
对应表；三查未能执行，已如实记录，不影响复核结论（ref 独立来源已用仓内测试+解析复算双路核对）。

**工件路径**:
- `benchmarks/TP-MASS-CONSERVE-COUPLE/audit.json`（本单判定）
- `runs/TP-MASS-CONSERVE-COUPLE_audit_rerun.json`（独立重跑原始输出）
- `runs/TP-MASS-CONSERVE-COUPLE_audit_sweep.json`（独立 13 配置扫描）
- `docs/m29022/audit_drift.png`（漂移图）
- `docs/m29022/TP-MASS-CONSERVE-COUPLE-audit.md`（本报告）
