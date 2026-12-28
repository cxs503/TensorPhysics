# REPORT W1-AG-10 — Two-architecture CI matrix with kernel-path assertions and a CI evidence generator

Mission: `m35830` · Branch: `agent/m35830` · Repo: TensorPhysics
Agenda: `docs/research/hpc_agenda_2026-12.json` item **AG-10**
TensorBench anchor: `TP-CI-ARCH-MATRIX` (`benchmarks/cases/tp_ci_arch_matrix/`)

## ① 目标与口径

**目标**：完成 AG-10 的 CI 实现单——在 TensorPhysics 的 `tests.yml` 上建立
双指令集架构矩阵（x86-64 保留 python 版本矩阵，arm64 用托管 arm64 Linux
runner 跑一个版本），每条腿结束时用 `scripts/ci_evidence.py` 产出
`ci_evidence.json` 并作为 artifact 上传；用 `src/tensorphysics/kernel_path.py`
探针断言目标 ISA 上实际走的是加速内核路径（而非静默标量回退）；本地完成
契约校验（TensorBench `workload.py --evidence`）；交付文档与报告。

**口径**：
- 本单交付 workflow + 探针 + 生成器 + 两份测试 + 本地验证；arm64 腿未真跑，
  在报告里如实写明（无远端/仿真算力）。
- 兄弟仓（TensorLBM、TensorFEM）的腿不在本单；契约保持可扩展。
- 不提交伪造的 `ci_evidence.json`——真实 CI 证据要等合入后 Actions 跑出，
  由后续单取 artifact 回填 TensorBench。
- 硬件只按指令集族泛称（x86-64 / arm64 / 本机实际 ISA），不出现站点/厂商/
  节点/账号/调度器信息。

**取回**：上一张同议程单留下两份干净提交（`7af8da10` 探针、`9b9c3178`
生成器）与一份未提交的 workflow 补丁（`m35816_uncommitted.patch`）。本单
`git cherry-pick 7af8da10 9b9c3178` 成功（无冲突），`git apply` 补丁成功，
随后把 workflow 改动单独提交。

## ② 方法

1. **取回与核对**：cherry-pick 两份提交 → 读探针与生成器源码，核对设计契约
   （探针 ≥2 个带「快路径/回退」分支的内核、`expected_path(arch)` 恒为加速
   路径、回退路径含 `FALLBACK_PATH_TOKENS` 故不可能满足断言；生成器按
   `evidence_contract` 产出 `records[]` 的 8 个字段）。
2. **测试**：`python3 -m pytest -q tests/test_kernel_path.py
   tests/test_ci_evidence.py` → 19 passed（探针正/负控制、生成器契约与
   反伪造检查）。
3. **workflow 收尾**：`git apply` 补丁后做 YAML 静态检查
   （`yaml.safe_load`），确认矩阵 4 条腿、`fail-fast: false`、每条腿
   `if: always()` 生成并上传 `ci_evidence.json` artifact；提交。
4. **契约校验**：在本机用生成器产出一条真实 `run` 记录（`--repo
   TensorPhysics --commit <HEAD> --tests-green true --label run --workflow
   tests.yml`），在 TensorBench `main` 的只读 worktree 里跑
   `workload.py --spec ... --evidence <该文件> --metrics ... --result ...`，
   输出贴进本报告。
5. **文档与全量回归**：写 `docs/ci_arch_matrix.md` 与本报告；全量 pytest
   与干净 main 基线对比（只要求无新增失败）；对每个改动文件跑站点闸门
   （`site_gate.scan_strict` 输出必须为 `[]`）。

## ③ 结果表

### 3.1 测试（本单新增）

| 测试文件 | 结果 |
|---|---|
| `tests/test_kernel_path.py` | 12 passed（含负控制：`force_fallback=True` 与 `TP_KERNEL_PATH_FORCE_FALLBACK=1` 均使断言失败） |
| `tests/test_ci_evidence.py` | 7 passed（含反伪造：`--arch` 与机器 ISA 不符时拒绝写记录） |
| 合计 | **19 passed, 0 failed** |

### 3.2 探针本地结果（本机实际 ISA）

| kernel | 实际路径 | 期望路径 | 断言 |
|---|---|---|---|
| `generalized_eigenvalue` | `scipy_eigh` | `scipy_eigh` | pass |
| `inverse_gaussian_cdf` | `scipy_invgauss` | `scipy_invgauss` | pass |

### 3.3 契约校验（TensorBench `workload.py`，只读检出 `main`）

本地生成一条 `run` 记录（`repo=TensorPhysics`，`commit=<本单 HEAD>`，
`arch=<本机实际 ISA>`，`tests_green=true`，`label=run`，
`workflow=tests.yml`），`workload.py --evidence` 校验结果：

| 指标 | 值 | 说明 |
|---|---|---|
| `kernel_path_asserted` | **1.0** | 探针通过：实际路径 == 期望路径，且无回退 token |
| `architectures_green` | 0.0 | 仅 1 仓 × 1 ISA 腿，未达「≥2 ISA 上 3 仓全绿」 |
| `repositories_green` | 0.0 | 同上 |
| `case_index_complete` | 0.0 | TensorBench 案例索引尚未回填（属兄弟仓） |
| 验收 | failed（1/4） | 结构契约通过；议程指标待真实多架构 CI 证据 |

`workload.py` 对证据文件的结构校验**零错误**（`records` 非空、8 字段齐全、
`tests_green` 为 bool、`label` 在词表内、`kernel_path_probe` 与
`kernel_path_expected` 非空且键集一致、无回退 token、无重复腿），并写出
`metrics.json` 与 `result.json`（`run_id` 由证据 sha256 派生）。

### 3.4 workflow 矩阵（YAML 静态检查通过）

| arch | runner | python-version |
|---|---|---|
| `x86-64` | `ubuntu-latest` | `3.10` |
| `x86-64` | `ubuntu-latest` | `3.11` |
| `x86-64` | `ubuntu-latest` | `3.12` |
| `arm64` | `ubuntu-24.04-arm` | `3.11` |

## ④ 与议程假设的对照

**议程假设**：若三个核心仓在同一提交下于至少两种指令集架构上跑绿核心测试
套件，并断言在目标 ISA 上确实走了向量化或手写内核路径（而非静默回退到
标量），那么非 x86 路径上的编译期回归会被 CI 而不是时序异常抓住。

**本单对照**：
- ✅ 已建立双架构矩阵（`tests.yml` 4 条腿：3×x86-64 + 1×arm64），
  `arch` 只写指令集族。
- ✅ 已建立内核路径断言：`kernel_path.py` 的 `expected_path(arch)` 恒为
  加速路径，回退路径含 `FALLBACK_PATH_TOKENS` 故**不可能**满足断言；
  负控制测试证明 `force_fallback` 下断言必失败——「断言可被回退路径满足」
  这一证伪条件在本实现上不成立。
- ✅ 已建立 CI 证据生成器与 artifact 上传，证据契约与 TensorBench
  `spec.json#evidence_contract` 逐字段对齐（本地校验零结构错误）。
- ⏳ 未完成：真实多架构 CI 证据（arm64 腿未跑、TensorLBM/TensorFEM 腿未
  建、TensorBench 案例索引未回填）——这些是合入后由后续单取 artifact
  回填的步骤，不是本单可本地伪造的。

**结论**：本单把「CI 仍单架构」与「内核路径断言可被回退路径满足」两条
证伪路径都堵上了（矩阵已声明、断言已证明不可被回退满足）；剩余的是
证据回填，属执行时序而非设计缺口。

## ⑤ 注意点 / 未做

- **arm64 腿未真跑**：本单无远端/仿真算力，arm64 腿只在 workflow 中声明，
  由合入后的托管 arm64 runner 执行；本地只做了 YAML 静态检查。
- **本机实际 ISA 非 x86-64**：生成器的反伪造闸门（`--arch` 必须与机器实际
  ISA 一致）使本地记录以本机实际 ISA 家族命名，而非硬标 x86-64——这恰好
  验证了「第三 ISA 构建机」路径（`normalize_arch` 把未知机器映射为其自身
  家族名），也证明反伪造闸门工作正常。
- **未提交任何 `ci_evidence.json`**：本地校验用的证据文件在 `/tmp`，不进
  工作树、不上 GitHub；真实证据由 CI artifact 回填。
- **未动**：既有测试的断言、兄弟仓任何文件、`docs/research/ROADMAP_2026-12.md`
  与 `check_hpc_agenda_2026-12.py`（不在本单范围）。
- **站点闸门**：对全部 6 个改动文件（workflow、探针、生成器、两份测试、
  本文档）`site_gate.scan_strict` 输出均为 `[]`。

## ⑥ 结论

本单交付：双架构 CI 矩阵（`tests.yml`）+ 内核路径探针
（`src/tensorphysics/kernel_path.py`）+ CI 证据生成器
（`scripts/ci_evidence.py`）+ 两份测试（19 passed）+ 契约校验（TensorBench
`workload.py` 对本地记录零结构错误、`kernel_path_asserted=1`）+ 文档
（`docs/ci_arch_matrix.md`）。AG-10 的 CI 实现侧完成；真实多架构证据与
兄弟仓腿由后续单在合入后回填。headline 见任务【己】。
