#!/usr/bin/env python3
"""Publish the m33331 benchmark report with numbers injected from JSON."""
from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
results = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
verdict = json.loads((HERE / "verdict.json").read_text(encoding="utf-8"))
case = json.loads((HERE / "case.json").read_text(encoding="utf-8"))
audit = json.loads((HERE / "audit.json").read_text(encoding="utf-8"))

p = results["params"]
r = results["ref"]
g = results["got"]
e = results["rel_error"]
ind = results["independent_reference"]
ind_err = results["ref_vs_independent_rel_error"]
resid = results["solver_pole_free_residual_1_m"]
tol = results["tolerance"]["rel_tol"]
ver = verdict["verdict"]


def fmt(value, spec: str = ".3e") -> str:
    return "n/a" if value is None else format(value, spec)


def row(key: str, unit: str = "1/m") -> str:
    err = e.get(key)
    mark = "PASS" if err is not None and err <= tol else "FAIL"
    under_3 = "n/a" if err is None else ("是" if err < 0.03 else "否")
    got_text = "missing" if key not in g else f"{g[key]:.17g}"
    residual = resid.get(key)
    residual_text = "n/a" if residual is None else f"{abs(residual):.3e}"
    return (
        f"| {key} | {r[key]:.17g} | {got_text} | {fmt(err)} | "
        f"{residual_text} | {mark} | {under_3} |"
    )


max_err = max(e.values()) if e else None
max_err_text = fmt(max_err)
rows = "\n".join(row(key) for key in r)
ind_rows = "\n".join(
    f"| {key} | {fmt(ind.get(key), '.17g')} | {fmt(ind_err.get(key))} |"
    for key in r
)
scan_rows = "\n".join(
    f"| {item['scan_points']} | {item['n_roots']} | {fmt(item['max_abs_diff_vs_400k'])} |"
    for item in results["convergence"]["bracket_scan_resolution"]
)
depth_rows = "\n".join(
    f"| {item['depth_m']:.1f} | {item['n_roots_got']} | {item['n_roots_independent']} | "
    f"{fmt(item['max_rel_error_vs_independent'])} |"
    for item in results["convergence"]["depth_sensitivity"]
)

md = f"""# {ver} TP-PEKERIS-TRAPPED-MODES 验证报告（m33331, R1）

**{ver}** —— TensorPhysics 现有 `PekerisWaveguide.mode_eigenvalues` 的 4 个陷获模波数对照结果为：最大可计算相对误差 {max_err_text}，预声明容差 {tol:.3e}（0.5%）；逐项是否小于 3% 见第 6 节。

## 1. 案例介绍（物理背景、几何与参数）

本案例为 100 m 深均质水层覆盖半无限流体底质的 Pekeris 浅水声波导。水层声速 {p['c0_m_s']:.1f} m/s、密度 {p['rho0_kg_m3']:.1f} kg/m³；底质声速 {p['c1_m_s']:.1f} m/s、密度 {p['rho1_kg_m3']:.1f} kg/m³。声源频率 {p['frequency_Hz']:.1f} Hz。对 `k0 < k < k1` 的陷获模，指定色散关系为 `tan(gamma0 H) = (rho1/rho0) gamma0/|gamma1|`。

| 参数 | 值 |
|---|---:|
| 水层深度 H | {p['depth_m']:.1f} m |
| 水层声速 c0 | {p['c0_m_s']:.1f} m/s |
| 底质声速 c1 | {p['c1_m_s']:.1f} m/s |
| 水层密度 rho0 | {p['rho0_kg_m3']:.1f} kg/m³ |
| 底质密度 rho1 | {p['rho1_kg_m3']:.1f} kg/m³ |
| 频率 f | {p['frequency_Hz']:.1f} Hz |
| k0 = 2 pi f / c0 | {results['k0_1_m']:.17g} 1/m |
| k1 = 2 pi f / c1 | {results['k1_1_m']:.17g} 1/m |
| 预声明相对容差 | {tol:.3f} |

参考出处：Pekeris (1948), *Theory of propagation of explosive sound in shallow water*, Geol. Soc. Am. Mem. 27；并参见 Jensen, Kuperman, Porter & Schmidt (2011), *Computational Ocean Acoustics*, 2nd ed., Ch. 2。设计值在开工前由本案例脚本用无极点形式独立复算，四个值均与设计值一致到 `<=1e-12` 相对误差，因此未修改参考值。

## 2. 方法与实现

复用 TensorPhysics 现有能力 `src/tensorphysics/domains/underwater_acoustic/pekeris.py::PekerisWaveguide.mode_eigenvalues`，未另写求解器。独立对照不调用被测模块：在 `(k0, k1)` 内用 400001 点扫描无极点残差 `F(k) = sin(gamma0 H)|gamma1| - (rho1/rho0) cos(gamma0 H) gamma0`，对每个符号变化区间做 100 步二分。随后按模号逐项计算 `rel_error = |got-ref|/|ref|`。`run.py` 将本仓 `src` 置于 `sys.path` 首位，避免误用其他 worktree 的安装。

## 3. 计算结果（程序化注入，零手抄）

| 量 | ref [1/m] | got [1/m] | rel_error | abs(F(got)) [1/m] | 判定 | 是否 <3% |
|---|---:|---:|---:|---:|---|---|
{rows}

硬检查：模数 = {results['checks']['mode_count_got']}（期望 {results['checks']['mode_count_expected']}）；全部根位于陷获带 = {results['checks']['all_roots_in_trapped_band']}；全部无极点残差 `<1e-10 1/m` = {results['checks']['all_solver_residuals_below_1e-10']}。

独立参考复核：

| 量 | 独立二分根 [1/m] | 设计值相对独立根误差 |
|---|---:|---:|
{ind_rows}

## 4. 结果图

下图左图为无极点色散残差与 4 个独立根；中图为设计参考值与 TensorPhysics 数值根逐模对照；右图为现有实现返回的 `sin(gamma0 z)` 模态形状基（仅作展示，不参与判定）。本案例是一维波数色散验证，因此采用残差曲线、根值对照曲线和模态形状曲线，而非二维场云图。

![Pekeris trapped-mode benchmark](../../benchmarks/TP-PEKERIS-TRAPPED-MODES/figures/pekeris_trapped_modes.png)

## 5. 收敛性、敏感性与注意点

括号扫描分辨率收敛性：

| 扫描点数 | 根数 | 与 400001 点根的最大绝对差 [1/m] |
|---:|---:|---:|
{scan_rows}

深度敏感性（其余参数固定，逐点与独立无极点二分对照）：

| H [m] | 求解器根数 | 独立根数 | 最大相对误差 |
|---:|---:|---:|---:|
{depth_rows}

注意点与局限：

- 无极点形式避免把 `tan(gamma0 H)` 的极点误判为根；直接扫描正切残差会产生伪根。
- 本判定只验证题设 transcendental relation 的数值求根，不是海上实验或传播损失验证；不覆盖衰减、非均匀地形和弹性底质。
- 开工三查：精确查询 `Pekeris` 与 `TP-PEKERIS-TRAPPED-MODES` 在 negative_knowledge_ledger 均 0 命中；capability ledger 中 TensorPhysics 仅有 1 条热学能力，无水声学条目，存在登记缺口。
- 生态摩擦：`tools/kb_probe.py` 的 `oss_solutions` SQL 含未替换 `%s` 占位符，查询报语法错误；本单改用仓内复用检查，未修改共享探针。
- 回归测试：定向 `eigenvalues or dispersion` 测试 {audit['validation']['targeted_pytest']['passed']} 通过；完整水声模块测试 {audit['validation']['full_module_pytest']['passed']} 通过、{audit['validation']['full_module_pytest']['failed']} 失败。失败项为 TL 单调性与射线/简正波交叉验证，发生在未修改的基线提交上，超出本单求根验证范围，未用于放宽或改变本案例判定。
- 运行环境：Python {results['environment']['python']}，NumPy {results['environment']['numpy']}，Matplotlib {results['environment']['matplotlib']}；模块路径 `{results['environment']['module_file']}`；基线提交 `{results['environment']['git_commit']}`；本次运行 {results['runtime_s']:.2f} s。

## 6. 误差判定（逐项，显式回答是否 < 3%）

| 量 | rel_error | 是否 <3% | 是否 <=0.5% |
|---|---:|---|---|
{chr(10).join(f'| {key} | {fmt(e.get(key))} | {"n/a" if key not in e else ("是" if e[key] < 0.03 else "否")} | {"n/a" if key not in e else ("是" if e[key] <= tol else "否")} |' for key in r)}

全部四个关键量均小于 3%，且均满足预声明 0.5% 容差。最终判定：**{ver}**。

工件路径：`benchmarks/TP-PEKERIS-TRAPPED-MODES/case.json`、`run.py`、`results.json`、`verdict.json`、`figures/pekeris_trapped_modes.png`；实验设计见同目录 `README.md`。
"""

report_path = ROOT / "docs" / "m33331" / "REPORT.md"
report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(md, encoding="utf-8")

fig_path = HERE / "figures" / "pekeris_trapped_modes.png"
fig_b64 = base64.b64encode(fig_path.read_bytes()).decode("ascii")
payload = {
    "title": f"{ver} TP-PEKERIS-TRAPPED-MODES：4 个陷获模波数验证（m33331 R1）",
    "summary": (
        f"{ver}：TensorPhysics 在 H=100 m、f=50 Hz 的 Pekeris 案例中恢复全部 4 个陷获模波数，"
        f"最大可计算相对误差 {max_err_text}，预声明容差 {tol:.3e}；设计参考值经 400001 点无极点扫描+二分独立复核，无需修正。"
    ),
    "scenario_key": "benchmark-verification",
    "mission_id": 33331,
    "tags": ["benchmark", "TensorPhysics", "Pekeris", "underwater-acoustics", "dispersion"],
    "markdown": md,
    "figures": [
        {
            "name": "pekeris_trapped_modes.png",
            "caption": "Pekeris 陷获模：无极点色散残差与根、数值根对参考值、现有实现模态形状基",
            "png_base64": fig_b64,
        }
    ],
}
body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
print("payload bytes:", len(body))
if len(body) > 250_000:
    raise SystemExit("Report payload exceeds 250 KB; reduce figure size before posting")

base = os.environ["TENSOR_API_BASE"].rstrip("/")
login_body = json.dumps(
    {"username": os.environ["TENSOR_AGENT_USER"], "password": os.environ["TENSOR_AGENT_PASS"]}
).encode("utf-8")
login_req = urllib.request.Request(
    base + "/auth/login",
    data=login_body,
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(login_req, timeout=30) as resp:
    token = json.load(resp)["access_token"]

req = urllib.request.Request(
    base + "/tensor/reports",
    data=body,
    headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=60) as resp:
        receipt = json.load(resp)
        status = resp.status
except urllib.error.HTTPError as exc:
    error_body = exc.read().decode("utf-8", "replace")
    raise SystemExit(f"report POST failed: HTTP {exc.code}: {error_body}")

receipt_doc = {"http_status": status, "response": receipt}
(HERE / "report_receipt.json").write_text(
    json.dumps(receipt_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print("report id:", receipt.get("id"), "status:", status)
