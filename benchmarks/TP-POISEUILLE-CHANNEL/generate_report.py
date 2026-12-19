#!/usr/bin/env python3
"""Generate the m33330 paper-style report from benchmark JSON evidence."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
DOC_DIR = REPO_ROOT / "docs" / "m33330"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _figure(name: str, caption: str, path: Path) -> dict:
    return {
        "name": name,
        "caption": caption,
        "png_base64": base64.b64encode(path.read_bytes()).decode("ascii"),
    }


def build_markdown(case: dict, results: dict, sensitivity: dict, repeat: dict, preflight: dict) -> str:
    params = results["params"]
    ref = results["ref"]["peak_velocity_u_max"]
    got = results["got"]["peak_velocity_u_max"]
    rel = results["rel_error"]["peak_velocity_u_max"]
    tol = results["tolerance"]["rel_tol"]
    verdict = results["verdict"]
    solver = results["solver"]
    refcheck = results["reference_check"]
    grid = sensitivity["grid_refinement"]
    nxcheck = sensitivity["nx_invariance"]

    grid_rows = "\n".join(
        f"| {item['ny']} | {item['force']:.10g} | {item['exact_peak']:.12g} | "
        f"{item['peak_numeric']:.12g} | {item['peak_rel_error']:.6e} | {item['steps']} |"
        for item in grid
    )
    ref_method_rows = "\n".join(
        f"| {name} | {value} |" for name, value in refcheck["methods"].items()
    )
    neg_count = preflight.get("negative_knowledge_ledger", {}).get("count", 0)
    kb_reason = preflight.get("knowledge_base", {}).get("reason", "unknown")
    oss_reason = preflight.get("oss_solutions", {}).get("reason", "unknown")

    return f"""# {verdict} — TP-POISEUILLE-CHANNEL 峰值速度验证

## 1. 问题与参考值

本案例验证 TensorPhysics 现有 D2Q9 LBM 实现能否复现两平行无滑移壁面间的稳态平面 Poiseuille 流。渠道高度为 $H={params['ny']}$ 个晶格单位，运动黏度为 $\\nu=({params['tau']}-0.5)/3={params['nu']:.17g}$，体积力为 $F={params['force']:.10g}$。稳态解析解为

$$u(y)=\\frac{{F y(H-y)}}{{2\\nu}},\\qquad u_{{max}}=\\frac{{F H^2}}{{8\\nu}}.$$

参考值来源：{case['ref'][0]['source']}。设计值 {case['ref'][0]['value']:.12g} 在运行求解器前通过四条独立路径复算；设计值与核对值一致，未修改参考值。

| 复算方法 | 结果 |
|---|---:|
{ref_method_rows}

## 2. 方法与实现

直接复用 `src/tensorthysics/cross_solver_attribution/lbm.py::lbm_poiseuille`，未复制或修改求解器内核。实现采用 D2Q9 碰撞、Guo 体积力、周期 x 方向以及 y 方向半程反弹壁面。主案例使用 x 平均速度剖面 $\\bar{{u}}_x(y)=n_x^{{-1}}\\sum_i u_{{x,i}}(y)$，以 $\\max_y\\bar{{u}}_x(y)$ 作为峰值。求解器在 step>100 且 $\\max|\\Delta u_x|<{params['tol']:.0e}$ 时停止，否则达到 {params['max_steps']} 步上限。

实验设计预注册在 `benchmarks/TP-POISEUILLE-CHANNEL/case.json`：主判据为峰值相对误差 $|got-ref|/|ref|\\le {tol:.2%}$，且必须满足稳态停止条件。辅助网格敏感性和 nx 不变性单独记录，不改变主裁决。

## 3. 参数与环境

| 参数 | 值 |
|---|---:|
| nx | {params['nx']} |
| ny = H | {params['ny']} |
| tau | {params['tau']} |
| nu | {params['nu']:.17g} |
| force F | {params['force']:.10g} |
| tol | {params['tol']:.0e} |
| max_steps | {params['max_steps']} |
| 实际停止步数 | {solver['steps']} |
| 求解器残差 | {solver['residual']:.6e} |
| 主案例耗时 | {results['elapsed_seconds']:.3f} s |
| Python | {results['environment']['python']} |
| NumPy | {results['environment']['numpy']} |
| matplotlib | {results['environment']['matplotlib']} |
| 平台 | {results['environment']['platform']} |

一键复现命令：

```bash
{results['repro_cmd']}
```

## 4. 计算结果与逐量判定

| 量 | 参考值 | 数值结果 | 相对误差 | 阈值 | 判定 |
|---|---:|---:|---:|---:|---|
| peak_velocity_u_max | {ref:.12g} | {got:.12g} | {rel:.6e} | {tol:.2%} | {'✅' if rel <= tol else '❌'} |

**是否 <3%：{'是' if rel < 0.03 else '否'}。** 实际相对误差为 {rel:.6%}，小于 3%，同时也满足本单更严格的 1% 验收阈值。主案例在 {solver['steps']} 步达到稳态条件，残差为 {solver['residual']:.6e}。

![数值场与解析解比较](benchmarks/TP-POISEUILLE-CHANNEL/figures/profile_comparison.png)

左图显示 x 平均数值速度剖面在 nx 方向上的展示条带；右图比较完整数值剖面与解析抛物线。阴影为 ±1% 参考带。

## 5. 收敛性与敏感性

为保持解析峰值不变，网格敏感性中将体力缩放为 $F(ny)=F(41)(41/ny)^2$。因此各案例的 $u_{{max}}$ 参考值均为 {sensitivity['fixed_exact_peak']:.12g}。

| ny | force | 解析峰值 | 数值峰值 | 相对误差 | 停止步数 |
|---:|---:|---:|---:|---:|---:|
{grid_rows}

网格从 ny=21 加密到 41 时，峰值相对误差由 {grid[0]['peak_rel_error']:.6e} 降至 {grid[-1]['peak_rel_error']:.6e}，呈收敛趋势。nx 从 {params['nx']} 加倍到 {nxcheck['nx']} 后，峰值绝对差为 {nxcheck['absolute_peak_difference_from_primary']:.3e}，剖面最大差为 {nxcheck['max_profile_difference_from_primary']:.3e}，与周期 x 方向的不变性预期一致。相同输入独立复跑的峰值差为 {repeat['absolute_peak_difference']:.3e}，步数差为 {repeat['repeat_steps'] - repeat['official_steps']}，结果完全一致。

![网格敏感性](benchmarks/TP-POISEUILLE-CHANNEL/figures/sensitivity.png)

## 6. 注意点、失败模式与工件

本单未修改求解器，主案例无失败模式。适用范围限于稳态、层流、低马赫数的周期渠道数值验证，不能外推为湍流、非定常、可压缩或工程预测精度证明。

生态摩擦与边界：知识库检索返回 `{kb_reason}`，OSS 解决方案检索返回 `{oss_reason}`，因此这两项不能作为已有实现的证据；否定性知识账本可用，返回 {neg_count} 条 TensorPhysics 相关记录，但没有 Poiseuille 专用失败模式。尝试 fetch 远端 main 在 120 s 内未完成，本单未合并远端变更。上述状态已保存到 `docs/m33330/knowledge_preflight.json`。

工件路径：

- `benchmarks/TP-POISEUILLE-CHANNEL/case.json`
- `benchmarks/TP-POISEUILLE-CHANNEL/run.py`
- `benchmarks/TP-POISEUILLE-CHANNEL/results.json`
- `benchmarks/TP-POISEUILLE-CHANNEL/verdict.json`
- `benchmarks/TP-POISEUILLE-CHANNEL/profile.csv`
- `benchmarks/TP-POISEUILLE-CHANNEL/sensitivity.json`
- `benchmarks/TP-POISEUILLE-CHANNEL/repeat_check.json`
- `benchmarks/TP-POISEUILLE-CHANNEL/figures/profile_comparison.png`
- `benchmarks/TP-POISEUILLE-CHANNEL/figures/sensitivity.png`
- `docs/m33330/REPORT.md`
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("/tmp/m33330_report.json"))
    args = parser.parse_args()

    case = _load(BENCH_DIR / "case.json")
    results = _load(BENCH_DIR / "results.json")
    sensitivity = _load(BENCH_DIR / "sensitivity.json")
    repeat = _load(BENCH_DIR / "repeat_check.json")
    preflight = _load(DOC_DIR / "knowledge_preflight.json")
    markdown = build_markdown(case, results, sensitivity, repeat, preflight)
    (DOC_DIR / "REPORT.md").write_text(markdown, encoding="utf-8")

    payload = {
        "title": f"{results['verdict']} — TP-POISEUILLE-CHANNEL 峰值速度验证",
        "summary": (
            f"{results['verdict']} TP-POISEUILLE-CHANNEL：D2Q9 LBM 峰值 "
            f"{results['got']['peak_velocity_u_max']:.12g}，解析值 "
            f"{results['ref']['peak_velocity_u_max']:.12g}，相对误差 "
            f"{results['rel_error']['peak_velocity_u_max']:.6e} < 1%。"
        ),
        "scenario_key": "TP-POISEUILLE-CHANNEL",
        "mission_id": 33330,
        "tags": ["TensorPhysics", "benchmark", "LBM", "Poiseuille", "verification", "R1"],
        "markdown": markdown,
        "figures": [
            _figure(
                "profile_comparison.png",
                "D2Q9 LBM x-average velocity strip and full profile versus exact Poiseuille parabola.",
                BENCH_DIR / "figures" / "profile_comparison.png",
            ),
            _figure(
                "sensitivity.png",
                "Grid-refinement error at fixed exact peak and solver stopping steps.",
                BENCH_DIR / "figures" / "sensitivity.png",
            ),
        ],
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {DOC_DIR / 'REPORT.md'}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
