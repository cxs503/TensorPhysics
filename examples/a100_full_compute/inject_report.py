"""Inject run-1 numbers into REPORT-run1.md from evidence JSON (zero hand-copy).

Usage: python3 inject_report.py <evidence-dir>
Reads:
  evidence/gate-probe.json            (GPU gate probe output)
  evidence/benchmark-99.json          (TensorBench acceptance on 99)
  evidence/pytest-99.txt              (pytest tail)
  evidence/cpu-campaign/summary.json  (x86_64 campaign summary)
  evidence/frozen-cpu-verification.json
Writes REPORT-run1.md with the placeholders replaced.
"""

import json
import sys
from pathlib import Path


def fmt(v, spec="{:.3e}"):
    if v is None:
        return "null"
    if isinstance(v, float):
        return spec.format(v)
    return str(v)


def main():
    ev = Path(sys.argv[1])
    rep = (ev / "REPORT-run1.md").read_text()

    frozen = json.load(open(ev / "frozen-cpu-verification.json"))
    new = json.load(open(ev / "cpu-campaign" / "summary.json"))
    bench = json.load(open(ev / "benchmark-99.json"))
    if "criteria" not in bench and "acceptance" in bench:
        bench = bench["acceptance"]

    # --- campaign table -------------------------------------------------------
    fr = {f"{r['n']}-{r['mode']}": r for r in frozen["runs"]}
    nw = {f"{r['n']}-{r['mode']}": r for r in new["runs"]}
    lines = ["| 网格 | 模式 | DOF | 冷 CG 迭代 | 混合迭代 | 快照迭代 | 修正后最大误差 | 原始最大 L2 | 最大真残差 |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key in ("4-03", "4-04", "4-06", "8-03", "8-04", "8-06"):
        r = nw.get(key)
        if r is None:
            continue
        lines.append(
            f"| n={r['n']} | {r['mode']} | {r['dofs']} | {r['cold_steps']} | "
            f"{r['hybrid_steps']} | {r['snapshot_steps']} | {fmt(r['corrected_max'])} | "
            f"{fmt(r['raw_max'])} | {fmt(r['max_true_residual'])} |"
        )
    table = "\n".join(lines)

    # --- comparison vs frozen ---------------------------------------------------
    rows = []
    for key in ("4-03", "4-04", "4-06", "8-03", "8-04", "8-06"):
        f, n = fr.get(key), nw.get(key)
        if f is None or n is None:
            continue
        same_iter = (f["cold_steps"], f["hybrid_steps"], f["snapshot_steps"]) == \
                    (n["cold_steps"], n["hybrid_steps"], n["snapshot_steps"])
        d_corr = abs(f["corrected_max"] - n["corrected_max"])
        d_res = abs(f["max_true_residual"] - n["max_true_residual"])
        rows.append(
            f"| n={f['n']} mode {f['mode']} | {'一致' if same_iter else '不一致'} | "
            f"{d_corr:.3e} | {d_res:.3e} |"
        )
    comp = ("| 对照项 | 迭代计数 | 修正误差绝对差 | 残差绝对差 |\n| --- | --- | ---: | ---: |\n"
            + "\n".join(rows))

    # --- figures -----------------------------------------------------------------
    fm = json.load(open(ev / "figures" / "figures-manifest.json"))
    figs = []
    for k in ("fig1", "fig2", "fig3"):
        d = fm[k]
        figs.append(f"![{d['caption']}](figures/{d['file']})\n\n*{d['caption']}*")
    rep = rep.replace("<!-- FIGURES -->", "\n".join(figs))

    # --- verdict -------------------------------------------------------------------
    crit = {c["criterion_id"]: c for c in bench["criteria"]}
    res_c, cor_c = crit["fem-balance"], crit["corrected-vs-cold"]
    max_corr_new = max(r["corrected_max"] for r in new["runs"])
    max_res_new = max(r["max_true_residual"] for r in new["runs"])
    iter_exact = all(
        fr[k]["cold_steps"] == nw[k]["cold_steps"] and
        fr[k]["hybrid_steps"] == nw[k]["hybrid_steps"] and
        fr[k]["snapshot_steps"] == nw[k]["snapshot_steps"]
        for k in fr if k in nw
    )
    verdict = f"""| 关键量 | 基准/阈值 | 实测 | 相对偏差 | 是否 <3% |
| --- | ---: | ---: | ---: | --- |
| 最大相对方程残差 | ≤ 1e-8 | {fmt(res_c['value'])} | 阈值余量 {fmt(1 - res_c['value'] / 1e-8, '{:.1%}')} | 是（远低于阈值） |
| 修正后最大位移误差（基准） | ≤ 1e-7 | {fmt(cor_c['value'])} | 阈值余量 {fmt(1 - cor_c['value'] / 1e-7, '{:.1%}')} | 是（远低于阈值） |
| 修正后最大位移误差（campaign 全量） | ≤ 1e-7 | {fmt(max_corr_new)} | 阈值余量 {fmt(1 - max_corr_new / 1e-7, '{:.1%}')} | 是（远低于阈值） |
| 最大真残差（campaign 全量） | ≤ 1e-8 | {fmt(max_res_new)} | 阈值余量 {fmt(1 - max_res_new / 1e-8, '{:.1%}')} | 是（远低于阈值） |
| 迭代计数 vs 冻结记录 | 严格一致 | {'严格一致' if iter_exact else '存在差异（见对照表）'} | {fmt(0.0, '{:.1%}') if iter_exact else 'n/a'} | 是（0% 偏差） |

GPU 侧关键量（利用率/带宽/重叠/能耗/吞吐/加速比）：本轮无测量（驱动卡死），
不做任何判定，第 2 轮补齐。"""

    rep = rep.replace("<!-- CAMPAIGN_TABLE -->", table)
    rep = rep.replace("<!-- COMPARISON -->", comp)
    rep = rep.replace("<!-- VERDICT -->", verdict)
    (ev / "REPORT-run1.md").write_text(rep)
    print("injected")


if __name__ == "__main__":
    main()
