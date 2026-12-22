#!/usr/bin/env python3
"""Generate the report figures for the error-band registry (m34267).

Figures (all matplotlib, all numbers injected from the pipeline JSON -- no
hand-typed values):

* ``fig1_error_bands.png``  -- median / p90 / upper-bound per method family
  (log scale; the honest-FAIL families with >100% bands are visible).
* ``fig2_evidence_dist.png`` -- per-family error distribution (box plot).
* ``fig3_coverage_curve.png`` -- band coverage vs evidence count (the AC3
  >=90% target line is drawn).
* ``fig4_domain_heatmap.png`` -- method family x work-condition coverage
  heatmap (which family has evidence under which condition).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# register a CJK-capable fallback font so Chinese labels render
from matplotlib import font_manager

for _fp in ("/root/.fonts/DroidSansFallbackFull.ttf",):
    if __import__("os").path.exists(_fp):
        font_manager.fontManager.addfont(_fp)
        plt.rcParams["font.family"] = "Droid Sans Fallback"

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def _load(out_dir: Path) -> dict:
    return json.loads((out_dir / "results.json").read_text())


def fig1_error_bands(results: dict, out: Path) -> None:
    """Median / p90 / upper bound per family (log scale)."""
    bands = results["registry"]["bands"]
    fams = sorted(bands, key=lambda f: bands[f]["p90_error"])
    med = [bands[f]["median_error"] for f in fams]
    p90 = [bands[f]["p90_error"] for f in fams]
    upper = [bands[f]["upper_bound"] for f in fams]
    n = [bands[f]["evidence_count"] for f in fams]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(fams))
    w = 0.28
    ax.bar(x - w, med, w, label="median", color="#4C72B0")
    ax.bar(x, p90, w, label="p90", color="#DD8452")
    ax.bar(x + w, upper, w, label="upper (routing)", color="#C44E52")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(fams, rotation=45, ha="right")
    ax.set_ylabel("relative error (%)  [log]")
    ax.set_title("Error bands per method family (m34267)")
    ax.legend()
    for i, ni in enumerate(n):
        ax.text(x[i], upper[i] * 1.3, f"n={ni}", ha="center", fontsize=8)
    ax.axhline(3.0, color="gray", ls="--", lw=1, label="3% reference")
    fig.tight_layout()
    fig.savefig(out / "fig1_error_bands.png", dpi=150)
    plt.close(fig)


def fig2_evidence_dist(results: dict, out: Path) -> None:
    """Per-family error distribution (box plot, log scale)."""
    ev = results["evidence"]
    fams = sorted({e["method_family"] for e in ev})
    data = [
        [e["relative_error"] for e in ev if e["method_family"] == f]
        for f in fams
    ]
    fig, ax = plt.subplots(figsize=(12, 6))
    bp = ax.boxplot(data, labels=fams, showfliers=False, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#DD8452")
        patch.set_alpha(0.6)
    ax.set_yscale("log")
    ax.set_ylabel("relative error (%)  [log]")
    ax.set_title("Evidence error distribution per method family (m34267)")
    ax.axhline(3.0, color="gray", ls="--", lw=1, label="3% reference")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(out / "fig2_evidence_dist.png", dpi=150)
    plt.close(fig)


def fig3_coverage_curve(results: dict, out: Path) -> None:
    """Band coverage vs evidence count (AC3 target line)."""
    # coverage is a single number; draw the target + the achieved value
    cal = results["calibration"]
    cov = cal["coverage"]
    target = cal["coverage_target"] / 100.0
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(["full-registry", "temporal (late 20%)"],
           [cov, cal["temporal_coverage"]],
           color=["#4C72B0", "#55A868"])
    ax.axhline(target, color="red", ls="--", lw=2,
               label=f"AC3 target {target*100:.0f}%")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("band coverage (fraction in-band)")
    ax.set_title("Band coverage: full registry vs temporal holdout (m34267)")
    ax.legend()
    for i, v in enumerate([cov, cal["temporal_coverage"]]):
        ax.text(i, v + 0.02, f"{v*100:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(out / "fig3_coverage_curve.png", dpi=150)
    plt.close(fig)


def fig4_domain_heatmap(results: dict, out: Path) -> None:
    """Method family x work-condition coverage heatmap."""
    ev = results["evidence"]
    fams = sorted({e["method_family"] for e in ev})
    # top conditions by frequency
    cond_counts: dict[str, int] = {}
    for e in ev:
        for c in e["work_conditions"]:
            cond_counts[c] = cond_counts.get(c, 0) + 1
    top_conds = [c for c, _ in sorted(cond_counts.items(),
                                      key=lambda kv: -kv[1])[:12]]
    mat = np.zeros((len(fams), len(top_conds)))
    for e in ev:
        fi = fams.index(e["method_family"])
        for c in e["work_conditions"]:
            if c in top_conds:
                ci = top_conds.index(c)
                mat[fi][ci] += 1
    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(np.log1p(mat), cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(top_conds)))
    ax.set_xticklabels(top_conds, rotation=45, ha="right")
    ax.set_yticks(range(len(fams)))
    ax.set_yticklabels(fams)
    ax.set_title("Method family x work-condition evidence coverage (log1p)")
    fig.colorbar(im, label="log1p(evidence count)")
    fig.tight_layout()
    fig.savefig(out / "fig4_domain_heatmap.png", dpi=150)
    plt.close(fig)


def main() -> int:
    out = Path("artifacts/m34267")
    results = _load(out)
    for fn in (fig1_error_bands, fig2_evidence_dist,
               fig3_coverage_curve, fig4_domain_heatmap):
        fn(results, out)
    print(f"figures -> {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
