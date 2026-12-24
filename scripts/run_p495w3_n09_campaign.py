"""Node p495w3-n09: FEM→DEM ``failure_faces.json`` cross-library hand-off —
end-to-end campaign runner.

Runs the six three-point-bend cases (span L = 2 / 4 / 6 m × quasi-static /
dynamic), writes the frozen ``failure_faces`` v3.0.0 packet + sealed release
sidecar + conservation ledger for every case, and emits a machine-readable
acceptance summary plus the report figures.  Every number in the output is
produced by the solver pipeline (``run_sweep`` / ``summary`` / ``write_case_artifacts``)
— nothing is hand-copied.

Usage::

    PYTHONPATH=src python scripts/run_p495w3_n09_campaign.py [--out-dir DIR]

Outputs (default ``artifacts/p495w3_n09/``)::

    failure_faces.json        frozen v3.0.0 packet (per case)
    release_state.json        sealed release sidecar (per case)
    conservation.json         per-case conservation ledger
    negative_controls.json    deliberately-broken hand-off controls
    acceptance_summary.json   machine-readable verdict for all six cases
    figures/*.png             report figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tensorphysics.failure_handoff.beam_cases import (
    run_sweep,
    summary,
    write_case_artifacts,
)
from tensorphysics.failure_handoff.beam_fem import SIX_CASES


def _fig_conservation_residuals(doc: dict, out: Path) -> Path:
    """Bar chart: per-case mass / momentum / energy residuals vs their gates."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = doc["cases"]
    case_ids = [r["case_id"] for r in rows]
    x = np.arange(len(case_ids))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width, [r["mass_residual"] for r in rows], width, label="mass")
    ax.bar(x, [r["momentum_residual"] for r in rows], width, label="momentum")
    ax.bar(x + width, [r["energy_residual"] for r in rows], width, label="energy")
    ax.axhline(0.01, color="k", ls="--", lw=0.8, label="mass gate 1 %")
    ax.axhline(0.02, color="k", ls=":", lw=0.8, label="momentum gate 2 %")
    ax.axhline(0.05, color="k", ls="-.", lw=0.8, label="energy gate 5 %")
    ax.set_xticks(x)
    ax.set_xticklabels(case_ids, rotation=20)
    ax.set_ylabel("conservation residual (relative)")
    ax.set_yscale("log")
    ax.set_title("p495w3-n09: per-case conservation residuals vs acceptance gates")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    path = out / "conservation_residuals.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _fig_fragment_size_consistency(runs, out: Path) -> Path:
    """KS-test illustration: DEM fragment-size vs FEM element-size CDFs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats

    run = runs[0]
    element_sizes = np.full(run.spec.n_elements, run.spec.element_length_m)
    fragment_sizes = run.cloud.sizes()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.ecdf(element_sizes, label="FEM element size (Δx)")
    ax.ecdf(fragment_sizes, label="DEM fragment size (s)")
    ks = stats.ks_2samp(element_sizes, fragment_sizes)
    ax.set_xlabel("size (m)")
    ax.set_ylabel("CDF")
    ax.set_title(
        f"p495w3-n09: fragment-size vs element-size CDF\n"
        f"KS D={ks.statistic:.4f}, p={ks.pvalue:.4f} (gate p>0.05)"
    )
    ax.legend()
    fig.tight_layout()
    path = out / "fragment_size_consistency.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(ROOT / "artifacts" / "p495w3_n09"))
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    runs = run_sweep()
    doc = summary(runs)

    # Per-case frozen artefacts (the cross-library hand-off payloads).
    for run in runs:
        write_case_artifacts(run, out / run.spec.case_id)

    # Machine-readable acceptance summary (zero hand-copy).
    (out / "acceptance_summary.json").write_text(
        json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8"
    )

    # Report figures.
    fig1 = _fig_conservation_residuals(doc, figures)
    fig2 = _fig_fragment_size_consistency(runs, figures)

    print(f"case_count        : {doc['case_count']}")
    print(f"all_passed        : {doc['all_passed']}")
    print(f"max_mass_residual : {doc['max_mass_residual']:.3e}  (gate < 1 %)")
    print(f"max_mom_residual  : {doc['max_momentum_residual']:.3e}  (gate < 2 %)")
    print(f"max_energy_resid  : {doc['max_energy_residual']:.3e}  (gate < 5 %)")
    print(f"min_ks_p_value    : {doc['min_ks_p_value']:.4f}  (gate > 0.05)")
    print(f"artifacts         : {out}")
    print(f"figures           : {fig1}, {fig2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
