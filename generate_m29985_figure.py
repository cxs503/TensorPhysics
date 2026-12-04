#!/usr/bin/env python3
"""Generate the TP-MINER-CONSERVE report figure (D vs frac linear-accumulation curve).

The figure is drawn from ``benchmarks/TP-MINER-CONSERVE/results.json`` (the single
source of truth of the run) - no number is hand-typed.  Three panels:

* (a) cumulative damage D vs the per-block life fraction ``frac``: the linear
  accumulation ``D = 2*frac`` with the reference point ``(frac=0.5, D=1)`` marked;
* (b) D vs the block stress levels at fixed ``frac=0.5``: the normalised
  accumulation is invariant to the absolute stress level (D = 1 everywhere);
* (c) D vs the S-N slope ``m`` at fixed ``frac=0.5``: the invariant is
  independent of the S-N curve slope (D = 1 everywhere).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
RESULTS = _HERE / "benchmarks" / "TP-MINER-CONSERVE" / "results.json"
FIGDIR = _HERE / "benchmarks" / "TP-MINER-CONSERVE" / "figures"


def main() -> int:
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    sens = data["sensitivity"]
    result = data["result"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    # (a) linear accumulation: D = 2*frac
    ax = axes[0]
    fracs = [s["frac"] for s in sens["frac_sweep"]]
    ds = [s["D"] for s in sens["frac_sweep"]]
    ax.plot(fracs, ds, "o-", color="#1f77b4", lw=2, ms=7, label="TensorPhysics Miner D")
    ax.plot([0, 1], [0, 2], "--", color="gray", lw=1, label="D = 2*frac (exact)")
    ax.plot([0.5], [1.0], "r*", ms=18, zorder=5, label="ref (frac=0.5, D=1)")
    ax.set_xlabel("per-block life fraction $\\mathrm{frac} = n_i/N_i$")
    ax.set_ylabel("cumulative damage $D$")
    ax.set_title("(a) linear accumulation $D=2\\cdot\\mathrm{frac}$")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 2.1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    # (b) stress-level invariance at fixed frac=0.5
    ax = axes[1]
    labels = [f"{s['S1']:.0f}/{s['S2']:.0f}" for s in sens["stress_sweep"]]
    ds = [s["D"] for s in sens["stress_sweep"]]
    ax.plot(range(len(labels)), ds, "s-", color="#2ca02c", lw=2, ms=8)
    ax.axhline(1.0, color="red", ls="--", lw=1, label="D = 1 (invariant)")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel("block stress levels $S_1/S_2$ [MPa]")
    ax.set_ylabel("cumulative damage $D$")
    ax.set_title("(b) stress-level invariance ($\\mathrm{frac}=0.5$)")
    ax.set_ylim(0.9, 1.1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    # (c) S-N slope invariance at fixed frac=0.5
    ax = axes[2]
    ms = [s["m"] for s in sens["m_sweep"]]
    ds = [s["D"] for s in sens["m_sweep"]]
    ax.plot(ms, ds, "^-", color="#9467bd", lw=2, ms=8)
    ax.axhline(1.0, color="red", ls="--", lw=1, label="D = 1 (invariant)")
    ax.set_xlabel("S-N curve slope $m$")
    ax.set_ylabel("cumulative damage $D$")
    ax.set_title("(c) S-N slope invariance ($\\mathrm{frac}=0.5$)")
    ax.set_ylim(0.9, 1.1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "TP-MINER-CONSERVE: Palmgren-Miner linear damage-accumulation invariant "
        f"(D = {result['D_miner']:.1f} at failure, rel. err. {result['rel_error']:.0e})",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    FIGDIR.mkdir(parents=True, exist_ok=True)
    out = FIGDIR / "fig_miner_invariant.png"
    fig.savefig(out, dpi=150)
    print("wrote", out, out.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
