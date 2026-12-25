"""Driver: field-monitoring-data validation of the ice-load digital twin (m35094).

Runs two field-like scenarios and writes machine-decidable results:

  * ``field_full``      -- all declared imperfections (per-gauge bias, slow
                           drift, Bernoulli dropouts, non-stationary ice, and
                           an 18 % AR(1) transfer-function model error);
  * ``field_data_only`` -- the data-side imperfections only (bias, drift,
                           dropouts, non-stationary ice) with a correctly
                           specified transfer function (model error = 0).

The contrast isolates how much of the degradation is due to the *monitoring
data* (the material gap this ticket closes) versus the *model form*.

Outputs (under ``artifacts/ice_load_twin_field/``):
  * ``results_full.json`` / ``results_data_only.json`` -- all numbers (zero
    hand-copy; the report is rendered from these);
  * ``fig1_field_trace.png``   -- online F / f / x estimates vs the step
                                  ground truth (full-field scenario);
  * ``fig2_field_scoring.png`` -- per-state twin vs baseline error bars;
  * ``fig3_field_degradation.png`` -- ideal vs data-only vs full-field error
                                  decomposition.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
sys.path.insert(0, os.path.join(_ROOT, "src"))

from tensorphysics.ice_load_twin import (  # noqa: E402
    FieldScenario,
    default_field_scenario,
    run_field_validation,
)

OUT = os.path.join(_ROOT, "artifacts", "ice_load_twin_field")


def data_only_scenario() -> FieldScenario:
    """Same ice states + sensor defects, but a correctly-specified transfer."""
    sc = default_field_scenario()
    sc.model_err_sigma = 0.0
    return sc


def _save(name: str, res: dict) -> None:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"  saved {path}")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    cases = {
        "results_full.json": default_field_scenario(),
        "results_data_only.json": data_only_scenario(),
    }
    results = {}
    for name, sc in cases.items():
        t0 = time.time()
        print(f"running {name} (model_err_sigma={sc.model_err_sigma}) ...")
        res = run_field_validation(scenario=sc)
        res["elapsed_s"] = round(time.time() - t0, 1)
        results[name] = res
        _save(name, res)
        print(f"  elapsed {res['elapsed_s']} s; criteria: "
              f"{json.dumps(res['criteria'])}")

    # ---- figures -----------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        _figures(results)
    except Exception as exc:  # pragma: no cover - figures are non-fatal
        print(f"  figure generation skipped: {exc}")

    # ---- one-line summary --------------------------------------------------
    full = results["results_full.json"]
    data = results["results_data_only.json"]
    print("\n=== SUMMARY ===")
    for tag, r in (("full", full), ("data_only", data)):
        a = r["aggregate_twin"]
        b = r["aggregate_baseline"]
        print(f"[{tag}] F_err mean {a['F_err_mean']*100:5.1f}% (max "
              f"{a['F_err_max']*100:5.1f}%) | strain_max "
              f"{a['strain_err_max']*100:5.1f}% | rate_err "
              f"{a['damage_rate_err_mean']*100:5.1f}% | life_err "
              f"{a['life_err_mean']*100:5.1f}% | baseline F_err "
              f"{b['F_err_mean']*100:5.1f}%")


def _figures(results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    full = results["results_full.json"]
    data = results["results_data_only.json"]
    labels = [s["label"] for s in full["manifest"]["states"]]

    # fig 1: online trace vs step ground truth (full-field)
    hist = full["history"]
    truth = full["truth"]
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    xs = [h["win"] + sum(s["n_windows"] for s in full["manifest"]["states"][:h["state"]])
          for h in hist]
    for ax, key, tkey, title in (
        (axes[0], "F_MN", "F_MN", "ice force F [MN]"),
        (axes[1], "f_Hz", "f_Hz", "crushing frequency f [Hz]"),
        (axes[2], "x_frac", "x_frac", "resultant position x/L [-]"),
    ):
        for si, tr in enumerate(truth):
            lo = sum(s["n_windows"] for s in full["manifest"]["states"][:si])
            hi = lo + tr["n_windows"]
            ax.axhspan(lo, hi, color="0.9", alpha=0.5)
            ax.axhline(tr[tkey], color="k", ls=":", lw=1)
        ax.plot(xs, [h[key] for h in hist], color="C0", lw=1, label="twin median")
        ax.set_ylabel(title)
        ax.legend(loc="upper left", fontsize=8)
    axes[-1].set_xlabel("window index (8 s each)")
    fig.suptitle("Field-monitoring validation: online twin vs step ground truth "
                 "(full-field scenario)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_field_trace.png"), dpi=90)
    plt.close(fig)

    # fig 2: per-state twin vs baseline error bars
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    x = np.arange(len(labels))
    for ax, key, title in (
        (axes[0], "F_err", "ice force error [%]"),
        (axes[1], "strain_err_max", "max-gauge strain error [%]"),
        (axes[2], "damage_rate_err", "damage-rate error [%]"),
    ):
        twin = [r[key] * 100 for r in full["per_state_twin"]]
        base = [r[key] * 100 for r in full["per_state_baseline"]]
        ax.bar(x - 0.2, twin, width=0.4, label="twin (online)", color="C0")
        ax.bar(x + 0.2, base, width=0.4, label="baseline (prior)", color="C3")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, fontsize=7)
        ax.set_ylabel(title)
        ax.legend(fontsize=8)
    fig.suptitle("Per-state error: online twin vs uncalibrated baseline "
                 "(full-field scenario)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_field_scoring.png"), dpi=90)
    plt.close(fig)

    # fig 3: degradation decomposition ideal -> data-only -> full-field
    fig, ax = plt.subplots(figsize=(8, 4.5))
    # ideal reference from report #846 (single static condition, no defects)
    ideal_F = 2.07
    data_F = data["aggregate_twin"]["F_err_mean"] * 100
    full_F = full["aggregate_twin"]["F_err_mean"] * 100
    cats = ["ideal\n(report #846)", "data-only\n(bias+drift+\ndropout+nonstat.)",
            "full-field\n(+18% model err.)"]
    vals = [ideal_F, data_F, full_F]
    bars = ax.bar(cats, vals, color=["0.3", "C1", "C0"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%",
                ha="center", fontsize=9)
    ax.axhline(10, color="k", ls="--", lw=1)
    ax.text(2.4, 10.5, "10% acceptance band", fontsize=8, ha="right")
    ax.set_ylabel("mean per-state ice-force error [%]")
    ax.set_title("Degradation decomposition: ideal -> data-only -> full-field",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_field_degradation.png"), dpi=90)
    plt.close(fig)
    print("  figures saved")


if __name__ == "__main__":
    main()
