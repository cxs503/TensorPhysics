"""TP-RAYLEIGH-EXCEED benchmark: Rayleigh wave-height statistics vs exact closed forms.

Benchmark R1 (owner 2026-12-02 benchmark line): verify that the TensorPhysics
design-sea-state capability ``tensorphysics.design_sea_state.rayleigh_consistency``
reproduces the two exact Rayleigh closed forms for a narrow-band Gaussian sea
with significant wave height ``H_s`` (wave heights Rayleigh, scale ``a = H_s/2``):

    Q(h) = P(H > h) = exp(-2 h**2 / H_s**2)          (Rayleigh 1880; Longuet-Higgins 1952)
    h_mode(N) = H_s sqrt(ln N / 2)                   (mode of the max of N waves)

at the machine-inserted benchmark point ``h = H_s = 4 m, N = 1000``:

    Q(4) = exp(-2) = 0.13533528...,   h_mode(1000) = 4 sqrt(ln 1000 / 2) = 7.433844... m

The reference values were independently re-verified from the closed forms
before running (step 0 of the benchmark protocol); both agree with the
machine-inserted ref table to the quoted digits.

Secondary (non-verdict) cross-checks, reported for context:

* Monte-Carlo exceedance ``P(H > h)`` from ``2e6`` inverse-transform samples,
  with a sample-size convergence series (2e5 / 1e6 / 2e6);
* the module's own ``rayleigh_mc_check`` audit (4000 blocks of 1000 waves,
  histogram-peak mode estimators);
* N-sensitivity of the modal largest wave (N = 100 / 1000 / 10000).

One-command reproduction::

    python benchmarks/TP-RAYLEIGH-EXCEED/run.py

Writes ``benchmarks/TP-RAYLEIGH-EXCEED/verdict.json`` (machine-readable
PASS/FAIL) and ``artifacts/TP-RAYLEIGH-EXCEED/results.json`` + figure.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:  # prefer the work-tree package over any installed copy
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.design_sea_state.rayleigh_consistency import (
    modal_largest_wave,
    rayleigh_exceedance,
    rayleigh_mc_check,
    rayleigh_scale,
)

BENCH = _ROOT / "benchmarks" / "TP-RAYLEIGH-EXCEED"
ART = _ROOT / "artifacts" / "TP-RAYLEIGH-EXCEED"
SEED = 20261218


def load_case() -> dict:
    with open(BENCH / "case.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def reference_map(case: dict) -> dict:
    """quantity -> (value, source) from the machine-inserted ref table."""
    return {r["quantity"]: (float(r["value"]), r["source"]) for r in case["ref"]}


def mc_exceedance(hs: float, h: float, n: int, seed: int) -> float:
    """Empirical P(H > h) from n inverse-transform Rayleigh samples (a = hs/2)."""
    scale = rayleigh_scale(hs)
    u = np.random.default_rng(seed).random(n)
    waves = scale * np.sqrt(-2.0 * np.log(u))
    return float((waves > h).mean())


def run(case: dict, mission_id: str) -> dict:
    t0 = time.time()
    h = float(case["params"]["h_m"])
    hs = float(case["params"]["hs_m"])
    n_waves = float(case["params"]["n_waves"])
    ref = reference_map(case)
    tol = float(case["tolerance"]["rel_tol"])

    # --- quantities under test: TensorPhysics implementation ---------------- #
    got_q = rayleigh_exceedance(h, hs)
    got_hmax = modal_largest_wave(hs, n_waves)

    # --- independent recheck: closed forms recomputed from scratch ----------- #
    recheck_q = math.exp(-2.0 * h * h / (hs * hs))
    recheck_hmax = hs * math.sqrt(math.log(n_waves) / 2.0)

    got = {"rayleigh_exceedance_Q": got_q, "modal_largest_wave": got_hmax}
    refv = {k: ref[k][0] for k in got}
    rel_error = {k: abs(got[k] - refv[k]) / abs(refv[k]) for k in got}
    recheck = {
        "rayleigh_exceedance_Q": abs(recheck_q - refv["rayleigh_exceedance_Q"])
        / abs(refv["rayleigh_exceedance_Q"]),
        "modal_largest_wave": abs(recheck_hmax - refv["modal_largest_wave"])
        / abs(refv["modal_largest_wave"]),
    }
    max_rel_error = max(rel_error.values())
    verdict = "PASS" if max_rel_error <= tol else "FAIL"

    # --- secondary MC cross-checks (context, not the verdict) --------------- #
    mc_series = []
    for n in (200_000, 1_000_000, 2_000_000):
        p = mc_exceedance(hs, h, n, SEED)
        mc_series.append(
            {
                "n_samples": n,
                "mc_exceedance": p,
                "rel_err_vs_exact": abs(p - recheck_q) / recheck_q,
            }
        )
    mc_audit = rayleigh_mc_check(hs=hs, n_waves=n_waves, n_groups=4000, seed=SEED)
    n_sensitivity = [
        {"n_waves": n, "modal_largest_wave": modal_largest_wave(hs, n)}
        for n in (100.0, 1000.0, 10_000.0)
    ]

    return {
        "code": case["code"],
        "mission_id": mission_id,
        "round": 1,
        "verdict": verdict,
        "params": case["params"],
        "ref": refv,
        "ref_sources": {k: ref[k][1] for k in refv},
        "got": got,
        "rel_error": rel_error,
        "recheck": recheck,
        "tolerance": {"rel_tol": tol, "quantity": case["tolerance"]["quantity"]},
        "max_rel_error": max_rel_error,
        "mc_exceedance_convergence": mc_series,
        "mc_audit": mc_audit,
        "n_sensitivity": n_sensitivity,
        "seed": SEED,
        "wall_time_s": round(time.time() - t0, 3),
    }


def write_verdict(result: dict) -> None:
    payload = {
        "mission_id": result["mission_id"],
        "round": result["round"],
        "verdict": result["verdict"],
        "ref": result["ref"],
        "got": result["got"],
        "rel_error": result["rel_error"],
        "tolerance": result["tolerance"],
        "repro_cmd": "python benchmarks/TP-RAYLEIGH-EXCEED/run.py",
        "artifacts": [
            "benchmarks/TP-RAYLEIGH-EXCEED/case.json",
            "benchmarks/TP-RAYLEIGH-EXCEED/run.py",
            "benchmarks/TP-RAYLEIGH-EXCEED/verdict.json",
            "artifacts/TP-RAYLEIGH-EXCEED/results.json",
            "artifacts/TP-RAYLEIGH-EXCEED/rayleigh_exceed.png",
        ],
        "notes": (
            "Reference values independently re-verified from the closed forms "
            "Q(h)=exp(-2 h^2/H_s^2) and h_mode(N)=H_s sqrt(ln N/2) before running: "
            f"Q(4)=exp(-2)={0.1353352832366127!r} and "
            f"h_mode(1000)={4.0*math.sqrt(math.log(1000.0)/2.0)!r} agree with the "
            "machine-inserted ref table to the quoted digits (recheck rel_error "
            f"{result['recheck']['rayleigh_exceedance_Q']:.2e} / "
            f"{result['recheck']['modal_largest_wave']:.2e}). "
            f"Implementation under test: tensorphysics.design_sea_state.rayleigh_consistency "
            f"(rayleigh_exceedance, modal_largest_wave). "
            f"rel_error: Q={result['rel_error']['rayleigh_exceedance_Q']:.2e}, "
            f"h_mode={result['rel_error']['modal_largest_wave']:.2e} vs tolerance "
            f"{result['tolerance']['rel_tol']:.0%} -> {result['verdict']}. "
            "Secondary MC cross-checks (context only): 2e6-sample empirical "
            f"exceedance rel_err={result['mc_exceedance_convergence'][-1]['rel_err_vs_exact']:.2e}; "
            f"module rayleigh_mc_check (4000x1000) mode_max rel_err="
            f"{result['mc_audit']['mode_max_rel_err']:.2e}."
        ),
    }
    with open(BENCH / "verdict.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def write_results(result: dict) -> None:
    ART.mkdir(parents=True, exist_ok=True)
    with open(ART / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    with open(BENCH / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)


def make_figure(result: dict) -> str:
    """Q(h) curve + MC empirical exceedance; MC max-of-N histogram + modal marker."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hs = float(result["params"]["hs_m"])
    h = float(result["params"]["h_m"])
    n_waves = float(result["params"]["n_waves"])
    scale = rayleigh_scale(hs)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # left: exceedance law
    ax = axes[0]
    hg = np.linspace(0.0, 2.2 * hs, 300)
    q_exact = np.exp(-2.0 * hg**2 / hs**2)
    ax.plot(hg, q_exact, "-", color="tab:red", lw=2.2,
            label=r"exact $Q(h)=\exp(-2h^2/H_s^2)$")
    for row in result["mc_exceedance_convergence"]:
        p = row["mc_exceedance"]
        ax.plot([h], [p], "o", color="tab:blue", ms=7,
                label=f"MC $n$={row['n_samples']//1000}k: {p:.4f}")
    ax.plot([h], [result["got"]["rayleigh_exceedance_Q"]], "s", color="k", ms=9,
            zorder=6, label=f"impl point: {result['got']['rayleigh_exceedance_Q']:.4f}")
    ax.axvline(h, color="gray", ls=":", lw=1)
    ax.set_xlabel(r"wave height $h$ [m]")
    ax.set_ylabel(r"$Q(h)=P(H>h)$")
    ax.set_title(f"TP-RAYLEIGH-EXCEED: exceedance law ($H_s$={hs:g} m)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # right: max-of-N distribution
    ax = axes[1]
    rng = np.random.default_rng(result["seed"])
    n_groups = 4000
    waves = scale * np.sqrt(-2.0 * np.log(rng.random((n_groups, int(n_waves)))))
    maxima = waves.max(axis=1)
    ax.hist(maxima, bins=80, density=True, color="tab:blue", alpha=0.55,
            label=f"MC max of $N$={int(n_waves)} waves ({n_groups} groups)")
    h_mode = result["got"]["modal_largest_wave"]
    ax.axvline(h_mode, color="tab:red", lw=2.2,
               label=f"modal largest wave {h_mode:.3f} m")
    ax.set_xlabel("largest wave in N waves [m]")
    ax.set_ylabel("pdf")
    ax.set_title("max-of-N distribution vs modal largest wave")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = ART / "rayleigh_exceed.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mission-id", default="m33151")
    args = ap.parse_args()

    case = load_case()
    result = run(case, args.mission_id)
    write_verdict(result)
    write_results(result)
    fig = make_figure(result)

    print("=" * 64)
    print(f"TP-RAYLEIGH-EXCEED  verdict: {result['verdict']}")
    print("=" * 64)
    for k in ("rayleigh_exceedance_Q", "modal_largest_wave"):
        ok = result["rel_error"][k] <= result["tolerance"]["rel_tol"]
        print(f"  {k:24s} ref={result['ref'][k]:.8f}  got={result['got'][k]:.8f}  "
              f"rel_err={result['rel_error'][k]:.2e}  {'OK' if ok else 'FAIL'}")
    print(f"  recheck rel_error = {result['recheck']['rayleigh_exceedance_Q']:.2e} / "
          f"{result['recheck']['modal_largest_wave']:.2e}")
    print(f"  MC exceedance convergence: "
          + ", ".join(f"n={r['n_samples']}: {r['rel_err_vs_exact']:.2e}"
                      for r in result["mc_exceedance_convergence"]))
    print(f"  MC audit mode_max rel_err = {result['mc_audit']['mode_max_rel_err']:.2e}")
    print(f"  max rel_error = {result['max_rel_error']:.2e}  "
          f"(tolerance {result['tolerance']['rel_tol']:.0%})")
    print(f"  wall time = {result['wall_time_s']} s")
    print(f"  figure: {fig}")


if __name__ == "__main__":
    main()
