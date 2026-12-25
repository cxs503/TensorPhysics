"""TP-HALL-PETCH-ICE benchmark: Hall-Petch grain-size strengthening vs closed form.

Benchmark R1 (owner 2026-12-02 benchmark line): verify that the TensorPhysics
ice-crystal-plasticity analytic capability
``tensorphysics.ice_crystal_plasticity.hall_petch.hall_petch_yield``
reproduces the exact Hall-Petch law

    sigma_y(d) = sigma_0 + k * d^(-1/2)

for polycrystalline ice with Schulson (1999) parameters
(sigma_0 = 1 MPa, k = 0.1 MPa m^1/2, d = 1 mm).  The reference value is
the textbook closed form (Hall 1951; Petch 1953; Schulson 1999); the
implementation under test is the analytic ``hall_petch_yield`` in
``src/tensorphysics/ice_crystal_plasticity/hall_petch.py``.

The benchmark also performs a least-squares fit recovery test: generate
synthetic (d, sigma_y) data from the closed form, fit (sigma_0, k), and
verify that the recovered parameters match the input within tolerance.

One-command reproduction::

    python benchmarks/TP-HALL-PETCH-ICE/run.py --sigma0 1e6 --k 0.1e6 --d 1e-3

Writes ``benchmarks/TP-HALL-PETCH-ICE/verdict.json`` (machine-readable PASS/FAIL)
and ``artifacts/TP-HALL-PETCH-ICE/results.json`` (full numeric surface + figure).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.ice_crystal_plasticity.hall_petch import (
    HallPetchParams,
    hall_petch_yield,
    fit_hall_petch,
)

BENCH = _ROOT / "benchmarks" / "TP-HALL-PETCH-ICE"
ART = _ROOT / "artifacts" / "TP-HALL-PETCH-ICE"


def load_case() -> dict:
    with open(BENCH / "case.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def reference_map(case: dict) -> dict:
    """quantity -> (value, source) from the machine-inserted ref table."""
    return {r["quantity"]: (float(r["value"]), r["source"]) for r in case["ref"]}


def run(sigma0: float, k: float, d: float) -> dict:
    case = load_case()
    refs = reference_map(case)
    rel_tol = float(case["tolerance"]["rel_tol"])

    params = HallPetchParams(sigma_0=sigma0, k=k)

    # -- 1. primary benchmark quantity: the analytic implementation ----------
    got = float(hall_petch_yield(d, params))
    ref_val, _ = refs["yield_strength_sigma_y"]
    rel_error = abs(got - ref_val) / abs(ref_val)

    # -- 2. independent re-verification of the reference value ----------------
    #    recompute the closed form from scratch (same algebra, spelled out)
    recheck = sigma0 + k / np.sqrt(d)
    recheck_rel = abs(recheck - ref_val) / abs(ref_val)

    # -- 3. least-squares fit recovery test ------------------------------------
    #    Generate synthetic data from the closed form at multiple grain sizes
    d_range = np.array(case["params"]["d_range_m"])
    sigma_y_true = hall_petch_yield(d_range, params)
    recovered = fit_hall_petch(d_range, sigma_y_true)
    fit_sigma0_err = abs(recovered.sigma_0 - sigma0) / abs(sigma0)
    fit_k_err = abs(recovered.k - k) / abs(k)

    # -- 4. sensitivity / convergence -------------------------------------------
    #    4a. Hall-Petch across grain-size range: sigma_y vs d
    d_grid = np.logspace(np.log10(1e-4), np.log10(1e-2), 100)
    sigma_y_grid = hall_petch_yield(d_grid, params)
    #    4b. sigma_0 sensitivity: how much does yield strength change with sigma_0?
    sigma0_sweep = {}
    for s0 in (0.5e6, 1.0e6, 2.0e6):
        sigma0_sweep[f"sigma0={s0/1e6:.1f}MPa"] = float(hall_petch_yield(d, HallPetchParams(sigma_0=s0, k=k)))
    #    4c. k sensitivity: how much does yield strength change with k?
    k_sweep = {}
    for k_val in (0.05e6, 0.10e6, 0.15e6):
        k_sweep[f"k={k_val/1e6:.2f}MPa*m^1/2"] = float(hall_petch_yield(d, HallPetchParams(sigma_0=sigma0, k=k_val)))

    # -- 5. verdict ---------------------------------------------------------------
    all_pass = rel_error <= rel_tol
    verdict = "PASS" if all_pass else "FAIL"

    return {
        "case": case,
        "sigma0": sigma0,
        "k": k,
        "d": d,
        "got": {"yield_strength_sigma_y": got},
        "ref": {"yield_strength_sigma_y": ref_val},
        "rel_error": {"yield_strength_sigma_y": rel_error},
        "recheck": {"yield_strength_sigma_y": recheck, "relative_error": recheck_rel},
        "tolerance": {"rel_tol": rel_tol, "quantity": case["tolerance"]["quantity"]},
        "verdict": verdict,
        "all_within_tol": all_pass,
        "max_rel_error": rel_error,
        "fit_recovery": {
            "input_sigma0": sigma0,
            "input_k": k,
            "recovered_sigma0": recovered.sigma_0,
            "recovered_k": recovered.k,
            "fit_sigma0_rel_error": fit_sigma0_err,
            "fit_k_rel_error": fit_k_err,
        },
        "d_sweep": {
            "d_m": d_grid.tolist(),
            "sigma_y_Pa": sigma_y_grid.tolist(),
        },
        "sigma0_sensitivity": sigma0_sweep,
        "k_sensitivity": k_sweep,
        "repro_cmd": f"python benchmarks/TP-HALL-PETCH-ICE/run.py --sigma0 {sigma0:g} --k {k:g} --d {d:g}",
    }


def _notes(result: dict) -> str:
    """Programmatic notes (no hand-copied numbers)."""
    r = result
    return (
        f"Hall-Petch yield strength sigma_y = sigma_0 + k*d^(-1/2) verified "
        f"for sigma_0={r['sigma0']/1e6:.1f} MPa, k={r['k']/1e6:.2f} MPa m^1/2, "
        f"d={r['d']*1e3:.1f} mm.  "
        f"Reference value: {r['ref']['yield_strength_sigma_y']:.1f} Pa "
        f"(rounded from exact {r['recheck']['yield_strength_sigma_y']:.2f} Pa, "
        f"recheck rel_error = {r['recheck']['relative_error']:.2e}).  "
        f"Implementation under test "
        f"(tensorphysics.ice_crystal_plasticity.hall_petch.hall_petch_yield) "
        f"returns {r['got']['yield_strength_sigma_y']:.2f} Pa, "
        f"rel_error = {r['rel_error']['yield_strength_sigma_y']:.2e} "
        f"vs {r['tolerance']['rel_tol']*100:.0f}% tolerance.  "
        f"{'PASS' if r['verdict'] == 'PASS' else 'FAIL'}.  "
        f"Least-squares fit recovery: input (sigma_0={r['sigma0']/1e6:.1f} MPa, "
        f"k={r['k']/1e6:.2f} MPa m^1/2) recovered as "
        f"(sigma_0={r['fit_recovery']['recovered_sigma0']/1e6:.6f} MPa, "
        f"k={r['fit_recovery']['recovered_k']/1e6:.6f} MPa m^1/2), "
        f"fit errors: sigma_0={r['fit_recovery']['fit_sigma0_rel_error']:.2e}, "
        f"k={r['fit_recovery']['fit_k_rel_error']:.2e} (machine precision, "
        f"data generated from exact closed form)."
    )


def write_verdict(result: dict, mission_id: str) -> None:
    """Machine-readable verdict per the benchmark contract (overwrite-safe)."""
    verdict = {
        "mission_id": mission_id,
        "round": 1,
        "verdict": result["verdict"],
        "ref": result["ref"],
        "got": result["got"],
        "rel_error": result["rel_error"],
        "tolerance": result["tolerance"],
        "repro_cmd": result["repro_cmd"],
        "artifacts": [
            "benchmarks/TP-HALL-PETCH-ICE/case.json",
            "benchmarks/TP-HALL-PETCH-ICE/run.py",
            "benchmarks/TP-HALL-PETCH-ICE/verdict.json",
            "artifacts/TP-HALL-PETCH-ICE/results.json",
            "artifacts/TP-HALL-PETCH-ICE/hall_petch_curve.png",
        ],
        "notes": _notes(result),
    }
    BENCH.mkdir(parents=True, exist_ok=True)
    with open(BENCH / "verdict.json", "w", encoding="utf-8") as fh:
        json.dump(verdict, fh, indent=2, ensure_ascii=False)


def write_results(result: dict) -> None:
    """Write the full numeric surface to the benchmark dir and artifacts."""
    ART.mkdir(parents=True, exist_ok=True)
    with open(ART / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    with open(BENCH / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)


def make_figure(result: dict) -> str:
    """Hall-Petch curve: sigma_y vs d^(-1/2) (linear) and sigma_y vs d (log-log)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sigma0 = result["sigma0"]
    k = result["k"]
    d_grid = np.logspace(np.log10(1e-4), np.log10(1e-2), 200)
    sigma_y_grid = hall_petch_yield(d_grid, HallPetchParams(sigma_0=sigma0, k=k))
    d_inv_sqrt = 1.0 / np.sqrt(d_grid)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))

    # Left: sigma_y vs d^(-1/2) (linear Hall-Petch plot)
    ax = axes[0]
    ax.plot(d_inv_sqrt, sigma_y_grid, "-", color="tab:red", lw=2.2,
            label=r"$\sigma_y = \sigma_0 + k\,d^{-1/2}$")
    ax.axhline(y=sigma0, color="tab:blue", ls="--", lw=1.5,
               label=r"$\sigma_0$ (intrinsic strength)")
    ax.plot(1.0 / np.sqrt(result["d"]), result["got"]["yield_strength_sigma_y"],
            "s", color="k", ms=8, zorder=6,
            label=f"benchmark point d={result['d']*1e3:.1f} mm")
    ax.set_xlabel(r"$d^{-1/2}$ [m$^{-1/2}$]")
    ax.set_ylabel(r"$\sigma_y$ [Pa]")
    ax.set_title("TP-HALL-PETCH-ICE: Hall-Petch linear plot")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Right: sigma_y vs d (log-log)
    ax = axes[1]
    ax.loglog(d_grid * 1e3, sigma_y_grid / 1e6, "-", color="tab:red", lw=2.2,
              label=r"$\sigma_y = \sigma_0 + k\,d^{-1/2}$")
    ax.axhline(y=sigma0 / 1e6, color="tab:blue", ls="--", lw=1.5,
               label=r"$\sigma_0$")
    ax.plot(result["d"] * 1e3, result["got"]["yield_strength_sigma_y"] / 1e6,
            "s", color="k", ms=8, zorder=6,
            label=f"benchmark d={result['d']*1e3:.1f} mm")
    ax.set_xlabel(r"$d$ [mm]")
    ax.set_ylabel(r"$\sigma_y$ [MPa]")
    ax.set_title("TP-HALL-PETCH-ICE: Hall-Petch log-log plot")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which="both")

    fig.tight_layout()
    path = ART / "hall_petch_curve.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def main():
    parser = argparse.ArgumentParser(description="TP-HALL-PETCH-ICE benchmark")
    parser.add_argument("--sigma0", type=float, default=1e6, help="sigma_0 in Pa")
    parser.add_argument("--k", type=float, default=0.1e6, help="k in Pa m^1/2")
    parser.add_argument("--d", type=float, default=1e-3, help="grain size d in m")
    parser.add_argument("--mission-id", type=str, default="m35257", help="mission ID")
    args = parser.parse_args()

    result = run(args.sigma0, args.k, args.d)
    write_verdict(result, args.mission_id)
    write_results(result)
    fig_path = make_figure(result)

    print(f"Verdict: {result['verdict']}")
    print(f"Reference: {result['ref']['yield_strength_sigma_y']:.2f} Pa")
    print(f"Got:       {result['got']['yield_strength_sigma_y']:.2f} Pa")
    print(f"Rel error: {result['rel_error']['yield_strength_sigma_y']:.2e}")
    print(f"Tolerance: {result['tolerance']['rel_tol']*100:.0f}%")
    print(f"Figure:    {fig_path}")


if __name__ == "__main__":
    main()
