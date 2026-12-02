#!/usr/bin/env python3
"""Benchmark TP-ADFREEZE-FRED84: adfreeze shear strength vs Frederking (1984).

One-click reproduction (from the repository root)::

    python benchmarks/TP-ADFREEZE-FRED84/run.py \
        --temps -2 -5 -10 -20 --contact-time 1e5 --salinity 0 --roughness 0

Reuses the existing TensorPhysics capability
:mod:`tensorphysics.ice.adfreeze` (no new physics is introduced here):

    tau = tau_ref(dT) * eta_freeze(t, dT) * phi_rough(Ra) * phi_salt(T, S)

with the saturating closure ``tau_ref = tau_sat*dT/(dT+d_half)`` calibrated
on the four digitised Frederking temperatures (see
:mod:`tensorphysics.ice.references`).

Outputs (written next to this file):

* ``results.json``  - per-temperature got/ref/rel_error, factor decomposition,
  sensitivity probes, calibration constants.
* ``verdict.json``  - machine-readable PASS/FAIL against ``rel_tol``.
* ``figures/adfreeze_vs_frederking.png`` - model curve vs reference points.

Exit code 0 on PASS, 1 on FAIL (the numbers are written either way).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tensorphysics.ice import (  # noqa: E402
    FREDERKING_ADFREEZE,
    adfreeze_strength,
    adfreeze_strength_state,
    calibrate_reference_strength,
    frederking_strengths,
    frederking_temperatures,
    reference_strength_mpa,
)
from tensorphysics.ice import adfreeze as adf  # noqa: E402

MISSION_ID = 28994
ROUND = 1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--temps", nargs="+", type=float, default=None,
                   help="ice temperatures [degC]; default from case.json")
    p.add_argument("--contact-time", type=float, default=None,
                   help="contact time [s]; default from case.json")
    p.add_argument("--salinity", type=float, default=None,
                   help="bulk salinity [g/kg]; default from case.json")
    p.add_argument("--roughness", type=float, default=None,
                   help="steel roughness Ra [um]; default from case.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    case = json.loads((HERE / "case.json").read_text())
    params = dict(case["params"])
    if args.temps is not None:
        params["T_C"] = args.temps
    if args.contact_time is not None:
        params["contact_time_s"] = args.contact_time
    if args.salinity is not None:
        params["salinity_gkg"] = args.salinity
    if args.roughness is not None:
        params["roughness_um"] = args.roughness

    temps = [float(t) for t in params["T_C"]]
    t_contact = float(params["contact_time_s"])
    salinity = float(params["salinity_gkg"])
    roughness = float(params["roughness_um"])

    # ------------------------------------------------------------------
    # Step 0: cross-check the case reference values against the in-repo
    # literature transcription (FREDERKING_ADFREEZE).  The benchmark must
    # not silently drift from the repository's own reference table.
    # ------------------------------------------------------------------
    repo_ref = {rec["T_C"]: rec["tau_MPa"] for rec in FREDERKING_ADFREEZE}
    ref_check = []
    for rec in case["ref"]:
        # map quantity name -> temperature
        t_c = float(rec["quantity"].rsplit("_at_", 1)[1].replace("C", ""))
        repo_val = repo_ref.get(t_c)
        ref_check.append({
            "quantity": rec["quantity"],
            "case_value_MPa": rec["value"],
            "repo_value_MPa": repo_val,
            "consistent": repo_val is not None
            and abs(rec["value"] - repo_val) < 1e-12,
        })
    ref_consistent = all(r["consistent"] for r in ref_check)

    # ------------------------------------------------------------------
    # Step 1: model evaluation at the four temperatures
    # ------------------------------------------------------------------
    rows = []
    for t_c in temps:
        st = adfreeze_strength_state(
            t_c,
            contact_time_s=t_contact,
            salinity_gkg=salinity,
            roughness_um=roughness,
        )
        ref = repo_ref[t_c]
        got = st.tau_adfreeze_mpa
        rel = abs(got - ref) / abs(ref)
        rows.append({
            "T_C": t_c,
            "ref_MPa": ref,
            "got_MPa": got,
            "rel_error": rel,
            "within_tol": rel <= case["tolerance"]["rel_tol"],
            "decomposition": st.as_dict(),
        })

    rel_tol = case["tolerance"]["rel_tol"]
    verdict = "PASS" if all(r["within_tol"] for r in rows) else "FAIL"

    # ------------------------------------------------------------------
    # Step 2: sensitivity probes (documented in the report)
    # ------------------------------------------------------------------
    sens = {}
    # (a) contact time: default 1e4 s vs case 1e5 s at the warmest point
    for t_probe in (1.0e4, 1.0e5):
        sens[f"contact_time_{t_probe:.0e}s"] = {
            f"T{t_c:.0f}C": adfreeze_strength(
                t_c, t_probe, salinity, roughness) for t_c in temps
        }
    # (b) roughness: polished (0 um) vs as-received hull (2.5 um)
    sens["roughness_2.5um"] = {
        f"T{t_c:.0f}C": adfreeze_strength(t_c, t_contact, salinity, 2.5)
        for t_c in temps
    }
    # (c) gap scale: default 5 mm vs 2 mm at -2 C (kinetics-limited point)
    sens["gap_2mm_at_-2C"] = adfreeze_strength(
        -2.0, t_contact, salinity, roughness, gap_scale_m=2.0e-3)

    # ------------------------------------------------------------------
    # Step 3: calibration reproducibility (constants vs re-fit)
    # ------------------------------------------------------------------
    tau_sat_fit, d_half_fit, rms_fit = calibrate_reference_strength(
        frederking_temperatures(), frederking_strengths()
    )
    calibration = {
        "TAU_SAT_MPA_module": adf.TAU_SAT_MPA,
        "D_HALF_K_module": adf.D_HALF_K,
        "TAU_SAT_MPA_refit": tau_sat_fit,
        "D_HALF_K_refit": d_half_fit,
        "rms_rel_error_refit": rms_fit,
        "tau_ice_cap_MPa": adf.TAU_ICE_CAP_MPA,
    }

    # ------------------------------------------------------------------
    # Step 4: outputs
    # ------------------------------------------------------------------
    results = {
        "code": case["code"],
        "mission_id": MISSION_ID,
        "round": ROUND,
        "params": params,
        "ref_check_vs_repo": ref_check,
        "ref_consistent_with_repo": ref_consistent,
        "rows": rows,
        "sensitivity": sens,
        "calibration": calibration,
        "verdict": verdict,
        "rel_tol": rel_tol,
        "max_rel_error": max(r["rel_error"] for r in rows),
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2))

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {f"T{r['T_C']:.0f}C_MPa": r["ref_MPa"] for r in rows},
        "got": {f"T{r['T_C']:.0f}C_MPa": r["got_MPa"] for r in rows},
        "rel_error": {f"T{r['T_C']:.0f}C": r["rel_error"] for r in rows},
        "tolerance": case["tolerance"],
        "repro_cmd": (
            "python benchmarks/TP-ADFREEZE-FRED84/run.py "
            "--temps -2 -5 -10 -20 --contact-time 1e5 --salinity 0 "
            "--roughness 0"
        ),
        "artifacts": [
            "benchmarks/TP-ADFREEZE-FRED84/case.json",
            "benchmarks/TP-ADFREEZE-FRED84/run.py",
            "benchmarks/TP-ADFREEZE-FRED84/results.json",
            "benchmarks/TP-ADFREEZE-FRED84/verdict.json",
            "benchmarks/TP-ADFREEZE-FRED84/figures/adfreeze_vs_frederking.png",
        ],
        "notes": (
            "Model = tensorphysics.ice.adfreeze (saturating closure "
            f"tau_sat={adf.TAU_SAT_MPA}, d_half={adf.D_HALF_K} K, "
            f"cap {adf.TAU_ICE_CAP_MPA} MPa), saturated contact "
            f"t={t_contact:.0e} s, freshwater, polished steel. "
            f"Reference values cross-checked against "
            "src/tensorphysics/ice/references.py FREDERKING_ADFREEZE: "
            f"consistent={ref_consistent}. "
            f"max rel_error = {results['max_rel_error']:.4f} vs tol {rel_tol}."
        ),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))

    # figure: model curve vs reference points
    fig_dir = HERE / "figures"
    fig_dir.mkdir(exist_ok=True)
    t_grid = np.linspace(-30.0, -0.5, 240)
    tau_grid = np.array([
        adfreeze_strength(t, t_contact, salinity, roughness) for t in t_grid
    ])
    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=140)
    ax.plot(t_grid, tau_grid, "-", color="tab:blue", lw=2,
            label="TensorPhysics adfreeze model (saturated, polished steel)")
    ax.scatter([r["T_C"] for r in rows], [r["ref_MPa"] for r in rows],
               marker="o", s=70, color="tab:red", zorder=5,
               label="Frederking (1984) digitised mid-range")
    for r in rows:
        ax.annotate(
            f"{r['got_MPa']:.3f} / {r['ref_MPa']:.2f} MPa\n"
            f"({100*r['rel_error']:.1f}%)",
            (r["T_C"], r["ref_MPa"]),
            textcoords="offset points", xytext=(8, 10), fontsize=8,
        )
    ax.set_xlabel("Ice temperature [degC]")
    ax.set_ylabel("Adfreeze shear strength [MPa]")
    ax.set_title("TP-ADFREEZE-FRED84: model vs Frederking (1984)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "adfreeze_vs_frederking.png")
    plt.close(fig)

    # console summary
    print(f"verdict = {verdict}  (max rel_error = "
          f"{results['max_rel_error']:.4f}, tol = {rel_tol})")
    for r in rows:
        print(f"  T={r['T_C']:6.1f} C  ref={r['ref_MPa']:.3f} MPa  "
              f"got={r['got_MPa']:.4f} MPa  rel_err={r['rel_error']:.4f}  "
              f"{'OK ' if r['within_tol'] else 'BAD'}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
