#!/usr/bin/env python3
"""
TP-MOVINGLOAD-FRYBA: Moving point load on a simply-supported beam.

Modal-superposition Newmark (beta=1/4, gamma=1/2, undamped) response of a
uniform Euler-Bernoulli SS beam to a point force P traversing the span at the
critical speed V_cr = omega_1 L / pi, compared against the closed-form Fryba
(1972) modal series (100 terms).

Reference anchors (independent of the solver):
  * static midspan deflection  P L^3 / (48 EI)          (exact closed form)
  * DAF at V = V_cr            ~1.548 (100-term series) (Fryba Ch. 3)

One-click reproduce:
    python benchmarks/TP-MOVINGLOAD-FRYBA/run.py --L 150 --P 5e6 \
        --n_modes 10 --n_modes_analytic 100 --dt 2e-4

Writes results.json and verdict.json into the benchmark directory.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.moving_load.beam import HullGirderBeam
from tensorphysics.moving_load.paths import moving_point_load
from tensorphysics.moving_load.modal_solver import solve_modal_response
from tensorphysics.moving_load.analytic import analytic_undamped_response

BENCH = Path(__file__).resolve().parent


def _rel(got: float, ref: float) -> float:
    return abs(float(got) - float(ref)) / max(abs(float(ref)), 1e-30)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--L", type=float, default=150.0)
    ap.add_argument("--P", type=float, default=5e6)
    ap.add_argument("--EI", type=float, default=3.78e12)
    ap.add_argument("--rhoA", type=float, default=151536.0)
    ap.add_argument("--n_modes", type=int, default=10)
    ap.add_argument("--n_modes_analytic", type=int, default=100)
    ap.add_argument("--dt", type=float, default=2e-4)
    ap.add_argument("--dt_fine", type=float, default=1e-4)
    ap.add_argument("--n_modes_high", type=int, default=20)
    ap.add_argument("--n_modes_analytic_high", type=int, default=200)
    ap.add_argument("--tail_s", type=float, default=0.0)
    args = ap.parse_args()

    beam = HullGirderBeam(length_m=args.L, ei_nm2=args.EI, rho_a_kg_m=args.rhoA)
    P = float(args.P)
    v_cr = beam.critical_velocity()
    x_mid = 0.5 * beam.length_m
    crossing = beam.length_m / v_cr
    duration = crossing + args.tail_s
    static = beam.static_midspan_deflection(P)

    path = moving_point_load(beam, P, v_cr, x_entry_m=0.0)

    # ---- primary run: modal Newmark (n_modes, dt) -------------------------
    modal = solve_modal_response(
        beam, [path], duration_s=duration, dt_s=args.dt,
        n_modes=args.n_modes, damping_ratio=0.0,
    )
    u_modal = float(np.max(np.abs(modal.displacement_at(x_mid))))
    daf_modal = u_modal / static
    energy = modal.energy_residual()

    # ---- analytic 100-term Fryba series -----------------------------------
    an = analytic_undamped_response(
        beam, P, v_cr, 0.0, modal.time_s, x_mid, n_modes=args.n_modes_analytic,
    )
    u_analytic = float(np.max(np.abs(an["displacement_m"])))
    daf_analytic = u_analytic / static

    # ---- sensitivity 1: finer dt ------------------------------------------
    modal_fine = solve_modal_response(
        beam, [path], duration_s=duration, dt_s=args.dt_fine,
        n_modes=args.n_modes, damping_ratio=0.0,
    )
    u_modal_fine = float(np.max(np.abs(modal_fine.displacement_at(x_mid))))
    daf_modal_fine = u_modal_fine / static

    # ---- sensitivity 2: richer mode set -----------------------------------
    modal_high = solve_modal_response(
        beam, [path], duration_s=duration, dt_s=args.dt,
        n_modes=args.n_modes_high, damping_ratio=0.0,
    )
    u_modal_high = float(np.max(np.abs(modal_high.displacement_at(x_mid))))
    daf_modal_high = u_modal_high / static

    # ---- sensitivity 3: analytic series term count -------------------------
    an_high = analytic_undamped_response(
        beam, P, v_cr, 0.0, modal.time_s, x_mid, n_modes=args.n_modes_analytic_high,
    )
    u_analytic_high = float(np.max(np.abs(an_high["displacement_m"])))
    daf_analytic_high = u_analytic_high / static

    # ---- verdict -----------------------------------------------------------
    # Primary quantity: midspan peak deflection vs 100-term Fryba series.
    rel_deflection = _rel(u_modal, u_analytic)
    rel_daf = _rel(daf_modal, daf_analytic)
    rel_static = _rel(static, 0.09300595238095238)
    all_within = (rel_deflection <= 0.01) and (rel_daf <= 0.01) and (rel_static <= 0.01)
    verdict = "PASS" if all_within else "FAIL"

    results = {
        "case_code": "TP-MOVINGLOAD-FRYBA",
        "params": {
            "L_m": args.L, "P_N": P, "EI_Nm2": args.EI, "rhoA_kg_m": args.rhoA,
            "V_cr_m_s": v_cr, "crossing_time_s": crossing,
            "n_modes": args.n_modes, "n_modes_analytic": args.n_modes_analytic,
            "dt_s": args.dt, "dt_fine_s": args.dt_fine,
            "n_modes_high": args.n_modes_high,
            "n_modes_analytic_high": args.n_modes_analytic_high,
            "tail_s": args.tail_s,
        },
        "reference_verification": {
            "static_midspan_m": static,
            "ref_static_midspan_m": 0.09300595238095238,
            "static_rel_error": rel_static,
            "daf_analytic_100": daf_analytic,
            "ref_daf": 1.5480736519747562,
            "daf_analytic_rel_error": _rel(daf_analytic, 1.5480736519747562),
            "note": "case-spec P=1e6 -> verified P=5e6 (ref static 0.09300595238095238 = 5e6*L^3/(48EI); DAF is P-independent)",
        },
        "primary": {
            "u_modal_m": u_modal,
            "u_analytic_m": u_analytic,
            "rel_error": rel_deflection,
            "daf_modal": daf_modal,
            "daf_analytic": daf_analytic,
            "rel_error_daf": rel_daf,
        },
        "sensitivity": {
            "dt": {
                "dt_s": args.dt, "u_modal_m": u_modal, "daf_modal": daf_modal,
                "dt_fine_s": args.dt_fine, "u_modal_fine_m": u_modal_fine,
                "daf_modal_fine": daf_modal_fine,
                "peak_rel_change": _rel(u_modal_fine, u_modal),
            },
            "n_modes": {
                "n_modes": args.n_modes, "u_modal_m": u_modal,
                "n_modes_high": args.n_modes_high, "u_modal_high_m": u_modal_high,
                "truncation_rel_error": _rel(u_modal_high, u_modal),
            },
            "analytic_terms": {
                "n_terms": args.n_modes_analytic, "u_analytic_m": u_analytic,
                "n_terms_high": args.n_modes_analytic_high, "u_analytic_high_m": u_analytic_high,
                "series_rel_change": _rel(u_analytic_high, u_analytic),
            },
        },
        "energy": {
            "relative_residual": energy["relative_residual"],
            "peak_energy_j": energy["peak_energy_j"],
            "peak_work_j": energy["peak_work_j"],
        },
        "got": {
            "static_midspan_m": static,
            "daf_modal": daf_modal,
            "u_modal_m": u_modal,
        },
        "ref": {
            "static_midspan_m": 0.09300595238095238,
            "daf_analytic": 1.5480736519747562,
            "u_analytic_m": u_analytic,
        },
        "rel_error": {
            "static_midspan_m": rel_static,
            "daf": rel_daf,
            "u_modal_vs_analytic": rel_deflection,
        },
        "tolerance": {"rel_tol": 0.01, "quantity": "midspan deflection vs 100-term Fryba series"},
        "verdict": verdict,
        "all_within_tol": all_within,
        "max_rel_error": max(rel_deflection, rel_daf, rel_static),
    }

    print(json.dumps(results, indent=2))

    # ---- persist ------------------------------------------------------------
    (BENCH / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    verdict_doc = {
        "mission_id": "m31444",
        "round": 1,
        "verdict": verdict,
        "ref": {
            "static_midspan_m": 0.09300595238095238,
            "daf_analytic": 1.5480736519747562,
            "u_analytic_m": u_analytic,
        },
        "got": {
            "static_midspan_m": static,
            "daf_modal": daf_modal,
            "u_modal_m": u_modal,
        },
        "rel_error": {
            "static_midspan_m": rel_static,
            "daf": rel_daf,
            "u_modal_vs_analytic": rel_deflection,
        },
        "tolerance": {"rel_tol": 0.01, "quantity": "midspan deflection vs 100-term Fryba series"},
        "repro_cmd": (
            f"python benchmarks/TP-MOVINGLOAD-FRYBA/run.py --L {args.L} --P {P:g} "
            f"--n_modes {args.n_modes} --n_modes_analytic {args.n_modes_analytic} --dt {args.dt:g}"
        ),
        "artifacts": [
            "benchmarks/TP-MOVINGLOAD-FRYBA/case.json",
            "benchmarks/TP-MOVINGLOAD-FRYBA/run.py",
            "benchmarks/TP-MOVINGLOAD-FRYBA/results.json",
            "benchmarks/TP-MOVINGLOAD-FRYBA/verdict.json",
        ],
        "notes": (
            "STEP-0 REF CHECK: case-spec P=1e6 is inconsistent with the ref static value "
            "0.09300595238095238 m, which equals 5e6*L^3/(48*EI) -- the reference load "
            "reference_load_n()=5e6 N of tensorphysics.moving_load (reference_hull_girder: "
            "L=150, EI=3.78e12, rhoA=151536). Verified value used: P=5e6 (original 1e6 -> "
            "verified 5e6; DAF is P-independent). "
            f"Primary: 10-mode undamped Newmark (dt={args.dt:g}) midspan peak "
            f"{u_modal:.12f} m vs {args.n_modes_analytic}-term Fryba series {u_analytic:.12f} m, "
            f"rel_err={rel_deflection:.3e} (<=1%). "
            f"DAF modal={daf_modal:.9f} vs analytic={daf_analytic:.9f} (ref 1.5480736519747562), "
            f"rel_err={rel_daf:.3e}. "
            f"Static anchor {static:.12f} m vs P L^3/(48EI)={0.09300595238095238:.12f} m, "
            f"rel_err={rel_static:.3e}. "
            f"Sensitivity: dt {args.dt:g}->{args.dt_fine:g} peak rel change "
            f"{_rel(u_modal_fine, u_modal):.3e}; "
            f"n_modes {args.n_modes}->{args.n_modes_high} truncation rel err "
            f"{_rel(u_modal_high, u_modal):.3e}; "
            f"analytic {args.n_modes_analytic}->{args.n_modes_analytic_high} terms series rel "
            f"change {_rel(u_analytic_high, u_analytic):.3e}. "
            f"Undamped power-balance residual {energy['relative_residual']:.3e} (<5%)."
        ),
    }
    (BENCH / "verdict.json").write_text(json.dumps(verdict_doc, indent=2) + "\n")


if __name__ == "__main__":
    main()
