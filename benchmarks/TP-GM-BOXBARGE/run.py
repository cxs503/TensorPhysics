#!/usr/bin/env python3
"""Benchmark: TP-GM-BOXBARGE — Metacentric height of a box-shaped barge.

Verifies that the structural_stability_coupling module computes the
correct intact GM for a box barge with rectangular waterplane.

Physics:
    BM = I_wp / nabla = B^2 / (12T)   (rectangular waterplane)
    KB = T / 2                         (box geometry)
    GM = KB + BM - KG

Reference: Lewis (1988) 'Principles of Naval Architecture', SNAME
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

# Ensure the src directory is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorphysics.structural_stability_coupling import (
    HullFormData,
    compute_gz_curve,
    compute_degradation,
    PlatePanelStructural,
)


def compute_gm_box_barge(L: float, B: float, T: float, KG: float, Cb: float = 1.0) -> dict:
    """Compute GM for a box-shaped barge using TensorPhysics API.

    Uses HullFormData.GM property which computes KB + BM_T - KG.
    For a box barge: KB = T/2, BM_T = B^2/(12T).
    """
    KB = T / 2.0
    I_wp = L * B ** 3 / 12.0
    nabla = L * B * T * Cb
    BM_T = I_wp / nabla

    hull = HullFormData(
        L=L,
        B=B,
        T=T,
        Cb=Cb,
        Cwp=1.0,  # rectangular waterplane
        KG=KG,
        KB=KB,
        BM_T=BM_T,
    )

    GM = hull.GM

    return {
        "L_m": L,
        "B_m": B,
        "T_m": T,
        "KG_m": KG,
        "Cb": Cb,
        "KB_m": KB,
        "I_wp_m4": I_wp,
        "nabla_m3": nabla,
        "BM_T_m": BM_T,
        "GM_m": GM,
    }


def compute_gm_via_degradation(L: float, B: float, T: float, KG: float, Cb: float = 1.0) -> dict:
    """Compute GM via compute_degradation with no degradation (intact).

    This exercises the full compute_degradation API path with zero damage.
    """
    KB = T / 2.0
    I_wp = L * B ** 3 / 12.0
    nabla = L * B * T * Cb

    # No panels yielding → intact state
    result = compute_degradation(
        panels=[],  # no damaged panels
        I_wp_elastic=I_wp,
        nabla=nabla,
        KG=KG,
        KB=KB,
        A_deck_total=L * B,
        A_bottom_total=L * B,
    )

    return {
        "L_m": L,
        "B_m": B,
        "T_m": T,
        "KG_m": KG,
        "Cb": Cb,
        "KB_m": KB,
        "I_wp_m4": I_wp,
        "nabla_m3": nabla,
        "BM_intact_m": result.BM_intact_m,
        "GM_intact_m": result.GM_intact_m,
        "damage_parameter": result.damage_parameter,
    }


def main():
    parser = argparse.ArgumentParser(description="TP-GM-BOXBARGE benchmark")
    parser.add_argument("--L", type=float, default=100.0, help="Length (m)")
    parser.add_argument("--B", type=float, default=20.0, help="Breadth (m)")
    parser.add_argument("--T", type=float, default=8.0, help="Draught (m)")
    parser.add_argument("--KG", type=float, default=6.0, help="KG (m)")
    parser.add_argument("--Cb", type=float, default=1.0, help="Block coefficient")
    parser.add_argument("--case", type=str, default=None, help="Path to case.json")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory")
    args = parser.parse_args()

    # Determine output directory
    if args.output_dir is None:
        output_dir = Path(__file__).parent
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load reference from case.json if available
    case_path = Path(args.case) if args.case else Path(__file__).parent / "case.json"
    ref_value = None
    ref_source = ""
    if case_path.exists():
        with open(case_path) as f:
            case = json.load(f)
        ref_value = case.get("ref", {}).get("value")
        ref_source = case.get("ref", {}).get("source", "")

    # Compute GM using both API paths
    result_hull = compute_gm_box_barge(args.L, args.B, args.T, args.KG, args.Cb)
    result_degrad = compute_gm_via_degradation(args.L, args.B, args.T, args.KG, args.Cb)

    # Use HullFormData path as primary (simpler, more direct)
    got_gm = result_hull["GM_m"]
    got_bm = result_hull["BM_T_m"]
    got_kb = result_hull["KB_m"]

    # Verify consistency between the two API paths
    gm_degrad = result_degrad["GM_intact_m"]
    consistency_check = abs(got_gm - gm_degrad) < 1e-12

    # Compute relative error vs reference
    if ref_value is not None:
        rel_error = abs(got_gm - ref_value) / abs(ref_value)
    else:
        rel_error = None

    # Verdict
    tol = 0.02  # from case.json
    passed = rel_error is not None and rel_error <= tol

    # Build results
    results = {
        "benchmark": "TP-GM-BOXBARGE",
        "params": {
            "L_m": args.L,
            "B_m": args.B,
            "T_m": args.T,
            "KG_m": args.KG,
            "Cb": args.Cb,
        },
        "computed": {
            "KB_m": got_kb,
            "BM_m": got_bm,
            "GM_m": got_gm,
            "I_wp_m4": result_hull["I_wp_m4"],
            "nabla_m3": result_hull["nabla_m3"],
        },
        "api_consistency": {
            "HullFormData.GM": got_gm,
            "compute_degradation.GM_intact": gm_degrad,
            "match": consistency_check,
        },
        "reference": {
            "GM_m": ref_value,
            "source": ref_source,
        },
        "error": {
            "rel_error": rel_error,
            "tolerance": tol,
            "passed": passed,
        },
        "verdict": "PASS" if passed else "FAIL",
    }

    # Write results.json
    results_path = output_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Results written to {results_path}")

    # Write verdict.json
    verdict = {
        "mission_id": "m31157",
        "round": 1,
        "verdict": results["verdict"],
        "ref": {
            "quantity": "metacentric_height_GM",
            "value_m": ref_value,
            "source": ref_source,
        },
        "got": {
            "quantity": "metacentric_height_GM",
            "value_m": got_gm,
            "KB_m": got_kb,
            "BM_m": got_bm,
        },
        "rel_error": rel_error,
        "tolerance": {"rel_tol": tol, "quantity": "metacentric_height_GM"},
        "repro_cmd": f"python benchmarks/TP-GM-BOXBARGE/run.py --L {args.L} --B {args.B} --T {args.T} --KG {args.KG}",
        "artifacts": [str(results_path)],
        "notes": (
            f"Box barge GM = KB + BM - KG with rectangular waterplane. "
            f"BM = B^2/(12T) = {got_bm:.4f} m, KB = T/2 = {got_kb:.4f} m. "
            f"Two API paths (HullFormData.GM and compute_degradation) agree: {consistency_check}. "
            f"Reference: {ref_source}"
        ),
    }

    verdict_path = output_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2, ensure_ascii=False)
    print(f"Verdict written to {verdict_path}")

    # Print summary
    print(f"\n{'='*60}")
    print(f"Benchmark: TP-GM-BOXBARGE")
    print(f"{'='*60}")
    print(f"Params: L={args.L}m, B={args.B}m, T={args.T}m, KG={args.KG}m, Cb={args.Cb}")
    print(f"Computed: KB={got_kb:.4f}m, BM={got_bm:.4f}m, GM={got_gm:.4f}m")
    if ref_value is not None:
        print(f"Reference: GM={ref_value:.4f}m")
        print(f"Rel error: {rel_error*100:.4f}%")
    print(f"Tolerance: {tol*100:.1f}%")
    print(f"Verdict: {results['verdict']}")
    print(f"{'='*60}")

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
