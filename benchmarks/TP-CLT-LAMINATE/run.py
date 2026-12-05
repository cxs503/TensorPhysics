#!/usr/bin/env python3
"""Benchmark: [0/90]2s T300/5208 laminate in-plane stiffness A11 vs exact CLT integral.

Solver: tensorphysics.composite_mechanics.laminate_plate (abd_matrices / Laminate /
        T300_5208 / parse_layup) — the CLT A/B/D integral over the ply stack.
Reference: Reddy (2004) standard T300/5208 example, A11 = 96.078648787 MN/m
           (= 96078648.787 N/m), independently recomputed here from the closed
           form A11 = 4*(Q11+Q22)*t_ply for the symmetric [0/90]2s stack.

Usage:
    # one-click reproduce (defaults = case spec)
    python benchmarks/TP-CLT-LAMINATE/run.py
    # explicit material / layup
    python benchmarks/TP-CLT-LAMINATE/run.py --E1 181e9 --E2 10.3e9 --G12 7.17e9 \
        --nu12 0.28 --t_ply 0.000125 --layup 0/90/0/90/90/0/90/0
    # sensitivity / convergence study (extra checks, always run)
    python benchmarks/TP-CLT-LAMINATE/run.py --output artifacts/TP-CLT-LAMINATE/results.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Ensure the repo root is on the path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorphysics.composite_mechanics.laminate_plate import (
    Lamina,
    Laminate,
    T300_5208,
    abd_matrices,
    parse_layup,
)

#: Reference value from the case spec (Reddy 2004, standard T300/5208 example)
REF_A11_NM = 96078648.787  # N/m
REF_D11_NM = 10.686        # N·m (secondary check, from case params)
REL_TOL = 0.02             # 2%


def closed_form_A11(lamina: Lamina, t_ply: float) -> float:
    """Independent closed form for the symmetric [0/90]2s stack.

    A11 = sum_k Qbar11_k * t_k = 4*(Q11 + Q22)*t_ply  (4 x 0-deg + 4 x 90-deg plies).
    """
    return 4.0 * (lamina.Q11 + lamina.Q22) * t_ply


def main():
    parser = argparse.ArgumentParser(description="TP-CLT-LAMINATE benchmark")
    parser.add_argument("--E1", type=float, default=181.0e9, help="E1 [Pa]")
    parser.add_argument("--E2", type=float, default=10.3e9, help="E2 [Pa]")
    parser.add_argument("--G12", type=float, default=7.17e9, help="G12 [Pa]")
    parser.add_argument("--nu12", type=float, default=0.28, help="nu12")
    parser.add_argument("--t_ply", type=float, default=0.000125, help="ply thickness [m]")
    parser.add_argument("--layup", type=str,
                        default="0/90/0/90/90/0/90/0",
                        help="explicit ply-angle sequence (bottom-up), 8 plies")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path (default: stdout)")
    args = parser.parse_args()

    lamina = Lamina(E1=args.E1, E2=args.E2, G12=args.G12, nu12=args.nu12,
                    name="T300/5208")
    plies = [(float(a), args.t_ply) for a in args.layup.split("/")]

    t0 = time.time()
    res = abd_matrices(plies, lamina)
    A11 = float(res["A"][0, 0])
    D11 = float(res["D"][0, 0])
    B11 = float(res["B"][0, 0])
    h = float(res["thickness"])
    elapsed = time.time() - t0

    # Independent closed-form cross-check
    A11_cf = closed_form_A11(lamina, args.t_ply)

    rel_err = abs(A11 - REF_A11_NM) / REF_A11_NM
    rel_err_cf = abs(A11_cf - REF_A11_NM) / REF_A11_NM
    rel_err_D11 = abs(D11 - REF_D11_NM) / REF_D11_NM
    passed = rel_err <= REL_TOL

    print("=== TP-CLT-LAMINATE Benchmark ===")
    print(f"Material: E1={args.E1:.3e} Pa, E2={args.E2:.3e} Pa, "
          f"G12={args.G12:.3e} Pa, nu12={args.nu12}")
    print(f"Layup: {args.layup} ({len(plies)} plies, t_ply={args.t_ply*1e3:.3f} mm, "
          f"h={h*1e3:.3f} mm)")
    print(f"Reference A11 (Reddy 2004) = {REF_A11_NM:.6f} N/m = "
          f"{REF_A11_NM/1e6:.9f} MN/m")
    print(f"Computed A11 (CLT integral) = {A11:.6f} N/m = {A11/1e6:.9f} MN/m")
    print(f"Closed-form A11 = 4*(Q11+Q22)*t = {A11_cf:.6f} N/m")
    print(f"rel_error (integral vs ref) = {rel_err:.3e} "
          f"({rel_err*100:.6f}%)  [{'PASS' if passed else 'FAIL'}]")
    print(f"rel_error (closed-form vs ref) = {rel_err_cf:.3e}")
    print(f"D11 = {D11:.6f} N·m (ref {REF_D11_NM}), rel_error = {rel_err_D11:.3e}")
    print(f"B11 = {B11:.3e} N/m (symmetric stack -> ~0)")
    print(f"Elapsed: {elapsed:.3f} s")

    # ---- sensitivity / convergence checks (report requirement: >= 2 points) ----
    checks = {}

    # (1) Symmetry: [0/90]2s must have B = 0 (about mid-plane)
    checks["B11_abs"] = abs(B11)
    checks["B11_symmetric"] = abs(B11) < 1e-6 * A11

    # (2) Stack-order invariance of A (in-plane stiffness depends only on ply
    #     angles & thicknesses, not on stacking order): permuted stack [90/0/90/0/0/90/0/90]
    #     must give the same A11 (A is order-independent for same angle counts).
    permuted = [(90.0, args.t_ply), (0.0, args.t_ply), (90.0, args.t_ply),
                (0.0, args.t_ply), (0.0, args.t_ply), (90.0, args.t_ply),
                (0.0, args.t_ply), (90.0, args.t_ply)]
    A11_perm = float(abd_matrices(permuted, lamina)["A"][0, 0])
    checks["A11_permuted"] = A11_perm
    checks["A11_order_invariant"] = abs(A11_perm - A11) < 1e-9 * A11

    # (3) Thickness scaling: A11 ~ h (4-ply [0/90]s at same t_ply -> half of A11)
    A11_4ply = float(abd_matrices(
        [(0.0, args.t_ply), (90.0, args.t_ply), (90.0, args.t_ply), (0.0, args.t_ply)],
        lamina)["A"][0, 0])
    checks["A11_4ply"] = A11_4ply
    checks["A11_half_ratio"] = A11_4ply / A11
    checks["A11_scales_with_h"] = abs(A11_4ply / A11 - 0.5) < 1e-9

    # (4) Material sensitivity: 1% change in E1 -> ~1% change in A11 (Q11 dominates)
    lamina_E1p = Lamina(E1=args.E1 * 1.01, E2=args.E2, G12=args.G12,
                        nu12=args.nu12, name="E1+1%")
    A11_E1p = float(abd_matrices(plies, lamina_E1p)["A"][0, 0])
    checks["A11_E1_plus1pct"] = A11_E1p
    checks["A11_E1_sensitivity"] = (A11_E1p - A11) / A11

    for k, v in checks.items():
        print(f"  check {k}: {v}")

    # ---- build output ----
    output = {
        "benchmark": "TP-CLT-LAMINATE",
        "params": {
            "E1_Pa": args.E1,
            "E2_Pa": args.E2,
            "G12_Pa": args.G12,
            "nu12": args.nu12,
            "t_ply_m": args.t_ply,
            "layup": args.layup,
            "n_plies": len(plies),
            "h_m": h,
        },
        "reference": {
            "A11_N_m": REF_A11_NM,
            "A11_MN_m": REF_A11_NM / 1e6,
            "source": "Reddy (2004) Mechanics of Laminated Composite Plates and Shells, 2nd ed., CRC Press",
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "A11_inplane_stiffness",
        },
        "results": {
            "A11_N_m": A11,
            "A11_MN_m": A11 / 1e6,
            "A11_closed_form_N_m": A11_cf,
            "D11_N_m": D11,
            "B11_N_m": B11,
            "rel_error_A11": rel_err,
            "rel_error_A11_closed_form": rel_err_cf,
            "rel_error_D11": rel_err_D11,
            "elapsed_s": elapsed,
            "passed": passed,
        },
        "checks": checks,
        "gate_passed": passed,
    }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nResults written to {out_path}")
    else:
        print("\n--- JSON output ---")
        print(json.dumps(output, indent=2))

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
