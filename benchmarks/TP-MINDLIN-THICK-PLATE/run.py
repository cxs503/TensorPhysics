#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Benchmark: TP-MINDLIN-THICK-PLATE

Simply-supported square thick plate under uniform load.
Verifies Reissner-Mindlin (FSDT) centre deflection coefficient C_M.
"""

import argparse
import json
import math
import sys
import os

# Add src to path
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
_src_dir = os.path.join(_repo_root, 'src')
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from tensorphysics.composite_mechanics.laminate_plate import Lamina, Laminate, fsdt_navier_deflection


def main():
    parser = argparse.ArgumentParser(description="TP-MINDLIN-THICK-PLATE benchmark")
    parser.add_argument("--a", type=float, default=1.0, help="Plate length a [m]")
    parser.add_argument("--b", type=float, default=1.0, help="Plate width b [m]")
    parser.add_argument("--h", type=float, default=0.1, help="Plate thickness h [m]")
    parser.add_argument("--E", type=float, default=200e9, help="Young's modulus E [Pa]")
    parser.add_argument("--nu", type=float, default=0.3, help="Poisson's ratio")
    parser.add_argument("--q", type=float, default=1e4, help="Uniform pressure q [Pa]")
    parser.add_argument("--kappa", type=float, default=5.0/6.0, help="Shear correction factor")
    parser.add_argument("--m_max", type=int, default=201, help="Max mode m")
    parser.add_argument("--n_max", type=int, default=201, help="Max mode n")
    parser.add_argument("--ref_C_M", type=float, default=0.0042728423, help="Reference C_M")
    parser.add_argument("--rel_tol", type=float, default=0.02, help="Relative tolerance")
    args = parser.parse_args()

    # Create isotropic lamina
    lam = Lamina.isotropic(args.E, args.nu)
    
    # Create laminate with single ply
    layup = [(0.0, args.h)]
    laminate = Laminate(layup, lam, shear_correction=args.kappa)
    
    # Calculate deflection using FSDT Navier solution
    res = fsdt_navier_deflection(laminate, args.a, args.b, args.q, m_max=args.m_max, n_max=args.n_max)
    
    # Calculate D
    D = args.E * args.h**3 / (12.0 * (1.0 - args.nu**2))
    
    # Calculate C_M
    C_M_got = res.w_max * D / (args.q * args.a**4)
    
    # Calculate relative error
    ref_C_M = args.ref_C_M
    rel_error = abs(C_M_got - ref_C_M) / ref_C_M
    
    # Determine pass/fail
    passed = rel_error <= args.rel_tol
    
    # Prepare results
    results = {
        "mission_id": "m35386",
        "round": 1,
        "verdict": "PASS" if passed else "FAIL",
        "ref": {
            "C_M": ref_C_M,
            "source": "Mindlin (1951) J. Appl. Mech. 18, 31-38; Reissner (1945) J. Appl. Mech. 12, A69-A77; Timoshenko & Woinowsky-Krieger (1959)"
        },
        "got": {
            "C_M": C_M_got,
            "w_center_m": res.w_max,
            "D_Nm": D,
            "solver": "FSDT-Navier (composite_mechanics.laminate_plate.fsdt_navier_deflection)",
            "m_max": args.m_max,
            "n_max": args.n_max
        },
        "rel_error": {
            "C_M": rel_error,
            "tolerance": args.rel_tol
        },
        "repro_cmd": f"python benchmarks/TP-MINDLIN-THICK-PLATE/run.py --a {args.a} --b {args.b} --h {args.h} --E {args.E} --nu {args.nu} --q {args.q} --kappa {args.kappa}",
        "artifacts": ["benchmarks/TP-MINDLIN-THICK-PLATE/verdict.json"],
        "notes": f"{'PASS' if passed else 'FAIL'}: C_M error {rel_error:.6%} vs ref {ref_C_M} (tol {args.rel_tol:.2%})."
    }
    
    # Write verdict.json
    verdict_path = os.path.join(os.path.dirname(__file__), "verdict.json")
    with open(verdict_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(json.dumps(results, indent=2))
    
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
