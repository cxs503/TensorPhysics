#!/usr/bin/env python3
"""Run TP-CLAMPED-CIRC-PLATE benchmark.

Usage:
    python benchmarks/TP-CLAMPED-CIRC-PLATE/run.py --a 1.0 --q 1e4 --D 1e6 --nu 0.3
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorphysics.plate_shell.clamped_circular_plate_fe import (
    ClampedCircularPlateFE,
    clamped_circular_plate_analytic,
)

BENCHMARK_DIR = Path(__file__).resolve().parent
RESULTS_FILE = BENCHMARK_DIR / "results.json"
VERDICT_FILE = BENCHMARK_DIR / "verdict.json"

# Reference value from Timoshenko & Woinowsky-Krieger (1959)
REF_VALUE = 0.00015625  # m
REL_TOL = 0.02


def run_benchmark(a: float, q: float, D: float, nu: float, n_elem: int = 20):
    """Run the FEM benchmark and return results."""
    # Solve FEM
    fe = ClampedCircularPlateFE(a=a, D=D, nu=nu, n_elem=n_elem)
    u = fe.solve(q=q)
    w_center_fem = fe.center_deflection()

    # Get deflection field
    r, w = fe.deflection_field()

    # Analytic solution
    w_analytic = clamped_circular_plate_analytic(r, a, q, D, nu)

    # Calculate error
    rel_error = abs(w_center_fem - REF_VALUE) / abs(REF_VALUE)

    # Check convergence with different n_elem
    errors = []
    for ne in [8, 12, 16, 20]:
        fe_test = ClampedCircularPlateFE(a=a, D=D, nu=nu, n_elem=ne)
        u_test = fe_test.solve(q=q)
        w_center_test = fe_test.center_deflection()
        err = abs(w_center_test - REF_VALUE) / abs(REF_VALUE)
        errors.append({"n_elem": ne, "w_center": w_center_test, "rel_error": err})

    results = {
        "mission_id": "m35254",
        "round": 1,
        "params": {
            "a": a,
            "q": q,
            "D": D,
            "nu": nu,
            "n_elem": n_elem,
        },
        "ref": {
            "center_deflection_w": REF_VALUE,
            "source": "Timoshenko & Woinowsky-Krieger (1959) 'Theory of Plates and Shells', 2nd ed., clamped circular plate under uniform load - w_center = q a^4/(64 D)",
        },
        "got": {
            "center_deflection_w": w_center_fem,
        },
        "rel_error": {
            "center_deflection_w": rel_error,
        },
        "tolerance": {
            "rel_tol": REL_TOL,
            "quantity": "center_deflection_w",
        },
        "convergence": errors,
        "deflection_field": {
            "r": r.tolist(),
            "w_fem": w.tolist(),
            "w_analytic": w_analytic.tolist(),
        },
        "verdict": "PASS" if rel_error <= REL_TOL else "FAIL",
    }

    return results


def main():
    parser = argparse.ArgumentParser(description="Run TP-CLAMPED-CIRC-PLATE benchmark")
    parser.add_argument("--a", type=float, default=1.0, help="Plate radius [m]")
    parser.add_argument("--q", type=float, default=1e4, help="Uniform pressure [Pa]")
    parser.add_argument("--D", type=float, default=1e6, help="Flexural rigidity [N*m]")
    parser.add_argument("--nu", type=float, default=0.3, help="Poisson's ratio")
    parser.add_argument("--n_elem", type=int, default=20, help="Number of radial elements")
    args = parser.parse_args()

    results = run_benchmark(args.a, args.q, args.D, args.nu, args.n_elem)

    # Write results
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)

    # Write verdict
    verdict = {
        "mission_id": results["mission_id"],
        "round": 1,
        "verdict": results["verdict"],
        "ref": results["ref"],
        "got": results["got"],
        "rel_error": results["rel_error"],
        "tolerance": results["tolerance"],
        "repro_cmd": f"python benchmarks/TP-CLAMPED-CIRC-PLATE/run.py --a {args.a} --q {args.q} --D {args.D} --nu {args.nu} --n_elem {args.n_elem}",
        "artifacts": [str(RESULTS_FILE), str(VERDICT_FILE)],
        "notes": f"PASS" if results["verdict"] == "PASS" else f"FAIL: rel_error={results['rel_error']['center_deflection_w']:.2e} > {REL_TOL}",
    }

    with open(VERDICT_FILE, "w") as f:
        json.dump(verdict, f, indent=2)

    print(f"Verdict: {results['verdict']}")
    print(f"Ref: {results['ref']['center_deflection_w']}")
    print(f"Got: {results['got']['center_deflection_w']}")
    print(f"Rel Error: {results['rel_error']['center_deflection_w']:.2e}")
    print(f"Tolerance: {REL_TOL}")

    if results["verdict"] == "PASS":
        print("Benchmark PASSED.")
    else:
        print("Benchmark FAILED.")
        sys.exit(1)


if __name__ == "__main__":
    main()
