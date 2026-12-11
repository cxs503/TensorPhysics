#!/usr/bin/env python3
"""Benchmark runner for TP-VONKARMAN-CAMP.

Runs the von Karman clamped circular plate FEM and compares the centre
deflection w0/h against the Camp/Berger cubic closed-form reference at
the specified load level.

Usage
-----
    python benchmarks/TP-VONKARMAN-CAMP/run.py [--nu 0.3] [--w0_h 1.0] [--n_elem 40]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np


def _find_repo_src() -> str:
    """Locate the repository ``src`` directory by walking up from this file.

    The runner lives at ``<root>/benchmarks/TP-VONKARMAN-CAMP/run.py``; the
    importable package is at ``<root>/src/tensorphysics``.  Walking up (rather
    than hard-coding a fixed number of ``..``) keeps the repro command working
    regardless of the current working directory or the depth of the case
    folder.
    """
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        cand = os.path.join(d, "src")
        if os.path.isdir(os.path.join(cand, "tensorphysics")):
            return cand
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    raise RuntimeError(
        "cannot locate repo src/tensorphysics relative to run.py; "
        "run from a checkout of the TensorPhysics repository"
    )


# Add the source tree to the path
sys.path.insert(0, _find_repo_src())

from tensorphysics.geometric_nonlinear.von_karman_plate import (
    VonKarmanPlateExact,
    VonKarmanPlateFEM,
    plate_cubic_coefficient,
)


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""
    def default(self, obj):
        if isinstance(obj, (np.bool_, np.bool)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def compute_reference(a: float, h: float, E: float, nu: float, w0_h: float) -> dict:
    """Compute the Camp/Berger reference solution."""
    ref = VonKarmanPlateExact(a=a, h=h, E=E, nu=nu)
    c = plate_cubic_coefficient(nu)
    P_norm = w0_h + c * w0_h**3
    P = P_norm * 16 * np.pi * ref.D * h / a**2
    return {
        "w0_h": w0_h,
        "P_norm": P_norm,
        "P": P,
        "c": c,
        "D": ref.D,
    }


def run_fem(a: float, h: float, E: float, nu: float, P: float, n_elem: int) -> dict:
    """Run the FEM solver for a given load P."""
    fem = VonKarmanPlateFEM(a=a, h=h, E=E, nu=nu, n_elem=n_elem)
    result = fem.solve(P, n_steps=15, max_iter=30, tol=1e-8)
    return {
        "w0": float(result["w0"]),
        "w0_h": float(result["w0"] / h),
        "converged": bool(result["converged"]),
        "history": result["history"],
    }


def main():
    parser = argparse.ArgumentParser(description="TP-VONKARMAN-CAMP benchmark runner")
    parser.add_argument("--nu", type=float, default=0.3, help="Poisson's ratio")
    parser.add_argument("--w0_h", type=float, default=1.0, help="Target normalised deflection w0/h")
    parser.add_argument("--n_elem", type=int, default=40, help="Number of radial elements")
    parser.add_argument("--mission-id", default="m31487",
                        help="Mission id stamped into results.json / verdict.json")
    parser.add_argument("--round", type=int, default=2,
                        help="Solver-fix round number stamped into verdict.json")
    args = parser.parse_args()

    # Load case parameters
    case_path = os.path.join(os.path.dirname(__file__), "case.json")
    with open(case_path) as f:
        case = json.load(f)

    E = case["params"]["E"]
    a = case["params"]["a"]
    h = case["params"]["h"]
    nu = args.nu
    w0_h_target = args.w0_h
    n_elem = args.n_elem

    print(f"TP-VONKARMAN-CAMP benchmark")
    print(f"  E = {E:.2e} Pa")
    print(f"  a = {a:.2f} m, h = {h:.4f} m")
    print(f"  nu = {nu:.2f}, n_elem = {n_elem}")
    print(f"  Target w0/h = {w0_h_target:.2f}")

    # Compute reference
    ref = compute_reference(a, h, E, nu, w0_h_target)
    print(f"\nReference (Camp/Berger):")
    print(f"  c = {ref['c']:.4f}")
    print(f"  P_norm = {ref['P_norm']:.6f}")
    print(f"  P = {ref['P']:.2f} N")

    # Run FEM
    start_time = time.time()
    fem_result = run_fem(a, h, E, nu, ref["P"], n_elem)
    elapsed = time.time() - start_time

    print(f"\nFEM result:")
    print(f"  w0 = {fem_result['w0']:.6e} m")
    print(f"  w0/h = {fem_result['w0_h']:.6f}")
    print(f"  converged = {fem_result['converged']}")
    print(f"  elapsed = {elapsed:.2f} s")

    # Compute error
    w0_h_ref = ref["w0_h"]
    w0_h_fem = fem_result["w0_h"]
    rel_error = abs(w0_h_fem - w0_h_ref) / w0_h_ref

    print(f"\nComparison:")
    print(f"  w0/h (ref) = {w0_h_ref:.6f}")
    print(f"  w0/h (FEM) = {w0_h_fem:.6f}")
    print(f"  rel_error = {rel_error:.6f}")
    print(f"  tolerance = {case['tolerance']['rel_tol']:.4f}")
    print(f"  PASS = {rel_error <= case['tolerance']['rel_tol']}")

    # Write results.json
    results = {
        "mission_id": args.mission_id,
        "benchmark_code": "TP-VONKARMAN-CAMP",
        "params": {
            "E": E,
            "a": a,
            "h": h,
            "nu": nu,
            "w0_h_target": w0_h_target,
            "n_elem": n_elem,
        },
        "reference": {
            "c": float(ref["c"]),
            "P_norm": float(ref["P_norm"]),
            "P": float(ref["P"]),
            "w0_h": float(w0_h_ref),
        },
        "fem": {
            "w0": fem_result["w0"],
            "w0_h": fem_result["w0_h"],
            "converged": fem_result["converged"],
            "elapsed_s": elapsed,
        },
        "comparison": {
            "w0_h_ref": float(w0_h_ref),
            "w0_h_fem": float(w0_h_fem),
            "rel_error": float(rel_error),
            "tolerance": case["tolerance"]["rel_tol"],
            "pass": bool(rel_error <= case["tolerance"]["rel_tol"]),
        },
    }

    results_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)
    print(f"\nResults written to {results_path}")

    # Write verdict.json
    verdict = {
        "mission_id": args.mission_id,
        "round": args.round,
        "verdict": "PASS" if results["comparison"]["pass"] else "FAIL",
        "ref": {
            "c": float(ref["c"]),
            "P_norm": float(ref["P_norm"]),
            "w0_h": float(w0_h_ref),
        },
        "got": {
            "w0_h": fem_result["w0_h"],
            "converged": fem_result["converged"],
        },
        "rel_error": {
            "w0_h": float(rel_error),
        },
        "tolerance": {
            "rel_tol": case["tolerance"]["rel_tol"],
            "quantity": "FEM centre deflection w0/h",
        },
        "repro_cmd": f"python benchmarks/TP-VONKARMAN-CAMP/run.py --nu {nu} --w0_h {w0_h_target} --n_elem {n_elem}",
        "artifacts": ["results.json"],
        "notes": f"rel_error={rel_error:.6f} vs tolerance={case['tolerance']['rel_tol']:.4f}",
    }

    verdict_path = os.path.join(os.path.dirname(__file__), "verdict.json")
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2, cls=NumpyEncoder)
    print(f"Verdict written to {verdict_path}")

    # Exit with appropriate code
    sys.exit(0 if results["comparison"]["pass"] else 1)


if __name__ == "__main__":
    main()
