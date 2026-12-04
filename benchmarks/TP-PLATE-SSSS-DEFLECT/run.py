#!/usr/bin/env python3
"""Benchmark: Simply-supported square plate centre deflection (FEM vs closed form).

Solver: tensorphysics.plate_shell.SSSSPlateFE (Bogner-Fox-Schmit bicubic Hermite, 4 DOF/node)
Reference: Navier double Fourier series (converged to 101 terms)

Usage:
    python benchmarks/TP-PLATE-SSSS-DEFLECT/run.py --a 1.0 --q 1e4 --E 2.1e11 --nu 0.3 --t 0.01 --nx 16
    python benchmarks/TP-PLATE-SSSS-DEFLECT/run.py --a 1.0 --q 1e4 --E 2.1e11 --nu 0.3 --t 0.01 --nx 8 16 32  # convergence study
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

from tensorphysics.plate_shell.plate_fe import SSSSPlateFE


def navier_reference(a: float, q: float, D: float, n_terms: int = 101) -> float:
    """Navier double Fourier series for SSSS square plate centre deflection.

    w_c = (16*q/(pi^6*D)) * sum_{m,n odd} [1/(m*n*(m^2/a^2+n^2/a^2)^2)]
    """
    w = 0.0
    for m in range(1, n_terms + 1, 2):
        for n in range(1, n_terms + 1, 2):
            w += (16.0 * q / (np.pi**6 * D)) * (
                1.0 / (m * n * (m**2 / a**2 + n**2 / a**2) ** 2)
            ) * np.sin(m * np.pi / 2.0) * np.sin(n * np.pi / 2.0)
    return float(w)


def extract_center_deflection(u: np.ndarray, nx: int, ny: int) -> float:
    """Extract centre deflection from the FEM solution.

    For even nx/ny: average of 4 centre nodes.
    For odd nx/ny: exact centre node.
    """
    nid = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)

    if nx % 2 == 1 and ny % 2 == 1:
        ci, cj = nx // 2, ny // 2
        center_node = nid[cj, ci]
        return float(u[4 * center_node + 0])  # w DOF
    else:
        ci = nx // 2
        cj = ny // 2
        nodes = [nid[cj, ci], nid[cj, ci + 1], nid[cj + 1, ci], nid[cj + 1, ci + 1]]
        w_vals = [u[4 * n + 0] for n in nodes]
        return float(np.mean(w_vals))


def run_single(a: float, t: float, E: float, nu: float, q: float,
               nx: int, ny: int, ref_w: float) -> dict:
    """Run a single mesh configuration and return results."""
    fe = SSSSPlateFE(a=a, b=a, t=t, E=E, nu=nu, nx=nx, ny=ny)
    t0 = time.time()
    u = fe.solve(q)
    elapsed = time.time() - t0

    w_c = extract_center_deflection(u, nx, ny)
    rel_error = abs(w_c - ref_w) / ref_w * 100.0
    passed = rel_error <= 2.0  # 2% tolerance

    return {
        "nx": nx,
        "ny": ny,
        "w_c_m": w_c,
        "rel_error_pct": rel_error,
        "elapsed_s": elapsed,
        "passed": passed,
        "n_dof": fe.ndof,
    }


def main():
    parser = argparse.ArgumentParser(description="SSSS plate deflection benchmark")
    parser.add_argument("--a", type=float, default=1.0, help="Plate side length [m]")
    parser.add_argument("--t", type=float, default=0.01, help="Plate thickness [m]")
    parser.add_argument("--E", type=float, default=2.1e11, help="Young's modulus [Pa]")
    parser.add_argument("--nu", type=float, default=0.3, help="Poisson's ratio")
    parser.add_argument("--q", type=float, default=1e4, help="Uniform pressure [Pa]")
    parser.add_argument("--nx", type=int, nargs="+", default=[16],
                        help="Number of elements per side (space-separated)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON path (default: stdout)")
    args = parser.parse_args()

    # Compute flexural rigidity
    D = args.E * args.t ** 3 / (12.0 * (1.0 - args.nu ** 2))

    # Compute reference (Navier series, 101 terms for high precision)
    ref_w = navier_reference(args.a, args.q, D, n_terms=101)

    print(f"=== TP-PLATE-SSSS-DEFLECT Benchmark ===")
    print(f"Plate: a={args.a} m, t={args.t} m, E={args.E:.2e} Pa, nu={args.nu}")
    print(f"Load: q={args.q} Pa")
    print(f"D = {D:.6f} Nm")
    print(f"Reference w_c (Navier, 101 terms) = {ref_w:.15f} m")
    print(f"Tolerance: 2% relative error")
    print()

    results = []
    for nx in args.nx:
        ny = nx  # square plate
        print(f"Running {nx}x{ny} mesh ...", end=" ", flush=True)
        r = run_single(args.a, args.t, args.E, args.nu, args.q, nx, ny, ref_w)
        results.append(r)
        status = "PASS" if r["passed"] else "FAIL"
        print(f"w_c = {r['w_c_m']:.12f} m, rel_err = {r['rel_error_pct']:.4f}%, "
              f"time = {r['elapsed_s']:.2f}s [{status}]")

    # Build output
    output = {
        "benchmark": "TP-PLATE-SSSS-DEFLECT",
        "params": {
            "a_m": args.a,
            "t_m": args.t,
            "E_Pa": args.E,
            "nu": args.nu,
            "q_Pa": args.q,
            "D_Nm": D,
        },
        "reference": {
            "w_c_m": ref_w,
            "source": "Navier double Fourier series (101 terms)",
            "formula": "w_c = 0.00406 * q * a^4 / D",
        },
        "tolerance": {
            "rel_tol": 0.02,
            "quantity": "centre deflection w_c",
        },
        "results": results,
        "gate_mesh": {"nx": args.nx[0], "ny": args.nx[0]},
        "gate_passed": results[0]["passed"] if results else False,
    }

    # Print summary
    print()
    print("=== Summary ===")
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"  {r['nx']}x{r['ny']}: w_c={r['w_c_m']:.12f} m, "
              f"rel_err={r['rel_error_pct']:.4f}% [{status}]")

    gate = results[0] if results else None
    if gate:
        overall = "PASS" if gate["passed"] else "FAIL"
        print(f"\nGate mesh ({gate['nx']}x{gate['ny']}): {overall}")
    else:
        print("\nNo results to report.")

    # Write output
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nResults written to {out_path}")
    else:
        print("\n--- JSON output ---")
        print(json.dumps(output, indent=2))

    return 0 if (gate and gate["passed"]) else 1


if __name__ == "__main__":
    sys.exit(main())
