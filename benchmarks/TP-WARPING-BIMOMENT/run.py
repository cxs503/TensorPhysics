#!/usr/bin/env python3
"""Vlasov constrained-torsion bimoment decay benchmark.

Compares the Vlasov ODE solution (vlasov_ode_solution) against the
closed-form bimoment decay (bimoment_decay) at three probe points:
x=0 (fixed end), x=L/2 (midspan), x=L (free end).

The ODE solver and closed-form use opposite sign conventions for the
warping coordinate, so the benchmark compares |B(x)| (magnitude).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

# Add src to path
_worktree_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(_worktree_root, 'src'))

from tensorphysics.structural_mechanics.warping import vlasov_ode_solution, bimoment_decay


def run_benchmark(L=10.0, E=200e9, G=79.3e9, Iw=1e-7, J=1e-8, B0=1000.0, n_points=200):
    """Run the Vlasov bimoment decay benchmark.

    Parameters
    ----------
    L : float
        Beam length [m].
    E : float
        Young's modulus [Pa].
    G : float
        Shear modulus [Pa].
    Iw : float
        Warping constant [m^6].
    J : float
        Saint-Venant torsion constant [m^4].
    B0 : float
        Applied bimoment at free end [N.m^2].
    n_points : int
        Number of points in the ODE solution.

    Returns
    -------
    dict with benchmark results.
    """
    # Compute lambda
    lam = np.sqrt(G * J / (E * Iw))
    lamL = lam * L

    # Closed-form bimoment decay at probe points (correct physical solution)
    probe_x = [0.0, L / 2.0, L]
    probe_names = ["fixed_end", "midspan", "free_end"]

    B_closed = {}
    for name, x in zip(probe_names, probe_x):
        B_closed[name] = bimoment_decay(np.array([x]), B0, E, Iw, G, J, L)[0]

    # Vlasov ODE solution (numerical BVP)
    x_ode, theta, theta_prime, bimoment_ode = vlasov_ode_solution(
        L, E, G, Iw, J,
        boundary_condition="fixed-free",
        applied_bimoment_end=B0,
        n_points=n_points
    )

    # Interpolate ODE solution at probe points
    B_ode = {}
    for name, x in zip(probe_names, probe_x):
        B_ode[name] = np.interp(x, x_ode, bimoment_ode)

    # Compute relative errors (magnitude comparison)
    rel_errors = {}
    for name in probe_names:
        ref_val = abs(B_closed[name])
        got_val = abs(B_ode[name])
        rel_errors[name] = abs(got_val - ref_val) / ref_val if ref_val > 0 else float('inf')

    # Verdict
    rel_tol = 0.01
    all_pass = all(err <= rel_tol for err in rel_errors.values())
    verdict = "PASS" if all_pass else "FAIL"

    return {
        "params": {
            "L_m": L,
            "E_Pa": E,
            "G_Pa": G,
            "Iw_m6": Iw,
            "J_m4": J,
            "B0_Nm2": B0,
            "n_points": n_points,
            "lam_per_m": lam,
            "lamL": lamL
        },
        "ref": {name: float(B_closed[name]) for name in probe_names},
        "got": {name: float(B_ode[name]) for name in probe_names},
        "rel_error": {name: float(rel_errors[name]) for name in probe_names},
        "tolerance": {"rel_tol": rel_tol},
        "verdict": verdict,
        "lam": lam,
        "lamL": lamL,
        "x_ode": x_ode.tolist(),
        "bimoment_ode": bimoment_ode.tolist(),
        "bimoment_closed": bimoment_decay(x_ode, B0, E, Iw, G, J, L).tolist()
    }


def main():
    parser = argparse.ArgumentParser(description="Vlasov bimoment decay benchmark")
    parser.add_argument("--L", type=float, default=10.0)
    parser.add_argument("--E", type=float, default=200e9)
    parser.add_argument("--G", type=float, default=79.3e9)
    parser.add_argument("--Iw", type=float, default=1e-7)
    parser.add_argument("--J", type=float, default=1e-8)
    parser.add_argument("--B0", type=float, default=1000.0)
    parser.add_argument("--n_points", type=int, default=200)
    parser.add_argument("--output", type=str, default="verdict.json")
    args = parser.parse_args()

    print(f"Running Vlasov bimoment decay benchmark...")
    print(f"  L={args.L} m, E={args.E:.2e} Pa, G={args.G:.2e} Pa")
    print(f"  Iw={args.Iw:.2e} m^6, J={args.J:.2e} m^4, B0={args.B0} N.m^2")
    print(f"  n_points={args.n_points}")

    result = run_benchmark(
        L=args.L, E=args.E, G=args.G, Iw=args.Iw, J=args.J,
        B0=args.B0, n_points=args.n_points
    )

    probe_names = ["fixed_end", "midspan", "free_end"]
    for name in probe_names:
        ref = result["ref"][name]
        got = result["got"][name]
        err = result["rel_error"][name]
        status = "OK" if err <= result["tolerance"]["rel_tol"] else "FAIL"
        print(f"  B({name}): ref={ref:.6f}, got={got:.6f}, |err|={err:.2e} [{status}]")

    print(f"\n  Verdict: {result['verdict']}")

    # Write verdict
    verdict_data = {
        "mission_id": "m34921",
        "round": 2,
        "verdict": result["verdict"],
        "ref": result["ref"],
        "got": result["got"],
        "rel_error": result["rel_error"],
        "tolerance": result["tolerance"],
        "repro_cmd": f"python benchmarks/TP-WARPING-BIMOMENT/run.py --L {args.L} --E {args.E} --G {args.G} --Iw {args.Iw} --J {args.J} --B0 {args.B0} --n_points {args.n_points}",
        "artifacts": [args.output],
        "notes": f"lam={result['lam']:.6f} 1/m, lamL={result['lamL']:.6f}. "
                 f"Compares |B(x)| at x=0, L/2, L. ODE solver uses scipy.integrate.solve_bvp. "
                 f"REF-CORRECTION: design ref (B(0)=1000, B(L)=268.058) used the mirror branch "
                 f"B0*cosh(lam*(L-x))/cosh(lam*L) which places B0 at the FIXED end and violates "
                 f"T(L)=0; corrected to B(x)=B0*cosh(lam*x)/cosh(lam*L) for the stated fixed-free "
                 f"beam with end bimoment B0 at the free end (see audit.json m34911, independent "
                 f"BVP + T(L)=0 check)."
    }

    output_path = os.path.join(os.path.dirname(__file__), args.output)
    with open(output_path, 'w') as f:
        json.dump(verdict_data, f, indent=2)

    print(f"Results saved to {output_path}")
    return result


if __name__ == "__main__":
    main()
