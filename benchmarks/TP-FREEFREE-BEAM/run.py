#!/usr/bin/env python3
"""Benchmark: Free-free Euler-Bernoulli beam natural frequencies.

Computes the first n_modes natural frequencies of a uniform free-free beam
using a Hermite beam element FEM generalized eigenvalue solver, and verifies
against the analytical solution from Timoshenko & Woinowsky-Krieger (1959).

Usage:
    python benchmarks/TP-FREEFREE-BEAM/run.py --L 100 --EI 2.25e10 --mp 5502 --n 4
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import eigsh

# ---------------------------------------------------------------------------
# Hermite beam element matrices (2 nodes, 2 DOFs per node: w, theta)
# ---------------------------------------------------------------------------


def beam_element_matrices(L_e: float, EI: float, rhoA: float) -> tuple:
    """Return element stiffness K_e and consistent mass M_e for a Hermite beam.

    DOF ordering: [w1, theta1, w2, theta2]
    """
    # Stiffness matrix (Euler-Bernoulli)
    K_e = EI / L_e**3 * np.array([
        [12,   6*L_e, -12,   6*L_e],
        [6*L_e, 4*L_e**2, -6*L_e, 2*L_e**2],
        [-12, -6*L_e, 12, -6*L_e],
        [6*L_e, 2*L_e**2, -6*L_e, 4*L_e**2],
    ], dtype=float)

    # Consistent mass matrix
    M_e = rhoA * L_e / 420 * np.array([
        [156,    22*L_e,  54,   -13*L_e],
        [22*L_e, 4*L_e**2, 13*L_e, -3*L_e**2],
        [54,    13*L_e,  156,   -22*L_e],
        [-13*L_e, -3*L_e**2, -22*L_e, 4*L_e**2],
    ], dtype=float)

    return K_e, M_e


# ---------------------------------------------------------------------------
# Analytical reference frequencies
# ---------------------------------------------------------------------------

FREE_FREE_BETA_L = (
    4.7300407448627040,
    7.8532046240958376,
    10.9956078380016710,
    14.1371654912574642,
)


def analytical_frequency(beta_l: float, L: float, EI: float, rhoA: float) -> float:
    """f_n = (beta_n L)^2 / (2 pi L^2) * sqrt(EI / rhoA)."""
    return beta_l**2 / (2.0 * math.pi * L**2) * math.sqrt(EI / rhoA)


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------


def run_benchmark(L: float, EI: float, rhoA: float, n_modes: int, n_elements: int = 200):
    """Run the FEM beam eigenvalue problem and compare with analytical solution."""
    L_e = L / n_elements
    dof_per_node = 2
    n_nodes = n_elements + 1
    total_dof = n_nodes * dof_per_node

    # Assemble global K and M
    K = lil_matrix((total_dof, total_dof), dtype=float)
    M = lil_matrix((total_dof, total_dof), dtype=float)

    for elem in range(n_elements):
        # Node indices
        n1 = elem
        n2 = elem + 1
        
        # DOF indices for node n: [2*n, 2*n+1]
        dofs_n1 = [2*n1, 2*n1+1]
        dofs_n2 = [2*n2, 2*n2+1]
        
        K_e, M_e = beam_element_matrices(L_e, EI, rhoA)

        # Map element DOFs to global DOFs
        global_dofs = dofs_n1 + dofs_n2
        
        for i in range(4):
            for j in range(4):
                K[global_dofs[i], global_dofs[j]] += K_e[i, j]
                M[global_dofs[i], global_dofs[j]] += M_e[i, j]

    # Free-free beam: no boundary conditions to apply (all DOFs free)

    # Solve generalized eigenvalue problem K phi = omega^2 M phi
    # We need the smallest eigenvalues (lowest frequencies)
    # For free-free beam, the first 2 modes are rigid body (omega=0).
    # We want the first 4 flexible modes.
    # Use 'SM' (smallest magnitude) with shift=0, but K is singular.
    # Use 'LM' (largest magnitude) on (K - sigma M)^{-1} M with sigma=0? No.
    # Use 'SM' with shift=1e-6 to avoid singularity, or just compute all and filter.
    # For 200 elements, total_dof=402. Computing all eigenvalues is feasible.
    
    # Let's compute the smallest 6 eigenvalues (2 rigid + 4 flexible)
    try:
        eigenvalues, eigenvectors = eigsh(K, k=min(6, total_dof-1), M=M, sigma=0.0, which='LM')
    except Exception:
        # Fallback: compute smallest magnitude
        eigenvalues, eigenvectors = eigsh(K, k=min(6, total_dof-1), M=M, which='SM')

    # omega^2 = eigenvalues
    omega2 = np.sort(eigenvalues)
    omega = np.sqrt(np.maximum(omega2, 0.0))  # Handle numerical noise
    frequencies_hz = omega / (2.0 * math.pi)

    # Sort by frequency (ascending)
    sorted_indices = np.argsort(frequencies_hz)
    frequencies_hz = frequencies_hz[sorted_indices]

    # The first 2 are rigid body modes (omega ~ 0). Skip them.
    flexible_freqs = frequencies_hz[2:2+n_modes]

    # Analytical frequencies
    analytical_freqs = [analytical_frequency(FREE_FREE_BETA_L[i], L, EI, rhoA) for i in range(n_modes)]

    # Compare
    results = {
        "n_elements": n_elements,
        "n_modes_computed": n_modes,
        "fem_frequencies_hz": [float(f) for f in flexible_freqs],
        "analytical_frequencies_hz": analytical_freqs,
        "relative_errors": [],
        "pass": True,
    }

    for i, (fem_f, ana_f) in enumerate(zip(flexible_freqs, analytical_freqs)):
        rel_err = abs(fem_f - ana_f) / abs(ana_f) if ana_f != 0 else 0.0
        results["relative_errors"].append({
            "mode": i + 1,
            "fem_hz": float(fem_f),
            "analytical_hz": float(ana_f),
            "rel_error": float(rel_err),
            "pass": bool(rel_err <= 0.02),
        })
        if rel_err > 0.02:
            results["pass"] = bool(False)

    return results


def main():
    parser = argparse.ArgumentParser(description="Free-free beam benchmark")
    parser.add_argument("--L", type=float, default=100.0, help="Beam length [m]")
    parser.add_argument("--EI", type=float, default=2.25e10, help="Bending stiffness [N m^2]")
    parser.add_argument("--mp", type=float, default=5502.0, help="Mass per length [kg/m]")
    parser.add_argument("--n", type=int, default=4, help="Number of modes")
    parser.add_argument("--elements", type=int, default=200, help="Number of beam elements")
    args = parser.parse_args()

    print(f"Running Free-Free Beam Benchmark: L={args.L} m, EI={args.EI} N m^2, mp={args.mp} kg/m, n_modes={args.n}")
    
    results = run_benchmark(args.L, args.EI, args.mp, args.n, args.elements)

    # Save results
    output_dir = Path(__file__).parent
    results_path = output_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")

    # Verdict
    verdict = {
        "mission_id": "m30116",
        "round": 1,
        "verdict": "PASS" if results["pass"] else "FAIL",
        "ref": {
            "first_mode_frequency_f1": 0.72008018664,
            "source": "Timoshenko & Woinowsky-Krieger (1959); Roark's Formulas"
        },
        "got": {
            "fem_frequencies_hz": results["fem_frequencies_hz"],
            "analytical_frequencies_hz": results["analytical_frequencies_hz"]
        },
        "rel_error": {
            mode: err["rel_error"] for mode, err in enumerate(results["relative_errors"], 1)
        },
        "tolerance": {
            "rel_tol": 0.02,
            "quantity": "first_mode_frequency_f1"
        },
        "repro_cmd": f"python benchmarks/TP-FREEFREE-BEAM/run.py --L {args.L} --EI {args.EI} --mp {args.mp} --n {args.n}",
        "artifacts": [str(results_path)],
        "notes": "FEM Hermite beam element with 200 elements. First 2 rigid body modes filtered out."
    }

    verdict_path = output_dir / "verdict.json"
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict saved to {verdict_path}")
    print(f"Verdict: {verdict['verdict']}")

    return 0 if results["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
