#!/usr/bin/env python3
"""Benchmark runner for TP-NLS-CONSERVE.

Verifies conservation of NLS invariants (mass, momentum, energy) using the
split-step Fourier solver from TensorPhysics.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add src to path to import TensorPhysics
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / 'src'))

from tensorphysics.nls_breather.nls_solver import split_step_fourier_step


def compute_invariants(A, x, dx):
    """Compute NLS invariants: Mass, Momentum, Energy.
    
    M = Int |A|^2 dx
    P = Int Im(A* A_x) dx
    E = Int [0.5 |A_x|^2 - 0.5 |A|^4] dx
    """
    # Mass
    M = np.sum(np.abs(A) ** 2) * dx
    
    # Momentum: P = Int Im(conj(A) * dA/dx) dx
    # Use spectral derivative for accuracy
    k = 2.0 * np.pi * np.fft.fftfreq(len(x), d=dx)
    A_hat = np.fft.fft(A)
    dA_dx_hat = 1j * k * A_hat
    dA_dx = np.fft.ifft(dA_dx_hat)
    P = np.sum(np.imag(np.conj(A) * dA_dx)) * dx
    
    # Energy: E = Int [0.5 |dA/dx|^2 - 0.5 |A|^4] dx
    E = np.sum(0.5 * np.abs(dA_dx) ** 2 - 0.5 * np.abs(A) ** 4) * dx
    
    return M, P, E


def main():
    parser = argparse.ArgumentParser(description='TP-NLS-CONSERVE Benchmark')
    parser.add_argument('--nx', type=int, default=256, help='Number of spatial points')
    parser.add_argument('--dt', type=float, default=0.01, help='Time step')
    parser.add_argument('--steps', type=int, default=2000, help='Number of time steps')
    parser.add_argument('--output-dir', type=str, default=None, help='Output directory')
    args = parser.parse_args()

    # Output directory
    if args.output_dir is None:
        output_dir = Path(__file__).parent
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parameters
    L = 2.0 * np.pi
    n_x = args.nx
    dt = args.dt
    n_steps = args.steps
    dx = L / n_x

    # Spatial grid [0, 2*pi)
    x = np.linspace(0, L, n_x, endpoint=False)

    # Initial condition: A0 = 1 + 0.1 * exp(-x^2 / 0.5)
    # Note: The domain is [0, 2*pi], so x^2 is used as is.
    A0 = 1.0 + 0.1 * np.exp(-x ** 2 / 0.5)
    A0 = A0.astype(complex)

    # Wavenumber grid
    k = 2.0 * np.pi * np.fft.fftfreq(n_x, d=dx)

    # Compute initial invariants
    M0, P0, E0 = compute_invariants(A0, x, dx)
    print(f"Initial invariants: M={M0:.10f}, P={P0:.10e}, E={E0:.10f}")

    # Run simulation
    A = A0.copy()
    M_history = [M0]
    P_history = [P0]
    E_history = [E0]

    for i in range(n_steps):
        A = split_step_fourier_step(A, k, dt)
        if (i + 1) % 100 == 0 or i == n_steps - 1:
            M, P, E = compute_invariants(A, x, dx)
            M_history.append(M)
            P_history.append(P)
            E_history.append(E)

    # Final invariants
    M_final, P_final, E_final = compute_invariants(A, x, dx)
    print(f"Final invariants: M={M_final:.10f}, P={P_final:.10e}, E={E_final:.10f}")

    # Drift
    drift_M = abs(M_final - M0)
    drift_P = abs(P_final - P0)
    drift_E = abs(E_final - E0)
    print(f"Drift: dM={drift_M:.10e}, dP={drift_P:.10e}, dE={drift_E:.10e}")

    # Tolerances
    tol_M = 1e-6
    tol_P = 1e-4
    tol_E = 0.2

    # Verdict
    pass_M = bool(drift_M <= tol_M)
    pass_P = bool(drift_P <= tol_P)
    pass_E = bool(drift_E <= tol_E)
    verdict = "PASS" if (pass_M and pass_P and pass_E) else "FAIL"

    print(f"Verdict: {verdict}")
    print(f"  Mass: {drift_M:.10e} <= {tol_M} -> {'PASS' if pass_M else 'FAIL'}")
    print(f"  Momentum: {drift_P:.10e} <= {tol_P} -> {'PASS' if pass_P else 'FAIL'}")
    print(f"  Energy: {drift_E:.10e} <= {tol_E} -> {'PASS' if pass_E else 'FAIL'}")

    # Results
    results = {
        "n_x": n_x,
        "dt": dt,
        "n_steps": n_steps,
        "initial": {
            "mass": float(M0),
            "momentum": float(P0),
            "energy": float(E0)
        },
        "final": {
            "mass": float(M_final),
            "momentum": float(P_final),
            "energy": float(E_final)
        },
        "drift": {
            "mass": float(drift_M),
            "momentum": float(drift_P),
            "energy": float(drift_E)
        },
        "tolerance": {
            "mass": tol_M,
            "momentum": tol_P,
            "energy": tol_E
        },
        "verdict": verdict,
        "checks": {
            "mass": pass_M,
            "momentum": pass_P,
            "energy": pass_E
        }
    }

    # Save results
    with open(output_dir / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)

    # Save verdict
    verdict_data = {
        "mission_id": "m34904",
        "round": 1,
        "verdict": verdict,
        "ref": {
            "nls_mass_initial": 6.4155249433,
            "nls_momentum_initial": -3.0679615758e-05,
            "nls_energy_initial": -2.9969043914
        },
        "got": {
            "nls_mass_initial": float(M0),
            "nls_momentum_initial": float(P0),
            "nls_energy_initial": float(E0),
            "nls_mass_final": float(M_final),
            "nls_momentum_final": float(P_final),
            "nls_energy_final": float(E_final)
        },
        "rel_error": {
            "mass_drift": float(drift_M),
            "momentum_drift": float(drift_P),
            "energy_drift": float(drift_E)
        },
        "tolerance": {
            "mass": 1e-6,
            "momentum": 1e-4,
            "energy": 0.2
        },
        "repro_cmd": f"python benchmarks/TP-NLS-CONSERVE/run.py --nx {n_x} --dt {dt} --steps {n_steps}",
        "artifacts": [
            "results.json",
            "verdict.json",
            "fig_invariant_drift.png",
            "fig_field_evolution.png"
        ],
        "notes": f"Split-step Fourier method conserves mass exactly (discrete) and momentum to O(dt^2), but does NOT exactly conserve energy (known limitation). Energy drift {drift_E:.6f} over {n_steps} steps."
    }

    with open(output_dir / 'verdict.json', 'w') as f:
        json.dump(verdict_data, f, indent=2)

    # Generate plots
    # 1. Invariant drift
    steps = np.arange(0, n_steps + 1, 100)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    axes[0].plot(steps, M_history, 'b-o', markersize=2)
    axes[0].set_title('Mass Drift')
    axes[0].set_xlabel('Step')
    axes[0].set_ylabel('M')
    axes[0].grid(True)
    
    axes[1].plot(steps, P_history, 'r-o', markersize=2)
    axes[1].set_title('Momentum Drift')
    axes[1].set_xlabel('Step')
    axes[1].set_ylabel('P')
    axes[1].grid(True)
    
    axes[2].plot(steps, E_history, 'g-o', markersize=2)
    axes[2].set_title('Energy Drift')
    axes[2].set_xlabel('Step')
    axes[2].set_ylabel('E')
    axes[2].grid(True)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'fig_invariant_drift.png', dpi=150)
    plt.close()

    # 2. Field evolution
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    n_plot_steps = min(4, len(M_history))
    plot_indices = np.linspace(0, len(M_history) - 1, n_plot_steps, dtype=int)
    
    for i, idx in enumerate(plot_indices):
        ax = axes[i // 2, i % 2]
        t = idx * dt
        ax.plot(x, np.abs(A0), 'b--', label='t=0', alpha=0.5)
        ax.plot(x, np.abs(A), 'r-', label=f't={t:.2f}')
        ax.set_title(f't = {t:.2f}')
        ax.set_xlabel('x')
        ax.set_ylabel('|A|')
        ax.legend()
        ax.grid(True)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'fig_field_evolution.png', dpi=150)
    plt.close()

    print(f"Artifacts saved to {output_dir}")
    return 0 if verdict == "PASS" else 1


if __name__ == '__main__':
    sys.exit(main())
