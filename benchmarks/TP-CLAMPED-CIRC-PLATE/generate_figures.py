#!/usr/bin/env python3
"""Generate figures for TP-CLAMPED-CIRC-PLATE benchmark."""

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BENCHMARK_DIR = Path(__file__).resolve().parent
RESULTS_FILE = BENCHMARK_DIR / "results.json"
FIGURES_DIR = BENCHMARK_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

def generate_deflection_plot():
    """Generate deflection profile plot."""
    with open(RESULTS_FILE, "r") as f:
        results = json.load(f)

    r = np.array(results["deflection_field"]["r"])
    w_fem = np.array(results["deflection_field"]["w_fem"])
    w_analytic = np.array(results["deflection_field"]["w_analytic"])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(r, w_fem * 1e6, 'o-', label='FEM (n_elem=20)', markersize=4)
    ax.plot(r, w_analytic * 1e6, '--', label='Analytic (Timoshenko & Woinowsky-Krieger)', linewidth=2)
    ax.set_xlabel('Radial position r [m]', fontsize=12)
    ax.set_ylabel('Deflection w [μm]', fontsize=12)
    ax.set_title('Clamped Circular Plate Deflection Profile', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, max(w_analytic) * 1.1 * 1e6)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "deflection_profile.png", dpi=150)
    plt.close(fig)
    print(f"Saved deflection_profile.png to {FIGURES_DIR}")

def generate_error_plot():
    """Generate convergence plot."""
    with open(RESULTS_FILE, "r") as f:
        results = json.load(f)

    convergence = results["convergence"]
    n_elem = [c["n_elem"] for c in convergence]
    rel_error = [c["rel_error"] for c in convergence]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.semilogy(n_elem, rel_error, 'o-', linewidth=2, markersize=8)
    ax.axhline(y=0.02, color='r', linestyle='--', label='Tolerance (2%)')
    ax.set_xlabel('Number of radial elements', fontsize=12)
    ax.set_ylabel('Relative error', fontsize=12)
    ax.set_title('Convergence: Center Deflection vs Element Count', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which='both')

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "convergence.png", dpi=150)
    plt.close(fig)
    print(f"Saved convergence.png to {FIGURES_DIR}")

if __name__ == "__main__":
    generate_deflection_plot()
    generate_error_plot()
