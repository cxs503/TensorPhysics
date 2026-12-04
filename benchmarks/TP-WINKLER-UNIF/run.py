#!/usr/bin/env python3
"""Benchmark runner for TP-WINKLER-UNIF.

Solves the Winkler foundation plate problem using finite differences
and compares the center deflection against the Navier double-Fourier
analytical solution.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorphysics.ice_sheet.winkler_plate import (
    WinklerPlateParams,
    navier_center_deflection,
    navier_deflection_field,
    solve_winkler_plate_fd,
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_FILE = BASE_DIR / "results.json"
VERDICT_FILE = BASE_DIR / "verdict.json"
FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)


def run_benchmark(
    a: float,
    b: float,
    h: float,
    E: float,
    nu: float,
    kw: float,
    q: float,
    grid: int,
    ref_value: float,
    rel_tol: float,
) -> dict:
    """Run the benchmark and return results dict."""
    params = WinklerPlateParams(a=a, b=b, h=h, E=E, nu=nu, k_w=kw, q=q)

    # 1. Analytical solution
    w_c_analytical = navier_center_deflection(params, n_terms=201)

    # 2. FD solution
    x, y, w_fd = solve_winkler_plate_fd(params, nx=grid, ny=grid)
    w_c_fd = w_fd[grid // 2, grid // 2]

    # 3. Error
    rel_error = abs(w_c_fd - ref_value) / abs(ref_value)

    # 4. Verdict
    verdict = "PASS" if rel_error <= rel_tol else "FAIL"

    # 5. Convergence ladder (51, 76, 101)
    convergence = {}
    for g in [51, 76, 101]:
        if g <= grid:
            _, _, w_conv = solve_winkler_plate_fd(params, nx=g, ny=g)
            w_c_conv = w_conv[g // 2, g // 2]
            err_conv = abs(w_c_conv - ref_value) / abs(ref_value)
            convergence[f"{g}x{g}"] = {
                "center_deflection": w_c_conv,
                "rel_error": err_conv,
            }

    results = {
        "case": "TP-WINKLER-UNIF",
        "params": {
            "a": a,
            "b": b,
            "h": h,
            "E": E,
            "nu": nu,
            "k_w": kw,
            "q": q,
            "D": params.D,
            "char_length": params.char_length,
        },
        "ref": {
            "center_deflection": ref_value,
            "source": "Navier double-Fourier series (n_terms=201)",
        },
        "got": {
            "center_deflection_fd": w_c_fd,
            "grid": f"{grid}x{grid}",
        },
        "rel_error": {
            "center_deflection": rel_error,
        },
        "tolerance": {
            "rel_tol": rel_tol,
        },
        "verdict": verdict,
        "convergence": convergence,
    }

    return results


def generate_plots(results: dict):
    """Generate deflection field plots."""
    a = results["params"]["a"]
    b = results["params"]["b"]
    h = results["params"]["h"]
    E = results["params"]["E"]
    nu = results["params"]["nu"]
    kw = results["params"]["k_w"]
    q = results["params"]["q"]
    grid = int(results["got"]["grid"].split("x")[0])

    params = WinklerPlateParams(a=a, b=b, h=h, E=E, nu=nu, k_w=kw, q=q)

    # FD field
    x_fd, y_fd, w_fd = solve_winkler_plate_fd(params, nx=grid, ny=grid)

    # Analytical field (coarse grid for speed)
    x_an, y_an, w_an = navier_deflection_field(params, nx=grid, ny=grid, n_terms=51)

    # Plot 1: Deflection field (FD)
    fig, ax = plt.subplots(figsize=(8, 6))
    cf = ax.pcolormesh(x_fd, y_fd, w_fd.T, shading="auto", cmap="viridis")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Deflection Field (FD {grid}x{grid})")
    ax.set_aspect("equal")
    plt.colorbar(cf, label="w [m]")
    fig.savefig(FIGURES_DIR / "deflection_field_fd.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Center line comparison
    fig, ax = plt.subplots(figsize=(8, 6))
    mid = grid // 2
    ax.plot(x_fd, w_fd[mid, :], "b-", label="FD", linewidth=2)
    ax.plot(x_an, w_an[mid, :], "r--", label="Navier Analytical", linewidth=2)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("Deflection w [m]")
    ax.set_title(f"Center Line Deflection (y=b/2) - Grid {grid}x{grid}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(FIGURES_DIR / "center_line_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Convergence
    conv_data = results.get("convergence", {})
    grids = []
    errors = []
    for key in sorted(conv_data.keys()):
        grids.append(int(key.split("x")[0]))
        errors.append(conv_data[key]["rel_error"])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.semilogy(grids, errors, "bo-", label="Rel. Error", linewidth=2, markersize=8)
    ax.axhline(y=results["tolerance"]["rel_tol"], color="r", linestyle="--", label=f"Tolerance ({results['tolerance']['rel_tol']})")
    ax.set_xlabel("Grid Size (N)")
    ax.set_ylabel("Relative Error")
    ax.set_title("Convergence: Center Deflection vs Grid Size")
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")
    fig.savefig(FIGURES_DIR / "convergence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="TP-WINKLER-UNIF Benchmark Runner")
    parser.add_argument("--a", type=float, default=10.0)
    parser.add_argument("--b", type=float, default=10.0)
    parser.add_argument("--h", type=float, default=1.0)
    parser.add_argument("--E", type=float, default=5e9)
    parser.add_argument("--nu", type=float, default=0.33)
    parser.add_argument("--kw", type=float, default=10055.25)
    parser.add_argument("--q", type=float, default=1e4)
    parser.add_argument("--grid", type=int, default=101)
    parser.add_argument("--ref", type=float, default=0.00086830067044)
    parser.add_argument("--tol", type=float, default=0.02)
    args = parser.parse_args()

    print(f"Running TP-WINKLER-UNIF benchmark...")
    print(f"Grid: {args.grid}x{args.grid}")
    print(f"Ref: {args.ref}")
    print(f"Tolerance: {args.tol}")

    results = run_benchmark(
        a=args.a,
        b=args.b,
        h=args.h,
        E=args.E,
        nu=args.nu,
        kw=args.kw,
        q=args.q,
        grid=args.grid,
        ref_value=args.ref,
        rel_tol=args.tol,
    )

    # Save results
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {RESULTS_FILE}")

    # Generate plots
    generate_plots(results)
    print(f"Plots saved to {FIGURES_DIR}")

    # Save verdict
    verdict = {
        "mission_id": "m30112",
        "round": 1,
        "verdict": results["verdict"],
        "ref": {
            "center_deflection": results["ref"]["center_deflection"],
            "source": results["ref"]["source"],
        },
        "got": {
            "center_deflection": results["got"]["center_deflection_fd"],
            "grid": results["got"]["grid"],
        },
        "rel_error": {
            "center_deflection": results["rel_error"]["center_deflection"],
        },
        "tolerance": results["tolerance"],
        "repro_cmd": f"python benchmarks/TP-WINKLER-UNIF/run.py --a {args.a} --b {args.b} --h {args.h} --E {args.E} --nu {args.nu} --kw {args.kw} --q {args.q} --grid {args.grid}",
        "artifacts": [
            str(RESULTS_FILE),
            str(VERDICT_FILE),
            str(FIGURES_DIR / "deflection_field_fd.png"),
            str(FIGURES_DIR / "center_line_comparison.png"),
            str(FIGURES_DIR / "convergence.png"),
        ],
        "notes": f"FD center deflection on {args.grid}x{args.grid} grid. Convergence ladder 51/76/101 computed.",
    }

    with open(VERDICT_FILE, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict saved to {VERDICT_FILE}")
    print(f"Verdict: {results['verdict']}")

    return results["verdict"]


if __name__ == "__main__":
    exit_code = 0 if main() == "PASS" else 1
    sys.exit(exit_code)
