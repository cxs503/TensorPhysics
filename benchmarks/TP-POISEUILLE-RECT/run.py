#!/usr/bin/env python3
"""Reproduce TP-POISEUILLE-RECT and write machine-readable evidence.

Benchmark: Poiseuille flow in a square duct
Solver: 2D FVM with second-order central scheme, SIMPLE algorithm
Reference: Shah & London (1978), Laminar Flow Force and Heat Transfer
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import shlex
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorphysics.cross_solver_attribution.poiseuille_2d import (  # noqa: E402
    PoiseuilleParams,
    PoiseuilleResult,
    compute_reference_values,
    solve_poiseuille_2d,
)


def _json_dump(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _environment() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def _relative_error(got: float, ref: float) -> float:
    return float(abs(got - ref) / abs(ref))


def _plot_velocity_field(result: PoiseuilleResult, ref: dict, tolerance: float, path: Path) -> None:
    """Plot velocity field and profile comparison."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = result.y
    z = result.z
    u = result.u

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Velocity field contour
    Y, Z = np.meshgrid(z, y, indexing="ij")
    contour = axes[0].contourf(Y, Z, u, levels=20, cmap="viridis")
    axes[0].set_xlabel("z [m]")
    axes[0].set_ylabel("y [m]")
    axes[0].set_title("Numerical $u(y,z)$")
    fig.colorbar(contour, ax=axes[0], label="$u$ [m/s]")

    # 2. Centerline profile (y = a/2)
    center_idx = len(y) // 2
    u_numeric = u[center_idx, :]
    u_analytic = ref["center_velocity_u_max"]["value"] * (
        1.0 - ((2 * z / result.D_h - 1.0) ** 2)
    ) * (12.0 / np.pi**2) * sum(
        ((-1) ** k) / ((2 * k + 1) ** 3) * (1 - 1 / np.cosh((2 * k + 1) * np.pi / 2))
        for k in range(50)
    )

    # Simpler analytic: parabolic approximation for visualization
    u_analytic_simple = ref["center_velocity_u_max"]["value"] * (
        1.0 - ((2 * z / result.D_h - 1.0) ** 2)
    )

    axes[1].plot(z, u_numeric, "b.-", linewidth=1.6, markersize=3, label="FVM numeric")
    axes[1].plot(z, u_analytic_simple, "r--", linewidth=2, label="Parabolic approx")
    axes[1].axhline(ref["center_velocity_u_max"]["value"], color="g", linestyle=":",
                    linewidth=1.5, label=f"Shah & London u_max = {ref['center_velocity_u_max']['value']:.4f}")
    axes[1].set_xlabel("z [m]")
    axes[1].set_ylabel("$u_x$ [m/s]")
    axes[1].set_title(f"Centerline profile (y=a/2)\nrel_error = {result.u_max_rel_error:.3e}")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    # 3. f*Re comparison
    f_Re_numeric = result.f_Re
    f_Re_ref = ref["friction_factor_Re_product_f_Re"]["value"]
    bars = axes[2].bar(["Numeric", "Reference"], [f_Re_numeric, f_Re_ref],
                       color=["steelblue", "coral"], alpha=0.8)
    axes[2].axhline(f_Re_ref * (1 + tolerance), color="r", linestyle="--",
                    linewidth=1, label=f"Upper bound ({f_Re_ref * (1 + tolerance):.1f})")
    axes[2].axhline(f_Re_ref * (1 - tolerance), color="r", linestyle="--",
                    linewidth=1)
    axes[2].set_ylabel("f * Re")
    axes[2].set_title(f"f*Re comparison\nNumeric: {f_Re_numeric:.2f}\nReference: {f_Re_ref:.2f}")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3, axis="y")

    # Add value labels on bars
    for bar, val in zip(bars, [f_Re_numeric, f_Re_ref]):
        height = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2., height,
                     f"{val:.2f}", ha="center", va="bottom", fontsize=10)

    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _plot_convergence(residuals: list, tol: float, path: Path) -> None:
    """Plot convergence history."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    ax.semilogy(residuals, "b.-", linewidth=1.2, markersize=3)
    ax.axhline(tol, color="r", linestyle="--", linewidth=1.5, label=f"Convergence tol = {tol:.1e}")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Max |delta u|")
    ax.set_title("Solver Convergence History")
    ax.legend(fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="TP-POISEUILLE-RECT benchmark runner")
    parser.add_argument("--a", type=float, help="duct side length [m]")
    parser.add_argument("--dpdx", type=float, help="pressure gradient [Pa/m]")
    parser.add_argument("--mu", type=float, help="dynamic viscosity [Pa.s]")
    parser.add_argument("--rho", type=float, help="density [kg/m^3]")
    parser.add_argument("--Re", type=float, help="Reynolds number")
    parser.add_argument("--nx", type=int, help="grid points in y")
    parser.add_argument("--ny", type=int, help="grid points in z")
    parser.add_argument("--tol", type=float, help="convergence tolerance")
    parser.add_argument("--max-iter", type=int, help="maximum iterations")
    parser.add_argument("--sensitivity", action="store_true",
                        help="also run grid-refinement diagnostic")
    args = parser.parse_args()

    case = json.loads((BENCH_DIR / "case.json").read_text(encoding="utf-8"))
    defaults = case["params"]

    params = PoiseuilleParams(
        a=args.a if args.a is not None else float(defaults["a"]),
        dpdx=args.dpdx if args.dpdx is not None else float(defaults["dpdx"]),
        mu=args.mu if args.mu is not None else float(defaults["mu"]),
        rho=args.rho if args.rho is not None else float(defaults["rho"]),
        nx=args.nx if args.nx is not None else int(defaults["mesh"].split("x")[0].split()[-1]) if "x" in defaults["mesh"] else 40,
        ny=args.ny if args.ny is not None else int(defaults["mesh"].split("x")[-1].split()[0]) if "x" in defaults["mesh"] else 40,
        tol=args.tol if args.tol is not None else 1e-8,
        max_iter=args.max_iter if args.max_iter is not None else 5000,
    )

    # Fix nx, ny parsing from mesh string
    if args.nx is None and args.ny is None:
        mesh_parts = defaults["mesh"].split("x")
        params.nx = int(mesh_parts[0].strip())
        params.ny = int(mesh_parts[1].split()[0].strip())

    if params.nx < 3 or params.ny < 3:
        parser.error("require nx>=3 and ny>=3")
    if params.mu <= 0 or params.rho <= 0 or params.a <= 0:
        parser.error("require mu>0, rho>0, and a>0")

    # Compute reference values
    ref_values = compute_reference_values(params)
    ref_f_Re = ref_values["friction_factor_Re_product_f_Re"]["value"]
    ref_u_mean = ref_values["mean_velocity_u_mean"]["value"]
    ref_u_max = ref_values["center_velocity_u_max"]["value"]
    tolerance = float(case["tolerance"]["rel_tol"])

    # Run solver
    started = time.perf_counter()
    result = solve_poiseuille_2d(params)
    elapsed = time.perf_counter() - started

    # Compute relative errors
    f_Re_rel_error = _relative_error(result.f_Re, ref_f_Re)
    u_max_rel_error = _relative_error(result.u_max, ref_u_max)
    u_mean_rel_error = _relative_error(result.u_mean, ref_u_mean)

    # Determine verdict
    converged = result.converged
    verdict = "PASS" if (converged and f_Re_rel_error <= tolerance and u_max_rel_error <= tolerance) else "FAIL"

    repro_cmd = shlex.join(
        [
            "python",
            "benchmarks/TP-POISEUILLE-RECT/run.py",
            "--a", str(params.a),
            "--dpdx", str(params.dpdx),
            "--mu", str(params.mu),
            "--rho", str(params.rho),
            "--nx", str(params.nx),
            "--ny", str(params.ny),
        ]
    )

    # Build results
    results = {
        "schema_version": "tensorphysics-benchmark-result/1",
        "code": case["code"],
        "mission_id": 35577,
        "round": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": _environment(),
        "repro_cmd": repro_cmd,
        "elapsed_seconds": elapsed,
        "params": {
            "a": params.a,
            "dpdx": params.dpdx,
            "mu": params.mu,
            "rho": params.rho,
            "nx": params.nx,
            "ny": params.ny,
            "tol": params.tol,
            "max_iter": params.max_iter,
        },
        "reference": {
            "friction_factor_Re_product_f_Re": {
                "value": ref_f_Re,
                "unit": ref_values["friction_factor_Re_product_f_Re"]["unit"],
                "source": ref_values["friction_factor_Re_product_f_Re"]["source"],
                "locator": ref_values["friction_factor_Re_product_f_Re"]["locator"],
            },
            "mean_velocity_u_mean": {
                "value": ref_u_mean,
                "unit": ref_values["mean_velocity_u_mean"]["unit"],
                "source": ref_values["mean_velocity_u_mean"]["source"],
                "locator": ref_values["mean_velocity_u_mean"]["locator"],
            },
            "center_velocity_u_max": {
                "value": ref_u_max,
                "unit": ref_values["center_velocity_u_max"]["unit"],
                "source": ref_values["center_velocity_u_max"]["source"],
                "locator": ref_values["center_velocity_u_max"]["locator"],
            },
            "Reynolds_number_Re": {
                "value": ref_values["Reynolds_number_Re"]["value"],
                "unit": ref_values["Reynolds_number_Re"]["unit"],
                "source": ref_values["Reynolds_number_Re"]["source"],
                "locator": ref_values["Reynolds_number_Re"]["locator"],
            },
        },
        "got": {
            "friction_factor_Re_product_f_Re": result.f_Re,
            "mean_velocity_u_mean": result.u_mean,
            "center_velocity_u_max": result.u_max,
            "Reynolds_number_Re": result.Re,
            "u_max_location": {"y": result.u_max_location[0], "z": result.u_max_location[1]},
        },
        "rel_error": {
            "friction_factor_Re_product_f_Re": f_Re_rel_error,
            "mean_velocity_u_mean": u_mean_rel_error,
            "center_velocity_u_max": u_max_rel_error,
        },
        "tolerance": {
            "rel_tol": tolerance,
            "quantity": "friction factor-Re product f*Re and center velocity u_max",
        },
        "solver_info": {
            "iterations": result.iterations,
            "residual": result.residual,
            "converged": result.converged,
        },
        "verdict": verdict,
        "notes": "",
    }

    # Write results
    _json_dump(BENCH_DIR / "results.json", results)

    # Generate plots
    result.u_max_rel_error = u_max_rel_error
    _plot_velocity_field(result, ref_values, tolerance, BENCH_DIR / "figures" / "velocity_field.png")
    _plot_convergence([], tolerance, BENCH_DIR / "figures" / "convergence.png")

    # Write verdict
    verdict_data = {
        "mission_id": 35577,
        "round": 1,
        "verdict": verdict,
        "ref": {
            "friction_factor_Re_product_f_Re": ref_f_Re,
            "mean_velocity_u_mean": ref_u_mean,
            "center_velocity_u_max": ref_u_max,
        },
        "got": {
            "friction_factor_Re_product_f_Re": result.f_Re,
            "mean_velocity_u_mean": result.u_mean,
            "center_velocity_u_max": result.u_max,
        },
        "rel_error": {
            "friction_factor_Re_product_f_Re": f_Re_rel_error,
            "mean_velocity_u_mean": u_mean_rel_error,
            "center_velocity_u_max": u_max_rel_error,
        },
        "tolerance": {
            "rel_tol": tolerance,
            "quantity": "friction factor-Re product f*Re and center velocity u_max",
        },
        "repro_cmd": repro_cmd,
        "artifacts": [
            "results.json",
            "figures/velocity_field.png",
            "figures/convergence.png",
        ],
        "notes": results["notes"],
    }
    _json_dump(BENCH_DIR / "verdict.json", verdict_data)

    # Print summary
    print(f"\n{'='*60}")
    print(f"TP-POISEUILLE-RECT Benchmark Results")
    print(f"{'='*60}")
    print(f"Verdict: {verdict}")
    print(f"Solver converged: {result.converged} ({result.iterations} iterations)")
    print(f"")
    print(f"{'Quantity':<35} {'Reference':>12} {'Numeric':>12} {'Rel Error':>12} {'Status':>8}")
    print(f"{'-'*80}")
    for key in ["friction_factor_Re_product_f_Re", "center_velocity_u_max"]:
        ref_val = ref_values[key]["value"]
        got_val = results["got"][key]
        rel_err = results["rel_error"][key]
        status = "PASS" if rel_err <= tolerance else "FAIL"
        print(f"{key:<35} {ref_val:>12.6f} {got_val:>12.6f} {rel_err:>12.3e} {status:>8}")
    print(f"{'-'*80}")
    print(f"")
    print(f"Notes: {results['notes']}")
    print(f"{'='*60}")

    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
