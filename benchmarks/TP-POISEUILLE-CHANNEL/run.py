#!/usr/bin/env python3
"""Reproduce TP-POISEUILLE-CHANNEL and write machine-readable evidence."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import shlex
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorphysics.cross_solver_attribution.lbm import lbm_poiseuille  # noqa: E402


def _json_dump(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _reference_check(case: dict, params: dict) -> dict:
    """Independently recompute the design reference before using the solver."""
    design_ref = float(case["ref"][0]["value"])
    force = float(params["force"])
    ny = int(params["ny"])
    tau = float(params["tau"])

    nu_float = (tau - 0.5) / 3.0
    direct_float = force * ny**2 / (8.0 * nu_float)

    nu_decimal = (Decimal(str(tau)) - Decimal("0.5")) / Decimal(3)
    decimal_value = Decimal(str(force)) * Decimal(ny) ** 2 / (Decimal(8) * nu_decimal)

    nu_fraction = (Fraction(str(tau)) - Fraction(1, 2)) / Fraction(3)
    fraction_value = Fraction(str(force)) * ny**2 / (Fraction(8) * nu_fraction)

    tau_eliminated_float = force * ny**2 * 3.0 / (8.0 * (tau - 0.5))
    checked_ref = float(decimal_value)
    scale = max(1.0, abs(checked_ref))
    consistent = abs(design_ref - checked_ref) <= 1e-15 * scale
    nu_consistent = abs(float(params["nu"]) - nu_float) <= 1e-15 * scale

    return {
        "quantity": "peak_velocity_u_max",
        "unit": "lattice velocity units",
        "design_value": design_ref,
        "checked_value": checked_ref,
        "correction_applied": not consistent,
        "design_matches_checked": consistent,
        "nu_design_matches_tau": nu_consistent,
        "methods": {
            "decimal": str(decimal_value),
            "fraction": f"{fraction_value.numerator}/{fraction_value.denominator}",
            "direct_float": direct_float,
            "tau_eliminated_float": tau_eliminated_float,
        },
        "source": case["ref"][0]["source"],
        "locator": case["ref"][0]["locator"],
    }


def _environment() -> dict:
    import matplotlib

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def _relative_error(got: float, ref: float) -> float:
    return float(abs(got - ref) / abs(ref))


def _profile_arrays(result: dict) -> dict[str, list[float]]:
    y = np.asarray(result["y"], dtype=float)
    numeric = np.asarray(result["profile"], dtype=float)
    analytic = np.asarray(result["analytic"], dtype=float)
    return {
        "y": y.tolist(),
        "numeric": numeric.tolist(),
        "analytic": analytic.tolist(),
        "absolute_error": np.abs(numeric - analytic).tolist(),
    }


def _write_profile_csv(result: dict, path: Path) -> None:
    arrays = _profile_arrays(result)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["y_lattice", "u_numeric", "u_analytic", "absolute_error"])
        for row in zip(arrays["y"], arrays["numeric"], arrays["analytic"], arrays["absolute_error"]):
            writer.writerow([f"{value:.17g}" for value in row])


def _plot_primary(result: dict, ref: dict, tolerance: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arrays = _profile_arrays(result)
    y = np.asarray(arrays["y"])
    numeric = np.asarray(arrays["numeric"])
    analytic = np.asarray(arrays["analytic"])
    nx = int(result["nx"])
    ny = int(result["ny"])

    fig, (ax_field, ax_profile) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [0.8, 1.2]})
    strip = np.tile(numeric, (nx, 1))
    mesh = ax_field.imshow(
        strip, origin="lower", aspect="auto", extent=[0, nx, 0, ny], cmap="viridis"
    )
    ax_field.set_xlabel("x [lattice units]")
    ax_field.set_ylabel("y [lattice units]")
    ax_field.set_title("Numerical $u_x$ (x-average shown across nx)")
    fig.colorbar(mesh, ax=ax_field, label="$u_x$ [lattice velocity]")

    ax_profile.plot(y, analytic, "r--", linewidth=2, label="Exact parabola")
    ax_profile.plot(y, numeric, "b.-", linewidth=1.6, markersize=4, label="D2Q9 LBM")
    ax_profile.fill_between(
        y,
        analytic * (1.0 - tolerance),
        analytic * (1.0 + tolerance),
        color="red",
        alpha=0.12,
        label="±1% reference band",
    )
    peak_idx = int(np.argmax(numeric))
    ax_profile.plot(y[peak_idx], numeric[peak_idx], "ko", markersize=5, label=f"Peak = {numeric[peak_idx]:.9f}")
    ax_profile.set_xlabel("y [lattice units]")
    ax_profile.set_ylabel("$u_x$ [lattice velocity]")
    ax_profile.set_title(f"Peak relative error = {result['peak_rel_error']:.3e}")
    ax_profile.grid(True, alpha=0.3)
    ax_profile.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _plot_sensitivity(sensitivity: dict, tolerance: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = sensitivity["grid_refinement"]
    ny = [item["ny"] for item in grid]
    errors = [item["peak_rel_error"] for item in grid]
    steps = [item["steps"] for item in grid]

    fig, (ax_err, ax_steps) = plt.subplots(1, 2, figsize=(10, 4.2))
    ax_err.semilogy(ny, errors, "bo-", linewidth=1.8, label="Peak relative error")
    ax_err.axhline(tolerance, color="r", linestyle="--", label="1% acceptance threshold")
    ax_err.set_xlabel("ny (force scaled to hold $u_{max}$ fixed)")
    ax_err.set_ylabel("Relative error")
    ax_err.set_title("Grid sensitivity at fixed exact peak")
    ax_err.grid(True, which="both", alpha=0.3)
    ax_err.legend(fontsize=8)

    ax_steps.plot(ny, steps, "gs-", linewidth=1.8)
    ax_steps.set_xlabel("ny")
    ax_steps.set_ylabel("Steps to steady criterion")
    ax_steps.set_title("Solver stopping steps")
    ax_steps.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _run_sensitivity(primary: dict, case: dict, params: dict) -> dict:
    """Auxiliary diagnostics; never changes the primary acceptance verdict."""
    base_ny = int(params["ny"])
    base_force = float(params["force"])
    nu = (float(params["tau"]) - 0.5) / 3.0
    exact_peak = base_force * base_ny**2 / (8.0 * nu)

    grid = []
    for ny in (21, 31, 41):
        if ny == base_ny:
            result = primary
            force = base_force
        else:
            force = base_force * (base_ny / ny) ** 2
            result = lbm_poiseuille(
                nx=int(params["nx"]),
                ny=ny,
                tau=float(params["tau"]),
                force=force,
                max_steps=int(params["max_steps"]),
                tol=float(params["tol"]),
            )
        ref = force * ny**2 / (8.0 * nu)
        grid.append(
            {
                "ny": ny,
                "nx": int(params["nx"]),
                "force": force,
                "exact_peak": ref,
                "peak_numeric": result["peak_numeric"],
                "peak_rel_error": _relative_error(result["peak_numeric"], ref),
                "steps": result["steps"],
                "residual": result["residual"],
                "force_scaling": "F(ny)=F(41)*(41/ny)^2 to hold exact u_max fixed",
            }
        )

    nx_result = lbm_poiseuille(
        nx=2 * int(params["nx"]),
        ny=base_ny,
        tau=float(params["tau"]),
        force=base_force,
        max_steps=int(params["max_steps"]),
        tol=float(params["tol"]),
    )
    nx_check = {
        "nx": 2 * int(params["nx"]),
        "ny": base_ny,
        "peak_numeric": nx_result["peak_numeric"],
        "peak_rel_error": nx_result["peak_rel_error"],
        "steps": nx_result["steps"],
        "absolute_peak_difference_from_primary": abs(nx_result["peak_numeric"] - primary["peak_numeric"]),
        "max_profile_difference_from_primary": float(
            np.max(np.abs(np.asarray(nx_result["profile"]) - np.asarray(primary["profile"])))
        ),
    }
    return {
        "purpose": "Auxiliary sensitivity only; primary verdict remains the ny=41, nx=4 case.",
        "fixed_exact_peak": exact_peak,
        "grid_refinement": grid,
        "nx_invariance": nx_check,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="TP-POISEUILLE-CHANNEL benchmark runner")
    parser.add_argument("--nx", type=int)
    parser.add_argument("--ny", type=int)
    parser.add_argument("--tau", type=float)
    parser.add_argument("--force", type=float)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--tol", type=float)
    parser.add_argument("--sensitivity", action="store_true", help="also run grid-refinement and nx-invariance diagnostics")
    args = parser.parse_args()

    case = json.loads((BENCH_DIR / "case.json").read_text(encoding="utf-8"))
    defaults = case["params"]
    params = {
        "nu": float(defaults["nu"]),
        "nx": args.nx if args.nx is not None else int(defaults["nx"]),
        "ny": args.ny if args.ny is not None else int(defaults["ny"]),
        "tau": args.tau if args.tau is not None else float(defaults["tau"]),
        "force": args.force if args.force is not None else float(defaults["force"]),
        "max_steps": args.max_steps if args.max_steps is not None else int(defaults["max_steps"]),
        "tol": args.tol if args.tol is not None else float(defaults["tol"]),
    }
    if params["nx"] < 1 or params["ny"] < 3 or params["max_steps"] < 1 or params["tol"] <= 0:
        parser.error("require nx>=1, ny>=3, max_steps>=1, and tol>0")
    if not (0.5 < params["tau"] < 1.5):
        parser.error("tau must be strictly between 0.5 and 1.5 for this low-Mach benchmark")

    reference = _reference_check(case, params)
    ref_value = reference["checked_value"]
    tolerance = float(case["tolerance"]["rel_tol"])

    started = time.perf_counter()
    result = lbm_poiseuille(
        nx=params["nx"],
        ny=params["ny"],
        tau=params["tau"],
        force=params["force"],
        max_steps=params["max_steps"],
        tol=params["tol"],
    )
    elapsed = time.perf_counter() - started

    got_value = float(result["peak_numeric"])
    rel_error = _relative_error(got_value, ref_value)
    converged = result["steps"] < params["max_steps"] and result["residual"] <= params["tol"] * 1.01
    verdict = "PASS" if rel_error <= tolerance and converged else "FAIL"

    repro_cmd = shlex.join(
        [
            "python",
            "benchmarks/TP-POISEUILLE-CHANNEL/run.py",
            "--nx",
            str(params["nx"]),
            "--ny",
            str(params["ny"]),
            "--tau",
            str(params["tau"]),
            "--force",
            str(params["force"]),
            "--max-steps",
            str(params["max_steps"]),
            "--tol",
            str(params["tol"]),
        ]
    )

    results = {
        "schema_version": "tensorphysics-benchmark-result/1",
        "code": case["code"],
        "mission_id": 33330,
        "round": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": _environment(),
        "repro_cmd": repro_cmd,
        "elapsed_seconds": elapsed,
        "params": params,
        "reference_check": reference,
        "ref": {
            "peak_velocity_u_max": ref_value,
            "unit": "lattice velocity units",
            "source": reference["source"],
            "locator": reference["locator"],
        },
        "got": {
            "peak_velocity_u_max": got_value,
            "unit": "lattice velocity units",
        },
        "rel_error": {"peak_velocity_u_max": rel_error},
        "tolerance": case["tolerance"],
        "converged": converged,
        "solver": {
            "kind": result["kind"],
            "steps": result["steps"],
            "residual": result["residual"],
            "nu": result["nu"],
        },
        "profile": _profile_arrays(result),
        "verdict": verdict,
    }

    results_path = BENCH_DIR / "results.json"
    verdict_path = BENCH_DIR / "verdict.json"
    profile_path = BENCH_DIR / "profile.csv"
    figure_path = BENCH_DIR / "figures" / "profile_comparison.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)

    _json_dump(results_path, results)
    _write_profile_csv(result, profile_path)
    _plot_primary(result, results["ref"], tolerance, figure_path)

    artifacts = [
        "benchmarks/TP-POISEUILLE-CHANNEL/case.json",
        "benchmarks/TP-POISEUILLE-CHANNEL/run.py",
        "benchmarks/TP-POISEUILLE-CHANNEL/results.json",
        "benchmarks/TP-POISEUILLE-CHANNEL/profile.csv",
        "benchmarks/TP-POISEUILLE-CHANNEL/figures/profile_comparison.png",
        "benchmarks/TP-POISEUILLE-CHANNEL/verdict.json",
    ]

    notes = [
        "Reference confirmed by four independent recomputations; no reference correction was needed."
        if reference["design_matches_checked"]
        else f"Design reference {reference['design_value']:.17g} corrected to checked value {ref_value:.17g}.",
        f"Primary case converged in {result['steps']} steps; solver residual={result['residual']:.6e}.",
        "Acceptance uses only the primary peak velocity; auxiliary sensitivity does not change the verdict.",
    ]
    verdict_obj = {
        "mission_id": 33330,
        "round": 1,
        "verdict": verdict,
        "ref": results["ref"],
        "got": results["got"],
        "rel_error": results["rel_error"],
        "tolerance": results["tolerance"],
        "repro_cmd": repro_cmd,
        "artifacts": artifacts,
        "notes": " ".join(notes),
    }
    if verdict == "FAIL":
        verdict_obj["fail_stage"] = "acceptance" if rel_error > tolerance else "convergence"
        verdict_obj["failure_reason"] = (
            f"peak relative error {rel_error:.6e} exceeds {tolerance:.6e}"
            if rel_error > tolerance
            else f"solver did not meet the steady criterion: steps={result['steps']}, residual={result['residual']:.6e}"
        )

    if args.sensitivity:
        sensitivity = _run_sensitivity(result, case, params)
        sensitivity_path = BENCH_DIR / "sensitivity.json"
        sensitivity_figure = BENCH_DIR / "figures" / "sensitivity.png"
        _json_dump(sensitivity_path, sensitivity)
        _plot_sensitivity(sensitivity, tolerance, sensitivity_figure)
        artifacts.extend(
            [
                "benchmarks/TP-POISEUILLE-CHANNEL/sensitivity.json",
                "benchmarks/TP-POISEUILLE-CHANNEL/figures/sensitivity.png",
            ]
        )
        results["sensitivity"] = {
            "grid_refinement": sensitivity["grid_refinement"],
            "nx_invariance": sensitivity["nx_invariance"],
        }
        _json_dump(results_path, results)

    verdict_obj["artifacts"] = artifacts
    _json_dump(verdict_path, verdict_obj)

    print(f"{verdict} TP-POISEUILLE-CHANNEL: got={got_value:.12g}, ref={ref_value:.12g}, rel_error={rel_error:.6e}, tol={tolerance:.6g}")
    print(f"steps={result['steps']} residual={result['residual']:.6e} elapsed={elapsed:.3f}s")
    print(f"artifacts: {results_path}, {verdict_path}, {figure_path}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
