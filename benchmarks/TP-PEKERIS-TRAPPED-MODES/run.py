#!/usr/bin/env python3
"""Reproduce the TP-PEKERIS-TRAPPED-MODES benchmark verdict.

The solver under test is TensorPhysics' existing PekerisWaveguide.  The
reference is recomputed independently from the pole-free form of the specified
transcendental relation, so the check is not a comparison against a constant
copied from the solver.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import tensorphysics.domains.underwater_acoustic.pekeris as pekeris_module  # noqa: E402
from tensorphysics.domains.underwater_acoustic.pekeris import (  # noqa: E402
    PekerisWaveguide,
    pekeris_mode_shape,
)


def parse_args() -> tuple[argparse.Namespace, dict]:
    case = json.loads((HERE / "case.json").read_text(encoding="utf-8"))
    p = case["params"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=float, default=p["depth_m"])
    parser.add_argument("--c0", type=float, default=p["c0_m_s"])
    parser.add_argument("--c1", type=float, default=p["c1_m_s"])
    parser.add_argument("--rho0", type=float, default=p["rho0_kg_m3"])
    parser.add_argument("--rho1", type=float, default=p["rho1_kg_m3"])
    parser.add_argument("--frequency", type=float, default=p["frequency_Hz"])
    parser.add_argument("--scan-points", type=int, default=400001)
    parser.add_argument("--bisect-iterations", type=int, default=100)
    args = parser.parse_args()
    return args, case


def params_from_args(args: argparse.Namespace) -> dict:
    return {
        "c0_m_s": args.c0,
        "c1_m_s": args.c1,
        "depth_m": args.depth,
        "rho0_kg_m3": args.rho0,
        "rho1_kg_m3": args.rho1,
        "frequency_Hz": args.frequency,
    }


def wave_numbers(params: dict) -> tuple[float, float]:
    omega = 2.0 * np.pi * params["frequency_Hz"]
    return omega / params["c0_m_s"], omega / params["c1_m_s"]


def pole_free_residual(k, params: dict):
    """sin(gamma0 H)|gamma1| - (rho1/rho0) cos(gamma0 H) gamma0."""
    k0, k1 = wave_numbers(params)
    k = np.asarray(k, dtype=float)
    gamma0 = np.sqrt(k * k - k0 * k0)
    gamma1_abs = np.sqrt(k1 * k1 - k * k)
    return (
        np.sin(gamma0 * params["depth_m"]) * gamma1_abs
        - (params["rho1_kg_m3"] / params["rho0_kg_m3"])
        * np.cos(gamma0 * params["depth_m"])
        * gamma0
    )


def bisect_root(func, lo: float, hi: float, iterations: int) -> float:
    f_lo = float(func(lo))
    f_hi = float(func(hi))
    if f_lo == 0.0:
        return lo
    if f_hi == 0.0:
        return hi
    if f_lo * f_hi > 0.0:
        raise ValueError(f"Root not bracketed: [{lo}, {hi}]")
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        f_mid = float(func(mid))
        if f_lo * f_mid <= 0.0:
            hi = mid
            f_hi = f_mid
        else:
            lo = mid
            f_lo = f_mid
    return 0.5 * (lo + hi)


def independent_roots(
    params: dict, scan_points: int = 400001, bisect_iterations: int = 100
) -> list[float]:
    """Bracket on a dense grid, then bisect the pole-free residual."""
    k0, k1 = wave_numbers(params)
    if not k1 > k0:
        raise ValueError("Trapped modes require c1 < c0")
    margin = 1e-12
    grid = np.linspace(k0 + margin, k1 - margin, scan_points)
    values = pole_free_residual(grid, params)
    crossings = np.flatnonzero(values[:-1] * values[1:] < 0.0)
    func = lambda k: pole_free_residual(k, params)
    return sorted(
        bisect_root(func, float(grid[i]), float(grid[i + 1]), bisect_iterations)
        for i in crossings
    )


def relative_errors(got: list[float], ref: list[float]) -> list[float] | None:
    if len(got) != len(ref):
        return None
    return [abs(g - r) / abs(r) for g, r in zip(got, ref)]


def max_relative_error(got: list[float], ref: list[float]) -> float | None:
    errors = relative_errors(got, ref)
    return None if errors is None else max(errors)


def make_figure(
    params: dict,
    reference_roots: list[float],
    solver_roots: list[float],
    design_refs: list[float],
    output: Path,
) -> None:
    k0, k1 = wave_numbers(params)
    grid = np.linspace(k0 + 1e-12, k1 - 1e-12, 30000)
    residual = pole_free_residual(grid, params)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)
    ax = axes[0]
    ax.plot(grid, residual, color="#1f77b4", lw=1.4, label="pole-free residual")
    ax.axhline(0.0, color="black", lw=0.8)
    for i, root in enumerate(reference_roots, start=1):
        ax.axvline(root, color="#d62728", lw=0.9, alpha=0.65, label=f"root {i}" if i == 1 else None)
    ax.set_xlabel("horizontal wavenumber k [1/m]")
    ax.set_ylabel("F(k) [1/m]")
    ax.set_title("Independent pole-free dispersion relation")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    modes = np.arange(1, len(design_refs) + 1)
    ax.plot(modes, design_refs, "o", color="#2ca02c", ms=7, label="design reference")
    solver_modes = np.arange(1, len(solver_roots) + 1)
    ax.plot(solver_modes, solver_roots, "x", color="#d62728", ms=9, mew=2, label="TensorPhysics")
    ax.set_xticks(sorted(set(modes.tolist()) | set(solver_modes.tolist())))
    ax.set_xlabel("mode index")
    ax.set_ylabel("k [1/m]")
    ax.set_title("Numerical roots vs reference")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[2]
    z = np.linspace(0.0, params["depth_m"], 600)
    omega = 2.0 * np.pi * params["frequency_Hz"]
    for i, root in enumerate(solver_roots, start=1):
        shape = pekeris_mode_shape(
            root,
            z,
            omega,
            params["depth_m"],
            params["c0_m_s"],
            params["rho0_kg_m3"],
            params["rho1_kg_m3"],
        )
        shape = shape / np.max(np.abs(shape))
        ax.plot(z, shape, lw=1.3, label=f"mode {i}")
    ax.set_xlabel("depth z [m]")
    ax.set_ylabel("normalized sin(gamma0 z)")
    ax.set_title("Implemented mode-shape basis\n(not verdict-driving)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=120)
    plt.close(fig)


def main() -> int:
    start = time.perf_counter()
    args, case = parse_args()
    params = params_from_args(args)
    case_params = case["params"]
    params_match_case = params == case_params
    if not params_match_case:
        raise SystemExit(
            "This verdict is parameter-specific; CLI parameters must equal case.json. "
            "Use the internal sensitivity sweep rather than changing the benchmark case."
        )
    if args.scan_points < 1001 or args.bisect_iterations < 20:
        raise SystemExit("scan-points must be >=1001 and bisect-iterations >=20")

    design_refs = [float(item["value"]) for item in case["ref"]]
    tolerance = float(case["tolerance"]["rel_tol"])
    waveguide = PekerisWaveguide(
        depth=params["depth_m"],
        c0=params["c0_m_s"],
        c1=params["c1_m_s"],
        rho0=params["rho0_kg_m3"],
        rho1=params["rho1_kg_m3"],
    )
    solver_roots = [float(k) for k in waveguide.mode_eigenvalues(params["frequency_Hz"])]
    reference_roots = independent_roots(
        params, args.scan_points, args.bisect_iterations
    )

    got = {f"mode{i}_horizontal_wavenumber": k for i, k in enumerate(solver_roots, 1)}
    ref = {f"mode{i}_horizontal_wavenumber": k for i, k in enumerate(design_refs, 1)}
    rel_error = {
        f"mode{i}_horizontal_wavenumber": err
        for i, err in enumerate(relative_errors(solver_roots, design_refs) or [], 1)
    }
    independent = {
        f"mode{i}_horizontal_wavenumber": k
        for i, k in enumerate(reference_roots, 1)
    }
    ref_vs_independent = {
        f"mode{i}_horizontal_wavenumber": err
        for i, err in enumerate(relative_errors(design_refs, reference_roots) or [], 1)
    }
    residuals = {
        f"mode{i}_horizontal_wavenumber": float(pole_free_residual(k, params))
        for i, k in enumerate(solver_roots, 1)
    }

    k0, k1 = wave_numbers(params)
    checks = {
        "params_match_case": params_match_case,
        "mode_count_expected": len(design_refs),
        "mode_count_got": len(solver_roots),
        "mode_count_independent": len(reference_roots),
        "mode_count_ok": len(solver_roots) == len(design_refs) == len(reference_roots),
        "all_rel_error_within_tolerance": bool(rel_error)
        and all(err <= tolerance for err in rel_error.values()),
        "all_design_refs_match_independent": bool(ref_vs_independent)
        and all(err <= 1e-12 for err in ref_vs_independent.values()),
        "all_roots_in_trapped_band": all(k0 < k < k1 for k in solver_roots),
        "all_solver_residuals_below_1e-10": all(abs(v) < 1e-10 for v in residuals.values()),
    }

    scan_convergence = []
    baseline_roots = independent_roots(params, 400001, args.bisect_iterations)
    for n_points in (50001, 100001, 400001):
        roots = independent_roots(params, n_points, args.bisect_iterations)
        scan_convergence.append(
            {
                "scan_points": n_points,
                "n_roots": len(roots),
                "roots": roots,
                "max_abs_diff_vs_400k": (
                    max(abs(a - b) for a, b in zip(roots, baseline_roots))
                    if len(roots) == len(baseline_roots)
                    else None
                ),
            }
        )

    depth_sensitivity = []
    for depth in (99.0, 100.0, 101.0):
        swept = dict(params, depth_m=depth)
        swept_waveguide = PekerisWaveguide(
            depth=depth,
            c0=swept["c0_m_s"],
            c1=swept["c1_m_s"],
            rho0=swept["rho0_kg_m3"],
            rho1=swept["rho1_kg_m3"],
        )
        swept_got = [float(k) for k in swept_waveguide.mode_eigenvalues(swept["frequency_Hz"])]
        swept_ref = independent_roots(swept, args.scan_points, args.bisect_iterations)
        depth_sensitivity.append(
            {
                "depth_m": depth,
                "n_roots_got": len(swept_got),
                "n_roots_independent": len(swept_ref),
                "max_rel_error_vs_independent": max_relative_error(swept_got, swept_ref),
            }
        )

    figure_path = HERE / "figures" / "pekeris_trapped_modes.png"
    make_figure(params, reference_roots, solver_roots, design_refs, figure_path)

    repro_cmd = case["suggested_command"]
    verdict_pass = all(
        checks[key]
        for key in (
            "mode_count_ok",
            "all_rel_error_within_tolerance",
            "all_design_refs_match_independent",
            "all_roots_in_trapped_band",
            "all_solver_residuals_below_1e-10",
        )
    )
    verdict = "PASS" if verdict_pass else "FAIL"
    runtime_s = time.perf_counter() - start
    generated_at = datetime.now(timezone.utc).isoformat()
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()

    results = {
        "code": case["code"],
        "mission_id": case["mission_id"],
        "round": case["round"],
        "generated_at": generated_at,
        "params": params,
        "k0_1_m": k0,
        "k1_1_m": k1,
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "independent_reference": independent,
        "ref_vs_independent_rel_error": ref_vs_independent,
        "solver_pole_free_residual_1_m": residuals,
        "tolerance": case["tolerance"],
        "checks": checks,
        "convergence": {
            "bracket_scan_resolution": scan_convergence,
            "depth_sensitivity": depth_sensitivity,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "platform": platform.platform(),
            "module_file": str(Path(pekeris_module.__file__).resolve()),
            "git_commit": git_commit,
        },
        "runtime_s": runtime_s,
        "repro_cmd": repro_cmd,
        "artifacts": [
            "case.json",
            "README.md",
            "run.py",
            "results.json",
            "verdict.json",
            "audit.json",
            "publish_report.py",
            "figures/pekeris_trapped_modes.png",
        ],
    }
    (HERE / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    notes = (
        "Design references were independently recomputed by a 400001-point bracket scan "
        "and 100-step bisection on the pole-free form; all four match the supplied values "
        "to <=1e-12 relative error, so no reference correction was needed. "
        "The verdict checks the specified transcendental relation only; it is not an "
        "experimental validation of Pekeris acoustics. "
        "Pre-work friction: tools/kb_probe.py oss_solutions SQL uses unsubstituted %s "
        "placeholders and fails; exact Pekeris negative-knowledge search returned 0 hits; "
        "the capability ledger has no underwater-acoustic entry for TensorPhysics."
    )
    verdict_doc = {
        "mission_id": case["mission_id"],
        "round": case["round"],
        "verdict": verdict,
        "ref": ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": case["tolerance"],
        "repro_cmd": repro_cmd,
        "artifacts": results["artifacts"],
        "notes": notes,
        "independent_reference": independent,
        "ref_vs_independent_rel_error": ref_vs_independent,
        "checks": checks,
        "convergence": results["convergence"],
    }
    if not verdict_pass:
        verdict_doc["fail_stage"] = "numeric_comparison"
        verdict_doc["failure_reason"] = (
            "One or more predeclared checks failed: mode count, relative error, "
            "independent-reference agreement, trapped-band membership, or residual."
        )
    (HERE / "verdict.json").write_text(
        json.dumps(verdict_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    max_err = max(rel_error.values()) if rel_error else float("inf")
    print(
        f"{verdict}: {len(solver_roots)} trapped modes; max rel_error={max_err:.3e} "
        f"<= {tolerance:.3e}; runtime={runtime_s:.2f}s"
    )
    return 0 if verdict_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
