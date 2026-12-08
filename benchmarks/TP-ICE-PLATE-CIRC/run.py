#!/usr/bin/env python3
"""Benchmark: Simply-supported circular ice plate under uniform load.

Verifies FEM center deflection against the Navier closed-form solution
from Timoshenko & Woinowsky-Krieger (1959), Eq. (252.3).

Physics
-------
Axisymmetric Kirchhoff-Love plate bending:
    D * (1/r) * d/dr [ r * d/dr ( (1/r) * d/dr (r * dw/dr) ) ] = q

Analytical solution:
    w(r) = (q * a^4 / (64 * D)) * (1 - (r/a)^2) * (5 + nu) / (1 + nu)
    w_center = q * a^4 * (5 + nu) / (64 * D * (1 + nu))

FEM
---
Hermite cubic elements in radial direction. Each element has 2 nodes,
each with 2 DOFs: (w, dw/dr). 4x4 element stiffness matrix assembled
from the variational form with 2*pi circumferential integration factor.

Boundary conditions (simply supported):
    At r = 0: dw/dr = 0 (symmetry)
    At r = a: w = 0 (simply supported edge)
    M_r = 0 is the natural BC (no constraint needed).

Usage
-----
    python benchmarks/TP-ICE-PLATE-CIRC/run.py --a 1.0 --q 1e4 --D 1e6 --nu 0.3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

# Add source to path
SRC = Path(__file__).resolve().parent.parent.parent / "src"
sys.path.insert(0, str(SRC))

from tensorphysics.plate_shell.circular_plate_fe import (
    CircularPlateFE,
    circular_plate_analytic,
)

def _to_native(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_to_native(v) for v in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    else:
        return obj


# Paths
BENCH = Path(__file__).resolve().parent
ART = Path(__file__).resolve().parent.parent.parent / "artifacts" / "TP-ICE-PLATE-CIRC"


def run(a: float, q: float, D: float, nu: float, n_elem: int = 8) -> dict:
    """Run the benchmark and return results."""
    # Analytic solution
    r_grid = np.linspace(0.0, a, 100)
    w_analytic = circular_plate_analytic(r_grid, a, q, D, nu)
    w_center_analytic = w_analytic[0]

    # FEM solution
    fe = CircularPlateFE(a=a, D=D, nu=nu, n_elem=n_elem)
    u = fe.solve(q=q)
    w_center_fem = fe.center_deflection()

    # Compute deflection profile at FEM nodes
    r_nodes = np.array([i * a / n_elem for i in range(n_elem + 1)])
    w_fem_nodes = u[0::2]  # w DOFs are even indices

    # Relative error
    rel_error = abs(w_center_fem - w_center_analytic) / abs(w_center_analytic)

    # Mesh convergence study
    convergence = []
    for ne in [4, 8, 16, 32]:
        fe_conv = CircularPlateFE(a=a, D=D, nu=nu, n_elem=ne)
        fe_conv.solve(q=q)
        w_c = fe_conv.center_deflection()
        err = abs(w_c - w_center_analytic) / abs(w_center_analytic) * 100.0
        convergence.append({
            "n_elem": ne,
            "w_center_m": w_c,
            "rel_error_pct": err,
        })

    # Verdict
    passed = rel_error <= 0.02  # 2% tolerance

    result = {
        "a": a,
        "q": q,
        "D": D,
        "nu": nu,
        "n_elem": n_elem,
        "w_center_analytic_m": w_center_analytic,
        "w_center_fem_m": w_center_fem,
        "relative_error": rel_error,
        "relative_error_pct": rel_error * 100,
        "tolerance_rel": 0.02,
        "passed": passed,
        "convergence": convergence,
        "r_nodes": r_nodes.tolist(),
        "w_fem_nodes": w_fem_nodes.tolist(),
        "w_analytic_profile": w_analytic.tolist(),
    }

    return result


def write_verdict(result: dict, mission_id: str) -> None:
    """Write machine-readable verdict per benchmark contract."""
    verdict = {
        "mission_id": mission_id,
        "round": 1,
        "verdict": "PASS" if result["passed"] else "FAIL",
        "ref": {
            "w_center": result["w_center_analytic_m"],
            "source": "Timoshenko & Woinowsky-Krieger (1959) Theory of Plates and Shells, 2nd ed., Eq. (252.3)",
            "locator": f"w0 = q*a^4*(5+nu)/[64*D*(1+nu)] = {result['q']:.1e}*{result['a']:.1f}^4*(5+{result['nu']:.1f})/[64*{result['D']:.1e}*(1+{result['nu']:.1f})] = {result['w_center_analytic_m']:.8f} m",
        },
        "got": {
            "w_center": result["w_center_fem_m"],
            "n_elem": result["n_elem"],
        },
        "rel_error": {
            "w_center": result["relative_error"],
            "w_center_pct": result["relative_error_pct"],
        },
        "tolerance": {
            "rel_tol": 0.02,
            "quantity": "w_center",
        },
        "repro_cmd": f"python benchmarks/TP-ICE-PLATE-CIRC/run.py --a {result['a']} --q {result['q']} --D {result['D']} --nu {result['nu']}",
        "artifacts": [
            "benchmarks/TP-ICE-PLATE-CIRC/case.json",
            "benchmarks/TP-ICE-PLATE-CIRC/run.py",
            "benchmarks/TP-ICE-PLATE-CIRC/verdict.json",
            "artifacts/TP-ICE-PLATE-CIRC/results.json",
            "artifacts/TP-ICE-PLATE-CIRC/deflection_profile.png",
        ],
        "notes": _notes(result),
    }
    BENCH.mkdir(parents=True, exist_ok=True)
    with open(BENCH / "verdict.json", "w", encoding="utf-8") as fh:
        json.dump(verdict, fh, indent=2, ensure_ascii=False)


def write_results(result: dict) -> None:
    """Write full numeric results."""
    ART.mkdir(parents=True, exist_ok=True)
    with open(ART / "results.json", "w", encoding="utf-8") as fh:
        json.dump(_to_native(result), fh, indent=2, ensure_ascii=False)


def make_figure(result: dict) -> str:
    """Generate deflection profile comparison plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r_nodes = np.array(result["r_nodes"])
    w_fem = np.array(result["w_fem_nodes"])
    r_grid = np.linspace(0.0, result["a"], 100)
    w_analytic = np.array(result["w_analytic_profile"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: deflection profile
    ax = axes[0]
    ax.plot(r_grid, w_analytic, "-", color="tab:red", lw=2.0,
            label="Analytic (Timoshenko Eq. 252.3)")
    ax.plot(r_nodes, w_fem, "o", color="tab:blue", ms=6,
            label=f"FEM ({result['n_elem']} elements)")
    ax.plot(0.0, result["w_center_fem_m"], "s", color="k", ms=8, zorder=6,
            label=f"FEM center: {result['w_center_fem_m']:.6e} m")
    ax.plot(0.0, result["w_center_analytic_m"], "d", color="tab:green", ms=8, zorder=6,
            label=f"Analytic center: {result['w_center_analytic_m']:.6e} m")
    ax.set_xlabel(r"radius $r$ [m]")
    ax.set_ylabel(r"deflection $w$ [m]")
    ax.set_title("TP-ICE-PLATE-CIRC: Deflection profile")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # Right: mesh convergence
    ax = axes[1]
    conv = result["convergence"]
    ne_list = [c["n_elem"] for c in conv]
    err_list = [c["rel_error_pct"] for c in conv]
    ax.semilogy(ne_list, err_list, "o-", color="tab:purple", lw=2, ms=7)
    for i, (ne, err) in enumerate(zip(ne_list, err_list)):
        ax.annotate(f"{err:.2f}%", (ne, err), textcoords="offset points",
                    xytext=(0, 8), fontsize=9)
    ax.axhline(2.0, ls="--", color="k", lw=1.5, label="benchmark 2% gate")
    ax.axhline(15.0, ls=":", color="gray", lw=1.5, label="AC3 15% gate")
    ax.set_xlabel("number of radial elements")
    ax.set_ylabel("relative error vs analytic [%]")
    ax.set_title("FEM mesh convergence")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = ART / "deflection_profile.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def _notes(result: dict) -> str:
    """Generate human-readable notes."""
    conv_str = ", ".join(
        f"n={c['n_elem']}: {c['rel_error_pct']:.2f}%" for c in result["convergence"]
    )
    return (
        f"Reference value verified against Timoshenko & Woinowsky-Krieger (1959) "
        f"Eq. (252.3): w_center = q*a^4*(5+nu)/[64*D*(1+nu)] "
        f"= {result['q']:.1e}*{result['a']:.1f}^4*(5+{result['nu']:.1f})/"
        f"[64*{result['D']:.1e}*(1+{result['nu']:.1f})] "
        f"= {result['w_center_analytic_m']:.8f} m. "
        f"FEM with {result['n_elem']} Hermite cubic radial elements gives "
        f"w_center = {result['w_center_fem_m']:.8f} m, "
        f"rel_error = {result['relative_error_pct']:.4f}% "
        f"{'<= 2% PASS' if result['passed'] else '> 2% FAIL'}. "
        f"Mesh convergence: {conv_str}. "
        f"Key fix: stiffness matrix requires 2*pi circumferential integration "
        f"factor and correct BC (w=0 at r=a is DOF ndof-2, not ndof-1)."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", type=float, default=1.0, help="Plate radius [m]")
    ap.add_argument("--q", type=float, default=1e4, help="Uniform pressure [Pa]")
    ap.add_argument("--D", type=float, default=1e6, help="Flexural rigidity [N*m]")
    ap.add_argument("--nu", type=float, default=0.3, help="Poisson's ratio")
    ap.add_argument("--n-elem", type=int, default=8, help="Number of radial elements")
    ap.add_argument("--mission-id", default="m30847")
    args = ap.parse_args()

    result = run(args.a, args.q, args.D, args.nu, args.n_elem)
    write_verdict(result, args.mission_id)
    write_results(result)
    fig = make_figure(result)

    print("=" * 64)
    print(f"TP-ICE-PLATE-CIRC  verdict: {'PASS' if result['passed'] else 'FAIL'}")
    print("=" * 64)
    print(f"  w_center  ref={result['w_center_analytic_m']:.8f}  "
          f"got={result['w_center_fem_m']:.8f}  "
          f"rel_err={result['relative_error_pct']:.4f}%  "
          f"{'OK' if result['passed'] else 'FAIL'}")
    print(f"  tolerance: {result['tolerance_rel']:.0%}")
    conv_str = ', '.join(f'n={c["n_elem"]}: {c["rel_error_pct"]:.2f}%' for c in result['convergence'])
    print(f"  convergence: {conv_str}")
    print(f"  figure: {fig}")


if __name__ == "__main__":
    main()
