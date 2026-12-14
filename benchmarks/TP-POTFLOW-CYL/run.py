#!/usr/bin/env python3
"""Benchmark TP-POTFLOW-CYL: 2-D potential flow past a circular cylinder.

Uses TensorPhysics BEM (constant-strength source panel) to compute the
velocity field and drag on a cylinder of radius a=1.0 in a uniform stream U=1.0.
Compares against the exact Milne-Thomson doublet+uniform solution.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from tensorphysics.lbm_bem_cross.bem import (
    PanelMethod2D,
    analytic_cylinder_velocity,
)
from tensorphysics.lbm_bem_cross.geometry import load_geometry


def exact_u_theta(r: float, theta: float, a: float, U: float) -> float:
    """Exact tangential velocity on cylinder surface (CCW positive)."""
    return -U * math.sin(theta) * (1.0 + a ** 2 / r ** 2)


def exact_u_r(r: float, theta: float, a: float, U: float) -> float:
    """Exact radial velocity."""
    return U * math.cos(theta) * (1.0 - a ** 2 / r ** 2)


def run_benchmark(a: float = 1.0, U: float = 1.0, R: float = 10.0,
                  n_panels: int = 128, workdir: str | None = None) -> dict:
    """Run the BEM potential-flow cylinder benchmark."""
    art_dir = Path(workdir) if workdir else Path(".")
    art_dir.mkdir(parents=True, exist_ok=True)

    # Load geometry: diameter = 2*a
    geom = load_geometry("nurbs", diameter=2.0 * a, n_vertices=n_panels)

    # Solve potential flow
    pm = PanelMethod2D(geom, u_inf=U)
    sol = pm.solve()

    # Extract surface velocities (tangential)
    # The BEM solver uses clockwise panel traversal, so u_t is positive in the
    # clockwise direction. Standard polar coordinates define u_theta positive
    # counter-clockwise. We negate to match the exact solution convention.
    theta_mid = sol.theta  # already in [0, 2pi)
    idx_top = int(np.argmin(np.abs(theta_mid - math.pi / 2)))
    u_theta_num = -float(sol.u_t[idx_top])  # negate for CCW convention

    # Far-field point: (R, 0) -> x=R, y=0
    x_ff, y_ff = R, 0.0
    u_ff, v_ff = pm.velocity_field(np.array([x_ff]), np.array([y_ff]))
    u_r_num = float(u_ff[0])  # at theta=0, u_r = u_x

    # Exact values
    u_theta_exact = exact_u_theta(a, math.pi / 2, a, U)
    u_r_exact = exact_u_r(R, 0.0, a, U)

    # Drag coefficient (d'Alembert)
    cd_num = float(pm.drag_coefficient_pressure())

    # Errors
    err_u_theta = abs(u_theta_num - u_theta_exact) / abs(u_theta_exact)
    err_u_r = abs(u_r_num - u_r_exact) / abs(u_r_exact)
    err_cd = abs(cd_num)  # exact is 0

    # Verdict
    rel_tol = 0.02
    pass_u_theta = bool(err_u_theta <= rel_tol)
    pass_u_r = bool(err_u_r <= rel_tol)
    pass_cd = bool(err_cd < 1e-3)  # d'Alembert tolerance

    verdict = "PASS" if (pass_u_theta and pass_u_r and pass_cd) else "FAIL"

    results = {
        "case": "TP-POTFLOW-CYL",
        "params": {"a": a, "U": U, "R": R, "n_panels": n_panels},
        "got": {
            "u_theta_surface": u_theta_num,
            "u_r_farfield": u_r_num,
            "cd_drag": cd_num,
        },
        "ref": {
            "u_theta_surface": u_theta_exact,
            "u_r_farfield": u_r_exact,
            "cd_drag": 0.0,
        },
        "rel_error": {
            "u_theta_surface": err_u_theta,
            "u_r_farfield": err_u_r,
            "cd_drag": err_cd,
        },
        "tolerance": {"rel_tol": rel_tol, "cd_abs_tol": 1e-3},
        "verdict": verdict,
        "checks": {
            "u_theta_surface": pass_u_theta,
            "u_r_farfield": pass_u_r,
            "cd_drag": pass_cd,
        },
        "notes": f"BEM n={n_panels}, residual={sol.residual:.2e}",
    }

    # Save results
    (art_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TP-POTFLOW-CYL benchmark")
    parser.add_argument("--U", type=float, default=1.0)
    parser.add_argument("--a", type=float, default=1.0)
    parser.add_argument("--R", type=float, default=10.0)
    parser.add_argument("--n-panels", type=int, default=128)
    parser.add_argument("--workdir", type=str, default=None)
    args = parser.parse_args()

    run_benchmark(
        a=args.a, U=args.U, R=args.R,
        n_panels=args.n_panels, workdir=args.workdir
    )
