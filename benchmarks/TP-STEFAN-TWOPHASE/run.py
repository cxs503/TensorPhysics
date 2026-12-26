#!/usr/bin/env python3
"""Benchmark: Two-phase 1-D Stefan freezing (unequal k, c).

Explicit enthalpy-method finite-difference solver for the two-phase
Stefan problem with unequal solid/liquid thermal properties.

Verifies the interface position X(t=86400 s) against the two-phase
Neumann similarity solution from Carslaw & Jaeger (1959) Sec. 11.2.

Writes results.json (zero-hand-copy source of all numbers) and
verdict.json (PASS/FAIL against the predeclared tolerance) into
this directory.

Usage (from repo root):
  python benchmarks/TP-STEFAN-TWOPHASE/run.py --nx 400 --t-end 86400
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

MISSION_ID = 35387
ROUND = 1
REL_TOL = 0.02  # predeclared in case.json tolerance.rel_tol


# ── Reference: two-phase Neumann similarity solution ──────────────────

def neumann_two_phase_lambda(
    T_surface: float, T_melt: float, T_far: float,
    k_s: float, k_l: float, c_s: float, c_l: float,
    rho: float, L_fusion: float,
) -> float:
    """Solve the two-phase Stefan transcendental equation for lambda_s."""
    alpha_s = k_s / (rho * c_s)
    alpha_l = k_l / (rho * c_l)
    ratio = alpha_s / alpha_l

    def eq(lam):
        if lam <= 0:
            return float("inf")
        term1 = (k_s * (T_melt - T_surface)
                 * math.exp(-lam ** 2)
                 / (math.sqrt(math.pi * alpha_s) * math.erf(lam)))
        term2 = (k_l * (T_far - T_melt)
                 * math.exp(-lam ** 2 * ratio)
                 / (math.sqrt(math.pi * alpha_l)
                    * math.erfc(lam * math.sqrt(ratio))))
        rhs = rho * L_fusion * lam * math.sqrt(alpha_s)
        return term1 - term2 - rhs

    return brentq(eq, 1e-12, 1.0)


def neumann_interface_position(t: float, lam_s: float, alpha_s: float) -> float:
    """Interface position from the Neumann similarity solution."""
    return 2.0 * lam_s * math.sqrt(alpha_s * t)


# ── Two-phase enthalpy-method solver ──────────────────────────────────

def solve_stefan_two_phase(
    L: float, nx: int,
    T_surface: float, T_melt: float, T_initial: float,
    k_s: float, k_l: float, c_s: float, c_l: float,
    rho: float, L_fusion: float,
    dt: float, t_end: float,
    out_every: int = 1000,
) -> dict:
    """Explicit enthalpy-method solver for two-phase Stefan with unequal k, c.

    Uses a cell-centered finite-difference scheme with ghost cells for
    boundary conditions (full-cell widths everywhere for CFL stability).

    Parameters
    ----------
    L, nx : domain length and number of cells
    T_surface : Dirichlet temperature at x=0 (cold wall)
    T_melt : phase change temperature
    T_initial : initial uniform temperature (liquid, superheated)
    k_s, k_l : thermal conductivities (solid, liquid)
    c_s, c_l : specific heats (solid, liquid)
    rho : density (assumed equal for both phases)
    L_fusion : latent heat of fusion
    dt : time step
    t_end : final time
    out_every : record state every N steps
    """
    dx = L / nx
    n_steps_total = int(round(t_end / dt))
    if abs(n_steps_total * dt - t_end) > 1e-9:
        raise ValueError("t_end must be an integer multiple of dt")

    def h_of_T(T):
        return np.where(
            T >= T_melt,
            rho * c_l * (T - T_melt) + rho * L_fusion,
            rho * c_s * (T - T_melt),
        )

    def T_of_h(h):
        return np.where(
            h >= rho * L_fusion,
            T_melt + (h - rho * L_fusion) / (rho * c_l),
            np.where(
                h > 0.0,
                T_melt + h / (rho * c_s),
                h / (rho * c_s) + T_melt,
            ),
        )

    def k_eff(T):
        return np.where(T >= T_melt, k_l, k_s)

    # Initialize: all liquid at T_initial
    T = np.full(nx, T_initial, dtype=np.float64)
    T[0] = T_surface
    H = h_of_T(T)

    t_hist = [0.0]
    h_hist = [0.0]

    def interface_position():
        solid_mask = T < T_melt
        if not np.any(solid_mask):
            return 0.0
        last_solid = int(np.max(np.where(solid_mask)[0]))
        if last_solid >= nx - 1:
            return L
        denom = T[last_solid + 1] - T[last_solid]
        frac = (T_melt - T[last_solid]) / denom if abs(denom) > 1e-30 else 0.5
        return (last_solid + frac) * dx

    t = 0.0
    step = 0
    while t < t_end - 1e-12:
        remaining = t_end - t
        n_chunk = min(out_every, n_steps_total - step)
        n_chunk = min(n_chunk, int(remaining / dt) + 1)

        for _ in range(n_chunk):
            k_cell = k_eff(T)

            # Ghost cells for boundary conditions:
            # Left (Dirichlet): T_ghost_left = 2*T_surface - T[0] = T_surface (since T[0]=T_surface)
            # Right (adiabatic): T_ghost_right = T[nx-1]
            T_ghost_left = T_surface
            T_ghost_right = T[-1]

            # Extend T with ghost cells for flux calculation
            T_ext = np.empty(nx + 2, dtype=np.float64)
            T_ext[0] = T_ghost_left
            T_ext[1:-1] = T
            T_ext[-1] = T_ghost_right

            # Extend k with ghost cells
            k_ext = k_eff(T_ext)

            # Interface conductivities (arithmetic average)
            k_interface = 0.5 * (k_ext[:-1] + k_ext[1:])  # length nx+1

            # Temperature gradients at interfaces
            dTdx = (T_ext[1:] - T_ext[:-1]) / dx  # length nx+1

            # Heat fluxes at interfaces (positive = +x direction)
            heat_flux = -k_interface * dTdx  # length nx+1

            # Divergence at each cell: (q_{i-1/2} - q_{i+1/2}) / dx
            # For cell i (0-indexed in original grid), the interfaces are:
            #   left: heat_flux[i]  (interface between ghost/i-1 and i)
            #   right: heat_flux[i+1]  (interface between i and i+1)
            dHdx = (heat_flux[:-1] - heat_flux[1:]) / dx  # length nx

            # Update enthalpy
            dH = dt * dHdx
            H += dH

            # Enforce boundary conditions
            H[0] = h_of_T(T_surface)  # Dirichlet: T[0] = T_surface
            # Right boundary: adiabatic, H[-1] unchanged (no flux through ghost)

            # Recover temperature from enthalpy
            T = T_of_h(H)
            T[0] = T_surface  # Re-enforce Dirichlet BC

            t += dt
            step += 1

        t_hist.append(t)
        h_hist.append(interface_position())

    return {
        "times": t_hist,
        "interface_position": h_hist,
        "T_final": T.tolist(),
        "H_final": H.tolist(),
        "dx": dx,
        "dt": dt,
        "n_steps": step,
    }


# ── Main benchmark driver ─────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--nx", type=int, default=400, help="grid cells")
    ap.add_argument("--L", type=float, default=0.4, help="domain length, m")
    ap.add_argument("--t-end", type=float, default=86400.0, help="final time, s")
    ap.add_argument("--dt", type=float, default=0.30, help="time step, s")
    ap.add_argument("--T-surface", type=float, default=-10.0, help="wall temp, degC")
    ap.add_argument("--T-melt", type=float, default=0.0, help="melting temp, degC")
    ap.add_argument("--T-far", type=float, default=5.0, help="far-field temp, degC")
    ap.add_argument("--k-s", type=float, default=2.22, help="ice conductivity, W/mK")
    ap.add_argument("--k-l", type=float, default=0.58, help="water conductivity, W/mK")
    ap.add_argument("--c-s", type=float, default=2050.0, help="ice heat capacity, J/kgK")
    ap.add_argument("--c-l", type=float, default=4218.0, help="water heat capacity, J/kgK")
    ap.add_argument("--rho", type=float, default=917.0, help="density, kg/m^3")
    ap.add_argument("--L-fusion", type=float, default=334000.0, help="latent heat, J/kg")
    ap.add_argument("--out-every", type=int, default=1000, help="record every N steps")
    args = ap.parse_args()

    if args.T_surface >= args.T_melt:
        raise SystemExit("T_surface must be below T_melt for freezing")
    if args.T_far <= args.T_melt:
        raise SystemExit("T_far must be above T_melt for superheated liquid")
    if args.t_end <= 0 or args.nx < 10 or args.dt <= 0 or args.L <= 0:
        raise SystemExit("invalid parameters")

    n_steps_total = int(round(args.t_end / args.dt))
    if abs(n_steps_total * args.dt - args.t_end) > 1e-9:
        raise SystemExit("t_end must be an integer multiple of dt")

    t0 = time.time()

    lam_s_ref = neumann_two_phase_lambda(
        args.T_surface, args.T_melt, args.T_far,
        args.k_s, args.k_l, args.c_s, args.c_l,
        args.rho, args.L_fusion,
    )
    alpha_s = args.k_s / (args.rho * args.c_s)
    h_ref = neumann_interface_position(args.t_end, lam_s_ref, alpha_s)

    result = solve_stefan_two_phase(
        L=args.L, nx=args.nx,
        T_surface=args.T_surface, T_melt=args.T_melt, T_initial=args.T_far,
        k_s=args.k_s, k_l=args.k_l, c_s=args.c_s, c_l=args.c_l,
        rho=args.rho, L_fusion=args.L_fusion,
        dt=args.dt, t_end=args.t_end, out_every=args.out_every,
    )

    wall = time.time() - t0

    h_num = result["interface_position"][-1]
    rel_err = abs(h_num - h_ref) / abs(h_ref)
    verdict = "PASS" if rel_err <= REL_TOL else "FAIL"

    h_ref_hist = [
        neumann_interface_position(t, lam_s_ref, alpha_s) for t in result["times"]
    ]

    results = {
        "case": "TP-STEFAN-TWOPHASE",
        "mission_id": MISSION_ID,
        "round": ROUND,
        "params": {
            "T_surface_C": args.T_surface,
            "T_melt_C": args.T_melt,
            "T_far_C": args.T_far,
            "t_s": args.t_end,
            "nx": args.nx,
            "L_m": args.L,
            "dx_m": args.L / args.nx,
            "dt_s": args.dt,
            "n_steps": result["n_steps"],
            "k_s_W_mK": args.k_s,
            "k_l_W_mK": args.k_l,
            "c_s_J_kgK": args.c_s,
            "c_l_J_kgK": args.c_l,
            "rho_kg_m3": args.rho,
            "L_fusion_J_kg": args.L_fusion,
            "alpha_s_m2_s": alpha_s,
            "alpha_l_m2_s": args.k_l / (args.rho * args.c_l),
        },
        "ref": {
            "lambda_s": lam_s_ref,
            "interface_position_X_m": h_ref,
            "source": (
                "Neumann (1862) similarity solution; Carslaw & Jaeger (1959) "
                "Conduction of Heat in Solids, 2nd ed., Sec. 11.2 (two-phase). "
                "lambda_s from brentq on the transcendental equation; "
                "X(t) = 2*lambda_s*sqrt(alpha_s*t)."
            ),
            "trajectory_X_m": h_ref_hist,
        },
        "got": {
            "lambda_s": lam_s_ref,
            "interface_position_X_m": h_num,
            "method": (
                f"Explicit enthalpy-method FD (nx={args.nx}, dx={args.L/args.nx:.3e} m, "
                f"dt={args.dt} s, {result['n_steps']} steps, two-phase unequal k/c, "
                "ghost-cell BCs)"
            ),
            "trajectory_X_m": result["interface_position"],
        },
        "rel_error": {"interface_position_X": rel_err},
        "tolerance": {"rel_tol": REL_TOL, "quantity": "interface_position_X"},
        "wall_time_s": wall,
        "final_temperature_profile": {
            "x_m": [i * result["dx"] for i in range(args.nx)],
            "T_C": result["T_final"],
        },
    }

    (HERE / "results.json").write_text(json.dumps(results, indent=2))

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {"interface_position_X_m": h_ref, "lambda_s": lam_s_ref},
        "got": {"interface_position_X_m": h_num},
        "rel_error": {"interface_position_X": rel_err},
        "tolerance": {"rel_tol": REL_TOL, "quantity": "interface_position_X"},
        "repro_cmd": (
            f"python benchmarks/TP-STEFAN-TWOPHASE/run.py "
            f"--nx {args.nx} --L {args.L} --t-end {args.t_end} "
            f"--dt {args.dt} --T-surface {args.T_surface} "
            f"--T-melt {args.T_melt} --T-far {args.T_far} "
            f"--k-s {args.k_s} --k-l {args.k_l} "
            f"--c-s {args.c_s} --c-l {args.c_l} "
            f"--rho {args.rho} --L-fusion {args.L_fusion}"
        ),
        "artifacts": [
            "benchmarks/TP-STEFAN-TWOPHASE/case.json",
            "benchmarks/TP-STEFAN-TWOPHASE/run.py",
            "benchmarks/TP-STEFAN-TWOPHASE/results.json",
            "benchmarks/TP-STEFAN-TWOPHASE/verdict.json",
        ],
        "notes": (
            f"Two-phase 1-D Stefan freezing, enthalpy method vs Neumann similarity. "
            f"X_num={h_num:.9f} m vs X_ref={h_ref:.9f} m, rel_err={rel_err:.4%} "
            f"(tol {REL_TOL:.0%}). nx={args.nx}, dx={args.L/args.nx:.3e} m, "
            f"dt={args.dt} s, L={args.L} m, {result['n_steps']} steps, wall {wall:.1f} s. "
            f"lambda_s={lam_s_ref:.12f}. "
            "Reference independently recomputed via brentq on the two-phase "
            "transcendental equation (Carslaw & Jaeger Sec. 11.2). "
            "Note: the explicit scheme uses ghost-cell boundary conditions "
            "(Dirichlet at left, adiabatic at right) with full-cell widths "
            "for CFL stability."
        ),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))

    print(f"verdict={verdict}  X_num={h_num:.9f} m  X_ref={h_ref:.9f} m  "
          f"rel_err={rel_err:.4%} (tol {REL_TOL:.0%})  wall={wall:.1f} s")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
