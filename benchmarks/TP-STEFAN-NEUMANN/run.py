#!/usr/bin/env python3
"""TP-STEFAN-NEUMANN — one-click reproducible benchmark runner.

1-D transient ice growth (one-phase Stefan problem).
Numerical: enthalpy-method StefanSolver (TensorPhysics, implicit tridiagonal).
Reference: Neumann similarity closed form h(t) = 2*lambda*sqrt(alpha*t),
  lambda*erf(lambda)*exp(lambda^2) = St/sqrt(pi), St = cp*(T_melt-T_surface)/L.
  (Carslaw & Jaeger 1959; Carslaw-Jaeger standard enthalpy-method validation.)

Writes results.json (zero-hand-copy source of all numbers) and verdict.json
(PASS/FAIL against the predeclared tolerance) into this directory.

Usage (from repo root):
  python benchmarks/TP-STEFAN-NEUMANN/run.py --Ts -10 --Tm 0 --t 86400 --nx 400 --dt 1
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorphysics.ice_mechanics.thermodynamics import (
    StefanSolver,
    neumann_interface_position,
)

MISSION_ID = 30114
ROUND = 1
REL_TOL = 0.02  # predeclared in case.json tolerance.rel_tol


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--Ts", type=float, default=-10.0, help="surface temperature, degC")
    ap.add_argument("--Tm", type=float, default=0.0, help="melting temperature, degC")
    ap.add_argument("--t", type=float, default=86400.0, help="final time, s")
    ap.add_argument("--nx", type=int, default=400, help="grid cells")
    ap.add_argument("--dt", type=float, default=1.0, help="time step, s")
    ap.add_argument("--L", type=float, default=0.5, help="domain length, m")
    ap.add_argument("--out-every", type=int, default=1000,
                    help="record interface position every N steps")
    args = ap.parse_args()

    if args.Ts >= args.Tm:
        raise SystemExit("T_surface must be below T_melt for ice growth")
    if args.t <= 0 or args.nx < 10 or args.dt <= 0 or args.L <= 0:
        raise SystemExit("invalid parameters")

    n_steps = int(round(args.t / args.dt))
    if abs(n_steps * args.dt - args.t) > 1e-9:
        raise SystemExit("t must be an integer multiple of dt")

    t0 = time.time()
    solver = StefanSolver(
        L=args.L,
        nx=args.nx,
        T_surface=args.Ts,
        T_initial=args.Tm,  # water side held at T_melt (one-phase problem)
        T_melt=args.Tm,
        dt=args.dt,
    )

    # Advance, recording interface position h(t) for the convergence/trajectory plot
    t_hist, h_hist = [0.0], [0.0]
    done = 0
    while done < n_steps:
        chunk = min(args.out_every, n_steps - done)
        solver.step(chunk)
        done += chunk
        t_hist.append(solver.time)
        h_hist.append(solver.interface_position())

    wall = time.time() - t0

    h_num = solver.interface_position()
    h_ref = neumann_interface_position(args.t, args.Ts, args.Tm)
    rel_err = abs(h_num - h_ref) / abs(h_ref)
    verdict = "PASS" if rel_err <= REL_TOL else "FAIL"

    # Neumann trajectory at the same output times (for the comparison curve)
    h_ref_hist = [neumann_interface_position(t, args.Ts, args.Tm) for t in t_hist]

    results = {
        "case": "TP-STEFAN-NEUMANN",
        "mission_id": MISSION_ID,
        "round": ROUND,
        "params": {
            "T_surface_C": args.Ts,
            "T_melt_C": args.Tm,
            "t_s": args.t,
            "nx": args.nx,
            "dt_s": args.dt,
            "L_m": args.L,
            "dx_m": args.L / args.nx,
            "n_steps": n_steps,
        },
        "ref": {
            "interface_position_h_m": h_ref,
            "source": ("Neumann similarity solution h(t)=2*lambda*sqrt(alpha*t); "
                       "lambda from brentq on lambda*erf(lambda)*exp(lambda^2)=St/sqrt(pi); "
                       "Carslaw & Jaeger (1959)"),
        },
        "got": {
            "interface_position_h_m": h_num,
            "method": "StefanSolver enthalpy method (implicit, scipy solve_banded)",
        },
        "rel_error": {"interface_position_h": rel_err},
        "tolerance": {"rel_tol": REL_TOL, "quantity": "interface_position_h"},
        "verdict": verdict,
        "wall_time_s": wall,
        "history": {"t_s": t_hist, "h_num_m": h_hist, "h_ref_m": h_ref_hist},
        "final_temperature_profile": {
            "x_m": [i * solver.dx for i in range(solver.nx)],
            "T_num_C": list(solver.T),
        },
    }

    (HERE / "results.json").write_text(json.dumps(results, indent=2))

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {"interface_position_h_m": h_ref},
        "got": {"interface_position_h_m": h_num},
        "rel_error": {"interface_position_h": rel_err},
        "tolerance": {"rel_tol": REL_TOL, "quantity": "interface_position_h"},
        "repro_cmd": ("python benchmarks/TP-STEFAN-NEUMANN/run.py "
                      f"--Ts {args.Ts} --Tm {args.Tm} --t {args.t} "
                      f"--nx {args.nx} --dt {args.dt} --L {args.L}"),
        "artifacts": [
            "benchmarks/TP-STEFAN-NEUMANN/case.json",
            "benchmarks/TP-STEFAN-NEUMANN/run.py",
            "benchmarks/TP-STEFAN-NEUMANN/results.json",
            "benchmarks/TP-STEFAN-NEUMANN/verdict.json",
        ],
        "notes": (
            f"1-D one-phase Stefan ice growth, enthalpy method vs Neumann closed form. "
            f"h_num={h_num:.9f} m vs h_ref={h_ref:.9f} m, rel_err={rel_err:.4%} "
            f"(tol {REL_TOL:.0%}). nx={args.nx}, dx={args.L/args.nx:.3e} m, "
            f"dt={args.dt} s, L={args.L} m, {n_steps} steps, wall {wall:.1f} s. "
            "Reference independently recomputed via brentq (lambda=0.17508072933427865, "
            "h(86400 s)=0.10774001966199126 m) — matches case spec to machine precision. "
            "Note: StefanSolver.energy_residual() measures heat extracted through the "
            "cold Dirichlet surface (open system), not a conservation error."
        ),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))

    print(f"verdict={verdict}  h_num={h_num:.9f} m  h_ref={h_ref:.9f} m  "
          f"rel_err={rel_err:.4%} (tol {REL_TOL:.0%})  wall={wall:.1f} s")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
