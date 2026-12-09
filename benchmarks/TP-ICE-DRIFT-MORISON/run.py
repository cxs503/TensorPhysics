#!/usr/bin/env python
"""TP-ICE-DRIFT-MORISON: steady drag on a circular cylinder, CFD vs Morison (1950).

Physical case (from the benchmark design): a circular cylinder D=1 m, L=1 m in a
uniform stream U=1 m/s, rho=1000 kg/m3.  The reference is the Morison (1950)
steady (drag) term

    F_ref = 0.5 * rho * C_d * D * L * U^2 = 500 N   (C_d = 1.0)

Solver (platform capability, reused -- not a new stove):
    tensorphysics.lbm_bem_cross.lbm.CylinderLBM
    D2Q9 regularised-BGK lattice-Boltzmann, half-way bounce-back, Zou-He inlet,
    momentum-exchange force, optional Smagorinsky sub-grid term, C kernel.

Reynolds-number resolution (see case.json solver_note and verdict.json notes):
    The spec's Re = 5.56e7 is infeasible for LBM (lattice viscosity below the
    BGK stability floor) and is inconsistent with the design C_d = 1.0 (the 2-D
    literature C_D = 1.00 anchor sits at Re ~ 1000).  run.py therefore resolves
    the flow at Re = 1000 with the proven stable configuration and maps the
    dimensionless C_D back to a physical force with the spec's rho, D, L, U.
    If the Re=1000 run diverges it falls back to Re=100 (the other proven
    configuration) and records the fallback.

One-command reproduction:
    python benchmarks/TP-ICE-DRIFT-MORISON/run.py --D 1.0 --U 1.0 --rho 1000 --Cd 1.0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from tensorphysics.lbm_bem_cross.lbm import LBMConfig, CylinderLBM  # noqa: E402

MISSION_ID = 30872
ROUND = 1

# Proven stable configurations (from tensorphysics.lbm_bem_cross.crossval.SCENARIOS)
CONFIGS = {
    1000.0: dict(re=1000.0, diameter=20, u_in=0.08, up_d=12.0, down_d=20.0,
                 half_width_d=12.0, les_cs=0.05, total_steps=9000),
    100.0: dict(re=100.0, diameter=16, u_in=0.08, up_d=12.0, down_d=20.0,
                half_width_d=12.0, les_cs=0.0, total_steps=12000),
}


def run_lbm(re: float, probe_every: int = 500) -> dict:
    """Run the cylinder LBM at the given (proven) Reynolds number."""
    p = CONFIGS[re]
    cfg = LBMConfig(re=p["re"], diameter=p["diameter"], u_in=p["u_in"],
                    up_d=p["up_d"], down_d=p["down_d"], half_width_d=p["half_width_d"],
                    les_cs=p["les_cs"], backend="auto", label=f"morison-re{re:g}")
    sim = CylinderLBM(cfg)
    t0 = time.time()
    probe = sim.run(p["total_steps"], probe_every=probe_every)
    wall = time.time() - t0
    diverged = bool(np.isnan(sim.f).any()) or bool(np.isnan(sim.rho).any())
    cds = [float(q["cd"]) for q in probe]
    cls = [float(q["cl"]) for q in probe]
    steps = [int(q["step"]) for q in probe]
    # time-averaged C_D over the last 10 probe blocks (transient excluded)
    tail = cds[-10:] if len(cds) >= 10 else cds
    cd_mean = float(np.nanmean(tail))
    cd_all = float(np.nanmean(cds))
    cd_wall, cl_wall = sim.wall_force_integral()
    return {
        "re": re,
        "diverged": diverged,
        "nx": int(cfg.nx),
        "ny": int(cfg.ny),
        "nodes": int(cfg.nx * cfg.ny),
        "tau": float(cfg.tau),
        "les_cs": float(p["les_cs"]),
        "diameter_nodes": int(p["diameter"]),
        "u_in": float(p["u_in"]),
        "total_steps": int(p["total_steps"]),
        "wall_s": round(wall, 1),
        "cd_history": cds,
        "cl_history": cls,
        "step_history": steps,
        "cd_mean_tail10": cd_mean,
        "cd_mean_all": cd_all,
        "cd_wall_integral": float(cd_wall),
        "cl_wall_integral": float(cl_wall),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--D", type=float, default=1.0, help="cylinder diameter [m]")
    ap.add_argument("--L", type=float, default=1.0, help="cylinder length [m]")
    ap.add_argument("--U", type=float, default=1.0, help="stream speed [m/s]")
    ap.add_argument("--rho", type=float, default=1000.0, help="density [kg/m3]")
    ap.add_argument("--Cd", type=float, default=1.0, help="Morison design drag coefficient [-]")
    ap.add_argument("--re", type=float, default=1000.0,
                    help="Reynolds number to resolve (proven: 1000 or 100)")
    ap.add_argument("--rel-tol", type=float, default=0.05)
    ap.add_argument("--out", type=str, default=HERE, help="output directory")
    args = ap.parse_args()

    # ---- reference: Morison (1950) steady term --------------------------------
    f_ref = 0.5 * args.rho * args.Cd * args.D * args.L * args.U ** 2

    # ---- CFD: resolve at the chosen (proven) Re, fall back on divergence ------
    re_used = args.re
    lbm = run_lbm(re_used)
    fallback = None
    if lbm["diverged"] and re_used in CONFIGS:
        fallback = re_used
        alt = 100.0 if re_used == 1000.0 else 1000.0
        re_used = alt
        lbm = run_lbm(re_used)

    # ---- map dimensionless C_D to a physical force -----------------------------
    # F = C_D * 0.5 * rho * U^2 * (D * L)   [N]
    cd = lbm["cd_mean_tail10"]
    f_cfd = cd * 0.5 * args.rho * args.U ** 2 * args.D * args.L
    rel_error = abs(f_cfd - f_ref) / abs(f_ref)
    verdict = "PASS" if (not lbm["diverged"] and rel_error <= args.rel_tol) else "FAIL"

    results = {
        "case": "TP-ICE-DRIFT-MORISON",
        "mission_id": MISSION_ID,
        "round": ROUND,
        "inputs": {
            "D_m": args.D, "L_m": args.L, "U_ms": args.U,
            "rho_kgm3": args.rho, "Cd_design": args.Cd,
            "re_requested_spec": 55600000.0,
            "re_resolved": re_used,
            "fallback_from": fallback,
        },
        "reference": {
            "quantity": "F_drag", "unit": "N", "value": f_ref,
            "model": "Morison (1950) steady term 0.5*rho*Cd*D*L*U^2",
            "Cd_design": args.Cd,
        },
        "cfd": {
            "solver": "tensorphysics.lbm_bem_cross.lbm.CylinderLBM (D2Q9 reg-BGK LBM, C kernel)",
            "re_resolved": re_used,
            "diverged": lbm["diverged"],
            "cd_mean_tail10": cd,
            "cd_mean_all": lbm["cd_mean_all"],
            "cd_wall_integral": lbm["cd_wall_integral"],
            "f_drag_N": f_cfd,
            "grid": f"{lbm['nx']}x{lbm['ny']} ({lbm['nodes']} nodes)",
            "tau": lbm["tau"],
            "les_cs": lbm["les_cs"],
            "total_steps": lbm["total_steps"],
            "wall_s": lbm["wall_s"],
        },
        "comparison": {
            "quantity": "F_drag",
            "ref_N": f_ref,
            "got_N": f_cfd,
            "rel_error": rel_error,
            "rel_tol": args.rel_tol,
            "verdict": verdict,
        },
        "history": {
            "steps": lbm["step_history"],
            "cd": lbm["cd_history"],
            "cl": lbm["cl_history"],
        },
    }

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    print(json.dumps(results["comparison"], indent=2))
    print(f"[run.py] re_resolved={re_used} diverged={lbm['diverged']} "
          f"cd_tail10={cd:.4f} F_cfd={f_cfd:.2f} N F_ref={f_ref:.2f} N "
          f"rel_err={rel_error:.4f} verdict={verdict} wall={lbm['wall_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
