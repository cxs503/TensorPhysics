#!/usr/bin/env python3
"""Generate the report figures + results JSON for HARD-R1-dsv4 (fast version).

Figures (artifacts/agentbench/TP-NATCONV-DEVAHLDAVIS/dsv4/):
  * fig1_temperature_field.png  -- steady-state T field (corrected physics, Ra=1e4)
  * fig2_nu_vs_ra.png           -- mean Nu vs Ra: solver (baseline & corrected) vs de Vahl Davis
  * fig3_velocity_field.png     -- steady-state velocity magnitude (corrected physics, Ra=1e4)

Results (results.json) are written from the actual run output (no hand-typed
numbers in the report).  The Ra ladder uses a 32x32 grid (fast); the main
Ra=1e4 case uses 64x64.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT / "benchmarks" / "TP-NATCONV-DEVAHLDAVIS" / "hard_dsv4"))

from diag_physics import FixedCavity, _auto_dt  # noqa: E402
from diag_proj import StdProjectCavity  # noqa: E402

OUT = _REPO_ROOT / "artifacts" / "agentbench" / "TP-NATCONV-DEVAHLDAVIS" / "dsv4"
OUT.mkdir(parents=True, exist_ok=True)

DEVAHLDAVIS_REF = {1e3: 1.118, 1e4: 2.243, 1e5: 4.519, 1e6: 8.800}


def run_steady(solver, t_final: float = 0.3) -> dict:
    dt = _auto_dt(solver.h, solver.Pr)
    t = 0.0
    while t < t_final:
        solver.step(dt)
        t += dt
    return {"nu": solver.nusselt(), "max_velocity": solver.max_velocity(),
            "T": solver.T.copy(), "u": solver.u.copy(), "v": solver.v.copy()}


def main() -> None:
    results = {}

    # ---- baseline (unmodified physics) at 64x64, Ra=1e4 ---------------------
    s0 = FixedCavity(64, 64, 1e4, 0.71, fix_nu=False, fix_buoy=False, fix_tv=False)
    r0 = run_steady(s0, t_final=0.3)
    results["baseline_1e4"] = {
        "nu": r0["nu"], "ref": DEVAHLDAVIS_REF[1e4],
        "rel_error": abs(r0["nu"] - DEVAHLDAVIS_REF[1e4]) / DEVAHLDAVIS_REF[1e4],
        "max_velocity": r0["max_velocity"],
    }

    # ---- corrected physics (nu=Pr, Ra*Pr*T, std projection) ------------------
    # Ra ladder at 32x32 (fast)
    ra_ladder = [1e3, 5e3, 1e4, 2e4]
    nu_corr = []
    for Ra in ra_ladder:
        s = StdProjectCavity(32, 32, Ra, 0.71)
        r = run_steady(s, t_final=0.3)
        nu_corr.append(r["nu"])
        results[f"corrected_{Ra:.0e}_32"] = {
            "nu": r["nu"], "max_velocity": r["max_velocity"],
        }

    # corrected at Ra=1e4, 64x64 (full field for the figures)
    s1 = StdProjectCavity(64, 64, 1e4, 0.71)
    r1 = run_steady(s1, t_final=0.3)
    results["corrected_1e4_64"] = {
        "nu": r1["nu"], "ref": DEVAHLDAVIS_REF[1e4],
        "rel_error": abs(r1["nu"] - DEVAHLDAVIS_REF[1e4]) / DEVAHLDAVIS_REF[1e4],
        "max_velocity": r1["max_velocity"],
        "u_mid_max": float(s1.u[32, :].max()),
        "v_mid_max": float(s1.v[:, 32].max()),
    }

    # ---- figure 1: temperature field (corrected, Ra=1e4) ----------------------
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(r1["T"].T, origin="lower", cmap="hot", extent=[0, 1, 0, 1])
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title("Steady-state T, corrected physics, Ra=1e4 (Nu=%.3f)" % r1["nu"])
    fig.colorbar(im, ax=ax, label="T")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_temperature_field.png", dpi=150)
    plt.close(fig)

    # ---- figure 2: Nu vs Ra -----------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ra_ref = sorted(DEVAHLDAVIS_REF)
    ax.plot(ra_ref, [DEVAHLDAVIS_REF[r] for r in ra_ref], "ko-",
            label="de Vahl Davis (1983)")
    ax.plot(ra_ladder, nu_corr, "rs--", label="corrected physics (this work)")
    ax.plot([1e4], [results["baseline_1e4"]["nu"]], "b^", label="baseline (unmodified)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Ra"); ax.set_ylabel("mean Nu (hot wall)")
    ax.legend()
    ax.set_title("Mean Nusselt vs Rayleigh number")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_nu_vs_ra.png", dpi=150)
    plt.close(fig)

    # ---- figure 3: velocity magnitude (corrected, Ra=1e4) ----------------------
    uc = 0.5 * (s1.u[:-1, :] + s1.u[1:, :])
    vc = 0.5 * (s1.v[:, :-1] + s1.v[:, 1:])
    speed = np.hypot(uc, vc)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(speed.T, origin="lower", cmap="viridis", extent=[0, 1, 0, 1])
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title("Velocity magnitude, corrected physics, Ra=1e4")
    fig.colorbar(im, ax=ax, label="|u|")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_velocity_field.png", dpi=150)
    plt.close(fig)

    # ---- results.json ------------------------------------------------------------
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
