#!/usr/bin/env python3
"""Generate the TP-ICE-DRAG-LOGLAW comparison figure (report figure).

Two panels:
* left  -- C_d (fixed-point roughness-length closure) vs u_rel sensitivity
  sweep, with the Nikuradse fully-rough anchor line and the 2% gate band;
* right -- relative error vs u_rel (log x), showing the fixed-point closure
  approaching the anchor from above as the viscous term becomes negligible,
  plus the independent law-of-wall route marker at the benchmark point.

All numbers are injected from ``benchmarks/TP-ICE-DRAG-LOGLAW/results.json``
(zero hand transcription).
"""

from __future__ import annotations

import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.join(_HERE, "..", "..")
_SRC = os.path.join(_ROOT, "src")
for _p in (_SRC, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tensorphysics.ice_drift_roughness.drag_coeff import (
    fully_rough_drag_coefficient,
    solve_friction_velocity,
)
from tensorphysics.ice_drift_roughness.z0_model import KAPPA, NU_SEAWATER, Z_REF

RES = json.load(open(os.path.join(_HERE, "results.json"), encoding="utf-8"))
K_S = RES["case"]["k_s_m"]
Z_REF = RES["case"]["z_ref_m"]
KAPPA = RES["case"]["kappa"]
NU = RES["case"]["nu_seawater_m2_s"]
CD_REF = RES["ref"]["fully_rough_drag_coefficient_C_d"]
REL_TOL = RES["tolerance"]["rel_tol"]

# --- dense u_rel sweep for the curve -----------------------------------------
u_rels = [0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8, 1.0]
cds = []
rels = []
for u in u_rels:
    fp = solve_friction_velocity(u, K_S / 30.0, NU, Z_REF, KAPPA)
    cds.append(fp.drag_coefficient)
    rels.append(abs(fp.drag_coefficient - CD_REF) / CD_REF)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

# --- left: C_d vs u_rel -------------------------------------------------------
ax1.axhline(CD_REF, color="tab:red", ls="--", lw=1.4,
            label=f"Nikuradse anchor $C_d$ = {CD_REF:.6f}")
ax1.axhline(CD_REF * (1 + REL_TOL), color="tab:red", ls=":", lw=1.0, alpha=0.6,
            label=f"+{REL_TOL*100:.0f}% gate")
ax1.plot(u_rels, cds, "o-", color="tab:blue", lw=1.6, ms=5,
         label="fixed-point closure $z_0 = k_s/30 + 0.11\\nu/u_*$")
# benchmark point
ax1.plot([RES["case"]["u_rel_m_s"]], [RES["got"]["fully_rough_drag_coefficient_C_d"]],
         "s", color="tab:green", ms=9, zorder=5,
         label=f"benchmark point ($u_{{rel}}$={RES['case']['u_rel_m_s']:g} m/s)")
ax1.set_xlabel("$u_{rel}$  [m/s]")
ax1.set_ylabel("$C_d$  [-]")
ax1.set_title("Fully-rough ice-ocean drag coefficient\nvs Nikuradse log-law")
ax1.legend(fontsize=8, loc="lower right")
ax1.grid(alpha=0.3)

# --- right: relative error vs u_rel --------------------------------------------
ax2.semilogx(u_rels, [r * 100 for r in rels], "o-", color="tab:blue", lw=1.6, ms=5,
             label="fixed-point closure")
ax2.axhline(REL_TOL * 100, color="tab:red", ls="--", lw=1.4,
            label=f"{REL_TOL*100:.0f}% gate")
# law-of-wall route marker at the benchmark point
law_rel = RES["law_of_wall_reference"]["rel_error_vs_fully_rough"]
ax2.plot([RES["case"]["u_rel_m_s"]], [law_rel * 100], "D", color="tab:green",
         ms=8, zorder=5,
         label="law-of-wall route (bisection)")
ax2.set_xlabel("$u_{rel}$  [m/s]")
ax2.set_ylabel("rel. error vs anchor  [%]")
ax2.set_title("Convergence to the fully-rough anchor\n(viscous term $\\to 0$ as $u_{rel}$ grows)")
ax2.legend(fontsize=8, loc="upper right")
ax2.grid(alpha=0.3, which="both")

fig.tight_layout()
out = os.path.join(_HERE, "fig_tp_ice_drag_loglaw.png")
fig.savefig(out, dpi=150)
print(f"wrote {out}")
