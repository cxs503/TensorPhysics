#!/usr/bin/env python3
"""Generate the independent-review (m31451) comparison figure for TP-MOVINGLOAD-FRYBA.

Plots the midspan displacement time history from the 10-mode modal Newmark
solver against the 100-term Fryba closed-form series at V = V_cr, plus the
static anchor.  All numbers come from the benchmark run (zero hand-typed).
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.moving_load.beam import HullGirderBeam
from tensorphysics.moving_load.paths import moving_point_load
from tensorphysics.moving_load.modal_solver import solve_modal_response
from tensorphysics.moving_load.analytic import analytic_undamped_response

BENCH = Path(__file__).resolve().parent
OUT = BENCH / ".." / ".." / "artifacts" / "TP-MOVINGLOAD-FRYBA"
OUT.mkdir(parents=True, exist_ok=True)

L, EI, rhoA, P = 150.0, 3.78e12, 151536.0, 5e6
N_MODES, N_AN, DT = 10, 100, 2e-4

beam = HullGirderBeam(length_m=L, ei_nm2=EI, rho_a_kg_m=rhoA)
v_cr = beam.critical_velocity()
x_mid = 0.5 * L
crossing = L / v_cr
static = beam.static_midspan_deflection(P)

path = moving_point_load(beam, P, v_cr, x_entry_m=0.0)
modal = solve_modal_response(beam, [path], duration_s=crossing, dt_s=DT, n_modes=N_MODES, damping_ratio=0.0)
u_modal = modal.displacement_at(x_mid)

an = analytic_undamped_response(beam, P, v_cr, 0.0, modal.time_s, x_mid, n_modes=N_AN)
u_an = an["displacement_m"]

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(modal.time_s, u_modal, lw=1.6, label=f"modal Newmark ({N_MODES} modes, dt={DT:g} s)")
ax.plot(modal.time_s, u_an, lw=1.2, ls="--", color="crimson", label=f"Fryba closed-form series ({N_AN} terms)")
ax.axhline(static, color="k", ls=":", lw=1.0, label=f"static anchor P L$^3$/48EI = {static:.6f} m")
ax.axvline(crossing, color="gray", ls="--", lw=0.8, alpha=0.7, label=f"load exit t = L/V_cr = {crossing:.4f} s")
ax.set_xlabel("time t [s]")
ax.set_ylabel("midspan displacement u(L/2) [m]")
ax.set_title("TP-MOVINGLOAD-FRYBA: moving point load at V=V_cr — modal Newmark vs Fryba series")
ax.legend(loc="upper left", fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
png = OUT / "midspan_response.png"
fig.savefig(png, dpi=130)
print("wrote", png)

# also emit the peak numbers used by the report (from the run, zero hand-typed)
summary = {
    "u_modal_peak_m": float(np.max(np.abs(u_modal))),
    "u_analytic_peak_m": float(np.max(np.abs(u_an))),
    "daf_modal": float(np.max(np.abs(u_modal))) / static,
    "daf_analytic": float(np.max(np.abs(u_an))) / static,
    "static_m": static,
    "v_cr_m_s": v_cr,
    "crossing_s": crossing,
}
(OUT / "figure_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
