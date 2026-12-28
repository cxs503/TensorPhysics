#!/usr/bin/env python3
"""TP-FRYBA-CRITICAL figure: midspan displacement time history (Newmark vs Fryba)."""
import json
import math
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
OUT = BENCH / "fig_midspan_timehistory.png"

L, P, EI, rhoA = 100.0, 5000.0, 1e9, 1000.0
dt, n_modes, t_end = 0.01, 20, 5.0

beam = HullGirderBeam(length_m=L, ei_nm2=EI, rho_a_kg_m=rhoA)
v_cr = beam.critical_velocity()
w1 = beam.omega(1)
t_res = math.pi / (2.0 * w1)
ref_u = P / (2.0 * beam.modal_mass(1) * w1 ** 2)

path = moving_point_load(beam, P, v_cr, 0.0)
modal = solve_modal_response(beam, [path], duration_s=t_end, dt_s=dt,
                             n_modes=n_modes, damping_ratio=0.0)
an = analytic_undamped_response(beam, P, v_cr, 0.0, modal.time_s, L / 2,
                                n_modes=n_modes)
u_n = modal.displacement_at(L / 2)
u_a = an["displacement_m"]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

ax1.plot(modal.time_s, u_n, "-", lw=1.6, color="#1f77b4",
         label=f"Newmark modal ({n_modes} modes, dt={dt} s)")
ax1.plot(modal.time_s, u_a, "--", lw=1.4, color="#d62728",
         label=f"Fryba modal series ({n_modes} terms)")
ax1.axvline(t_res, color="k", ls=":", lw=1.0)
ax1.plot(t_res, ref_u, "o", ms=7, color="#2ca02c",
         label=f"resonance anchor $P/(2M_1\\omega_1^2)$ = {ref_u:.4f} m")
ax1.set_ylabel("mid-span displacement $u(L/2,t)$ [m]")
ax1.set_title("TP-FRYBA-CRITICAL: SS beam under moving load at $V=V_{cr}$ "
              "(Newmark vs Fryba)")
ax1.legend(loc="upper left", fontsize=9)
ax1.grid(alpha=0.3)

ax2.plot(modal.time_s, np.abs(u_n - u_a), "-", lw=1.2, color="#7f7f7f")
ax2.axvline(t_res, color="k", ls=":", lw=1.0)
ax2.set_yscale("log")
ax2.set_ylabel("|Newmark − Fryba| [m]")
ax2.set_xlabel("time $t$ [s]")
ax2.set_title("absolute difference (log scale)")
ax2.grid(alpha=0.3, which="both")

fig.tight_layout()
fig.savefig(OUT, dpi=150)
print("wrote", OUT)
