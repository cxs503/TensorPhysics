#!/usr/bin/env python3
"""R1 independent-review figure: Newmark vs Fryba analytic, midspan history + profile."""
import sys, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tensorphysics.moving_load.beam import HullGirderBeam
from tensorphysics.moving_load.paths import moving_point_load
from tensorphysics.moving_load.modal_solver import solve_modal_response
from tensorphysics.moving_load.analytic import analytic_undamped_response

L, P, EI, rhoA = 100.0, 5000.0, 1e9, 1000.0
beam = HullGirderBeam(length_m=L, ei_nm2=EI, rho_a_kg_m=rhoA)
w1 = beam.omega(1); M1 = beam.modal_mass(1)
Vcr = beam.critical_velocity(); t_res = math.pi / (2 * w1)
u_res = P / (2 * M1 * w1 ** 2)

path = moving_point_load(beam, P, Vcr, x_entry_m=0.0)
modal = solve_modal_response(beam, [path], duration_s=5.0, dt_s=0.01, n_modes=20, damping_ratio=0.0)
t = modal.time_s
u_modal = modal.displacement_at(0.5 * L)
an = analytic_undamped_response(beam, P, Vcr, 0.0, t, 0.5 * L, n_modes=20)
u_an = an["displacement_m"]
i_res = int(round(t_res / 0.01))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
ax = axes[0]
ax.plot(t, u_an, "-", lw=1.6, color="tab:blue", label="Fryba analytic (20-mode series)")
ax.plot(t, u_modal, "--", lw=1.2, color="tab:red", label="Newmark modal (20-mode, dt=0.01)")
ax.axvline(t_res, color="gray", ls=":", lw=1)
ax.plot([t[i_res]], [u_res], "k*", ms=13, label=f"ref u_res={u_res:.5f} m @ t_res")
ax.set_xlabel("t (s)"); ax.set_ylabel("midspan u (m)")
ax.set_title("Midspan displacement: Newmark vs Fryba analytic (V=V_cr)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

ax = axes[1]
x, prof = modal.deflection_profile(i_res, n_points=201)
ax.plot(x, prof, "-", lw=2, color="tab:red", label=f"Newmark profile @ t={t[i_res]:.2f} s")
xg = np.linspace(0, L, 400)
ax.plot(xg, beam.static_deflection_profile(P, xg), "--", lw=1.4, color="tab:gray",
        label="static P L$^3$/48EI (midspan 0.0104 m)")
ax.axvline(L / 2, color="gray", ls=":", lw=1)
ax.set_xlabel("x (m)"); ax.set_ylabel("deflection (m)")
ax.set_title("Deflection profile at resonance instant (field)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

fig.tight_layout()
out = Path(__file__).resolve().parent / "fig_r1_review.png"
fig.savefig(out, dpi=130)
print("saved", out)
