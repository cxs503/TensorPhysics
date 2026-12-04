#!/usr/bin/env python3
"""Generate report figures for TP-STEFAN-NEUMANN from results.json (zero hand-copy).

Fig 1: interface position h(t) — enthalpy method vs Neumann closed form (log-log).
Fig 2: temperature profile at t=86400 s — numerical vs Neumann analytical.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from tensorphysics.ice_mechanics.thermodynamics import neumann_temperature_profile

res = json.loads((HERE / "results.json").read_text())
t = np.array(res["history"]["t_s"])
h_num = np.array(res["history"]["h_num_m"])
h_ref = np.array(res["history"]["h_ref_m"])
Ts = res["params"]["T_surface_C"]
Tm = res["params"]["T_melt_C"]
tf = res["params"]["t_s"]

# ── Fig 1: h(t) trajectory ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
m = t > 0
ax.loglog(t[m], h_ref[m], "-", color="tab:blue", lw=2,
          label="Neumann closed form  $h=2\\lambda\\sqrt{\\alpha t}$")
ax.loglog(t[m], h_num[m], "o-", color="tab:red", lw=1.2, ms=3,
          label="Enthalpy method (nx=400, dt=1 s)")
ax.set_xlabel("time  $t$  (s)")
ax.set_ylabel("interface position  $h(t)$  (m)")
ax.set_title("TP-STEFAN-NEUMANN: ice-growth front, $T_s$=-10 °C")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "fig1_h_trajectory.png")
plt.close(fig)

# ── Fig 2: temperature profile at final time ───────────────────────────
x = np.array(res["final_temperature_profile"]["x_m"])
T_num = np.array(res["final_temperature_profile"]["T_num_C"])
T_ref = neumann_temperature_profile(x, tf, Ts, Tm)

fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
ax.plot(x, T_ref, "-", color="tab:blue", lw=2,
        label="Neumann analytical profile")
ax.plot(x, T_num, "o-", color="tab:red", lw=1.2, ms=3,
        label="Enthalpy method (nx=400)")
h_n = res["got"]["interface_position_h_m"]
h_r = res["ref"]["interface_position_h_m"]
ax.axvline(h_n, color="tab:red", ls="--", lw=1, label=f"num front {h_n:.4f} m")
ax.axvline(h_r, color="tab:blue", ls=":", lw=1.5, label=f"ref front {h_r:.4f} m")
ax.set_xlabel("position  $x$  (m)")
ax.set_ylabel("temperature  $T$  (°C)")
ax.set_title(f"TP-STEFAN-NEUMANN: $T(x)$ at $t$={tf:.0f} s")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "fig2_temperature_profile.png")
plt.close(fig)

print("wrote fig1_h_trajectory.png, fig2_temperature_profile.png")
