#!/usr/bin/env python3
"""Generate report figures for the m33714 independent audit of TP-PANEL-CLAMPED-VK.

Fig 1: solver deflection field (clamped square panel, q=10 kPa).
Fig 2: central-deflection coefficient comparison
       (Timoshenko ref vs Ritz solver vs independent FDM) + FDM convergence.
All numbers are read from artifacts/TP-PANEL-CLAMPED-VK/results.json and the
independent FDM script output (zero hand-copying).
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts" / "TP-PANEL-CLAMPED-VK"
BENCH = ROOT / "benchmarks" / "TP-PANEL-CLAMPED-VK"

results = json.load(open(ART / "results.json"))
got = results["got"]["central_deflection_w_max_m"]
w_ref = results["reference"]["w_max_m"]
alpha_ref = results["reference"]["alpha"]
D = results["derived"]["D_Nm"]
q = results["params"]["q_Pa"]
a = results["params"]["a_m"]
alpha_solver = got * D / (q * a**4)

# independent FDM alphas (from audit_independent_ref.py, re-run here for the figure)
sys.path.insert(0, str(BENCH))
from audit_independent_ref import solve_clamped  # noqa: E402

fdm = {}
for N in (41, 81, 161):
    wc, _ = solve_clamped(N)
    fdm[N] = wc * D / (q * a**4)

# ---- Fig 1: deflection field
import importlib.util
spec = importlib.util.spec_from_file_location("runpy", BENCH / "run.py")
# re-solve to get the field (cheap, ~2 s)
sys.path.insert(0, str(ROOT / "src"))
from tensorphysics.grounding_damage.material import SteelGrade  # noqa: E402
from tensorphysics.grounding_damage.panel import PanelSpec, VonKarmanPanel  # noqa: E402

p = results["params"]
grade = SteelGrade("NV-FH36", E=p["E_Pa"], nu=p["nu"])
sp = PanelSpec(a=p["a_m"], b=p["b_m"], t=p["t_m"], grade=grade, bc=p["bc"],
               n_x=p["n_x"], n_y=p["n_y"], n_layers=p["n_layers"],
               w_modes=p["w_modes"], uv_modes=p["uv_modes"])
sol = VonKarmanPanel(sp, load_steps=3).pressure_deflection(p["q_Pa"], load_steps=3)
x, y = sol.coords[0], sol.coords[1]
w = sol.mode_shape

fig, ax = plt.subplots(figsize=(5.2, 4.6))
cf = ax.contourf(x, y, w * 1e3, levels=20, cmap="viridis")
fig.colorbar(cf, ax=ax, label="w(x, y) [mm]")
ax.set_title("Clamped square panel, q = 10 kPa\n"
             f"Ritz solver: w_max = {got*1e3:.4f} mm (centre)")
ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_aspect("equal")
fig.tight_layout()
fig.savefig(ART / "audit_fig1_field.png", dpi=130)
plt.close(fig)

# ---- Fig 2: coefficient comparison + FDM convergence
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
ax = axes[0]
labels = ["Timoshenko\nref (1959)", "Ritz solver\n(under review)",
          "Independent FDM\n(N=161, this audit)"]
vals = [alpha_ref, alpha_solver, fdm[161]]
cols = ["#4477aa", "#ee6677", "#228833"]
bars = ax.bar(labels, [v * 1e3 for v in vals], color=cols, width=0.55)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v * 1e3 + 0.00002,
            f"{v:.5f}", ha="center", fontsize=9)
ax.axhline(alpha_ref * 1e3, color="k", ls="--", lw=0.8, alpha=0.5)
ax.set_ylabel("alpha = w_max D / (q a^4)  [x10^-3]")
ax.set_title("Central-deflection coefficient\n(clamped square plate, uniform load)")
ax.set_ylim(0, 1.45)
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
Ns = sorted(fdm)
ax.plot(Ns, [fdm[n] for n in Ns], "o-", color="#228833", label="independent FDM")
ax.axhline(alpha_ref, color="#4477aa", ls="--", lw=1.2,
           label=f"ref alpha = {alpha_ref}")
ax.axhline(alpha_solver, color="#ee6677", ls=":", lw=1.4,
           label=f"Ritz solver alpha = {alpha_solver:.5f}")
ax.set_xlabel("grid N (N+1 intervals per side)")
ax.set_ylabel("alpha")
ax.set_title("FDM convergence to the reference")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(ART / "audit_fig2_comparison.png", dpi=130)
plt.close(fig)

print(f"alpha_ref={alpha_ref}  alpha_solver={alpha_solver:.5f}  "
      f"fdm={ {n: round(v, 7) for n, v in fdm.items()} }")
print("figures written:", ART / "audit_fig1_field.png", ART / "audit_fig2_comparison.png")
