#!/usr/bin/env python
"""Generate the TP-ADAPTIVE-ZZ-LAME report figure (effectivity convergence)."""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(HERE)
sys.path.insert(0, os.path.join(REPO, "src"))

from tensorphysics.adaptive_fem.cases import LameFields, annulus_mesh, lame_problem
from tensorphysics.adaptive_fem.estimator import actual_energy_error, zz_estimate

OUT = os.path.join(HERE, "artifacts", "TP-ADAPTIVE-ZZ-LAME")
os.makedirs(OUT, exist_ok=True)

r = json.load(open(os.path.join(HERE, "benchmarks", "TP-ADAPTIVE-ZZ-LAME", "results.json")))

# --- panel 1: effectivity convergence (adaptive + uniform) ---
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))

ad = r["adaptive_sequence"]
un = r["uniform_sequence"]
lv = [s["level"] for s in ad]
ax[0].plot(lv, [s["effectivity"] for s in ad], "o-", color="#1f77b4",
           label="adaptive (ZZ+Dörfler+LEB)")
ax[0].plot(lv, [s["effectivity"] for s in un], "s--", color="#d62728",
           label="uniform (global red)")
ax[0].axhline(1.0, color="k", lw=1, label="asymptotic exact (ref)")
ax[0].fill_between(lv, 0.9, 1.1, color="gray", alpha=0.15,
                   label="±10% tolerance band")
ax[0].set_xlabel("refinement level")
ax[0].set_ylabel("effectivity index $\\theta = \\|\\eta\\|/\\|e_{true}\\|$")
ax[0].set_title("ZZ/SPR effectivity on Lamé cylinder\n(plane strain, a=0.1, b=0.25, p=100 MPa)")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)

# --- panel 2: energy-norm error vs DOF (log-log) ---
dof_ad = [2 * s["n_nodes"] for s in ad]
dof_un = [2 * s["n_nodes"] for s in un]
err_ad = [s["error_energy"] for s in ad]
err_un = [s["error_energy"] for s in un]
ax[1].loglog(dof_ad, err_ad, "o-", color="#1f77b4", label="adaptive")
ax[1].loglog(dof_un, err_un, "s--", color="#d62728", label="uniform")
ax[1].set_xlabel("free DOF (2×n_nodes)")
ax[1].set_ylabel("true energy-norm error $\\|e\\|_E$")
ax[1].set_title("true error vs DOF (Lamé exact solution)")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3, which="both")

fig.tight_layout()
fig.savefig(os.path.join(OUT, "effectivity_convergence.png"), dpi=150)
print("saved", os.path.join(OUT, "effectivity_convergence.png"))

# --- panel 3 (inset): recovered vs exact sigma_xx on the finest adaptive mesh ---
prob = lame_problem(0.1, 0.25, 100e6, 200e9, 0.3)
fields = LameFields(0.1, 0.25, 100e6, prob.material)
mesh = annulus_mesh(4, 8, 0.1, 0.25)
sol = prob.solve(mesh)
est = zz_estimate(sol)
exact = fields.stress(mesh.centroids())

fig2, ax2 = plt.subplots(1, 2, figsize=(10, 4))
for axx, (title, s) in zip(ax2, [
    ("recovered $\\sigma_{xx}^*$ (SPR)", est.smoothed_stress[:, 0]),
    ("exact $\\sigma_{xx}$ (Lamé)", exact[:, 0]),
]):
    tc = axx.tripcolor(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.tris, s,
                       shading="flat", cmap="RdBu_r")
    fig2.colorbar(tc, ax=axx)
    axx.set_aspect("equal")
    axx.set_title(title)
fig2.tight_layout()
fig2.savefig(os.path.join(OUT, "stress_field.png"), dpi=150)
print("saved", os.path.join(OUT, "stress_field.png"))
