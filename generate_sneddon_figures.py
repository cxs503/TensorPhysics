#!/usr/bin/env python3
"""Generate the TP-SNEDDON-PUNCH report figures (convergence + pressure).

Every number is injected from the FEM cross-check runs (no hand-typed values).
"""
from __future__ import annotations

import os
import pathlib
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "src"))

from tensorphysics.ice_indentation.analytics import (
    sneddon_flat_punch_force,
    reduced_modulus,
)
from tensorphysics.ice_indentation.verification import flat_punch_fem_crosscheck

E, nu, a, delta = 1e9, 0.3, 0.1, 0.001
F_ref = sneddon_flat_punch_force(E, nu, a, delta)
E_star = reduced_modulus(E, nu)

OUT = pathlib.Path(__file__).resolve().parent / "artifacts" / "TP-SNEDDON-PUNCH"
OUT.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# 1. Convergence: FEM force vs mesh refinement
# --------------------------------------------------------------------------- #
meshes = [(12, 12, 4), (15, 15, 5), (20, 20, 6)]
runs = [flat_punch_fem_crosscheck(E, nu, a, delta, dims=d) for d in meshes]
n_elems = [r["n_elem"] for r in runs]
F_fem = [r["force_N"] for r in runs]
rel = [r["relative_error"] for r in runs]

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
# left: force vs mesh size
ax[0].axhline(F_ref, color="k", ls="--", lw=1.2,
              label=f"analytic $P=2E^*a\\delta$ = {F_ref:.0f} N")
axnn = [r["n_punch_nodes"] for r in runs]
ax[0].plot(n_elems, F_fem, "o-", color="C0", lw=1.5,
           label="FEM (symmetry-weighted)")
for x, y, np_ in zip(n_elems, F_fem, axnn):
    ax[0].annotate(f"{np_} punch nodes", (x, y), textcoords="offset points",
                   xytext=(6, -14), fontsize=8)
ax[0].set_xlabel("elements (power-graded Hex8)")
ax[0].set_ylabel("contact force $P$ [N]")
ax[0].set_title("FEM cross-check vs Sneddon analytic")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3)
# right: relative error vs mesh size
ax[1].axhline(0.02, color="r", ls="--", lw=1.2, label="2% tolerance")
ax[1].plot(n_elems, rel, "s-", color="C1", lw=1.5, label="|F_FEM - F_ref|/F_ref")
for x, y in zip(n_elems, rel):
    ax[1].annotate(f"{y*100:.1f}%", (x, y), textcoords="offset points",
                   xytext=(6, 6), fontsize=8)
ax[1].set_xlabel("elements (power-graded Hex8)")
ax[1].set_ylabel("relative error")
ax[1].set_title("Convergence to the analytic value")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "sneddon_convergence.png", dpi=150)
print("wrote", OUT / "sneddon_convergence.png")

# --------------------------------------------------------------------------- #
# 2. Pressure distribution on the punch face (20x20x6 mesh)
# --------------------------------------------------------------------------- #
r20 = runs[-1]
r_ = np.array(r20["punch_r"])
areas = np.array(r20["punch_areas"])
reac = np.array(r20["punch_reactions_z"])
# nodal pressure = -reaction / area (reaction is negative = pushing down)
p_fem = -reac / areas
# analytic Sneddon pressure on the same radial grid (singular at r=a)
r_plot = np.linspace(1e-6, a * 0.999, 400)
p_an = F_ref / (2 * np.pi * a * np.sqrt(np.maximum(a * a - r_plot * r_plot, 1e-30)))

fig2, ax2 = plt.subplots(figsize=(6.5, 4.2))
ax2.plot(r_plot, p_an / 1e6, "k-", lw=1.5,
         label="analytic $p(r)=P/(2\\pi a\\sqrt{a^2-r^2})$")
ax2.plot(r_, p_fem / 1e6, "o", color="C2", ms=5,
         label="FEM nodal pressure (20x20x6)")
ax2.set_xlabel("radial distance from punch centre $r$ [m]")
ax2.set_ylabel("contact pressure [MPa]")
ax2.set_title("Flat-punch edge singularity: analytic vs FEM")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3)
fig2.tight_layout()
fig2.savefig(OUT / "sneddon_pressure.png", dpi=150)
print("wrote", OUT / "sneddon_pressure.png")

# --------------------------------------------------------------------------- #
# 3. Summary (for the report)
# --------------------------------------------------------------------------- #
print("\n=== summary ===")
print(f"F_ref = {F_ref:.6f} N")
for d, r in zip(meshes, runs):
    print(f"  dims={d}: n_elem={r['n_elem']} n_punch={r['n_punch_nodes']} "
          f"F={r['force_N']:.1f} N rel={r['relative_error']:.4f}")
