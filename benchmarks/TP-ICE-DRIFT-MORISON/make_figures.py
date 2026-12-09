#!/usr/bin/env python
"""Generate the R2 report figures (programmatically, zero hand-typed numbers).

Figures:
  fig1_cd_history.png   C_D(t) for all R2 candidates vs the literature anchor 1.00
  fig2_force.png        F_drag bar: CFD (best stable) vs Morison reference 500 N
  fig3_field.png        velocity-magnitude + pressure snapshot (d24_cs015, 1500 steps)
"""
from __future__ import annotations
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

def load(tag):
    with open(os.path.join(HERE, f"probe_r2_{tag}.json")) as fh:
        return json.load(fh)["runs"][0]

# ---- fig 1: C_D history ------------------------------------------------------
runs = [
    ("d40_cs000 (9k)",  load("d40"),        "tab:blue",   "-"),
    ("d40_cs000 (20k)", load("d40_20k"),    "tab:cyan",   "--"),
    ("d32_cs000 (9k)",  load("d32"),        "tab:orange", "-"),
    ("d32_cs010 (9k)",  load("d32cs10"),    "tab:green",  "-"),
    ("d24_cs015 (9k)",  load("d24cs15"),    "tab:red",    "-"),
]
fig, ax = plt.subplots(figsize=(6.5, 4))
for label, r, color, ls in runs:
    cds = np.array(r["cd_history"], dtype=float)
    steps = np.arange(1, len(cds) + 1) * (r["steps"] // len(cds))
    ax.plot(steps, cds, color=color, ls=ls, label=f"{label}  tau={r['tau']}", lw=1.6)
ax.axhline(1.00, color="k", lw=1.2, label="2-D literature C_D(Re=1000) = 1.00")
ax.axhspan(0.95, 1.05, color="g", alpha=0.12, label="PASS band [0.95, 1.05]")
ax.set_xlabel("lattice steps")
ax.set_ylabel("C_D  [-]")
ax.set_title("TP-ICE-DRIFT-MORISON R2: C_D(t) at Re=1000 (D2Q9 reg-BGK LBM)\n"
             "cs=0 diverges; cs>=0.10 stable but over-damps C_D to ~0.65-0.72")
ax.legend(fontsize=8, loc="upper right")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig1_cd_history.png"), dpi=75)
plt.close(fig)

# ---- fig 2: force comparison -------------------------------------------------
# best stable result: d40_cs000 9000 steps, C_D tail10
r40 = load("d40")
cd_tail = float(np.nanmean(np.array(r40["cd_history"], dtype=float)[-10:]))
f_cfd = cd_tail * 0.5 * 1000.0 * 1.0**2 * 1.0 * 1.0
f_ref = 500.0
fig, ax = plt.subplots(figsize=(5, 3.8))
bars = ax.bar(["CFD (best stable)\nd40_cs000, 9k steps", "Morison (1950)\nreference"],
             [f_cfd, f_ref], color=["tab:red", "tab:blue"], width=0.5)
for b, v in zip(bars, [f_cfd, f_ref]):
    ax.text(b.get_x() + b.get_width() / 2, v + 8, f"{v:.1f} N", ha="center", fontsize=10)
ax.set_ylabel("F_drag  [N]")
ax.set_ylim(0, 600)
ax.set_title(f"Steady drag on a circular cylinder (D=1 m, U=1 m/s, rho=1000)\n"
             f"CFD C_D={cd_tail:.3f} -> F={f_cfd:.1f} N  vs  ref 500 N  "
             f"(rel err {abs(f_cfd-f_ref)/f_ref*100:.1f}% > 5% tol)")
ax.grid(alpha=0.3, axis="y")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig2_force.png"), dpi=75)
plt.close(fig)

# ---- fig 3: field snapshot ---------------------------------------------------
snap = np.load(os.path.join(HERE, "snapshot_d24.npz"))
u, v = snap["u"], snap["v"]
rho = snap["rho"]
solid = snap["solid"]
cx0, cy0, D = float(snap["cx0"]), float(snap["cy0"]), float(snap["diameter"])
ny, nx = u.shape
# crop to a window around the cylinder
hw = int(3.0 * D)
x0, x1 = int(cx0 - hw), int(cx0 + hw)
y0, y1 = int(cy0 - hw), int(cy0 + hw)
u = u[y0:y1, x0:x1]; v = v[y0:y1, x0:x1]; rho = rho[y0:y1, x0:x1]; solid = solid[y0:y1, x0:x1]
speed = np.hypot(u, v)
cp = (rho - 1.0) / (3.0 * 0.5 * 0.08**2)   # dynamic pressure 0.5*rho*u_in^2, rho=1
fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8))
im0 = axes[0].pcolormesh(speed, vmin=0, vmax=0.20, shading="auto", cmap="viridis")
axes[0].contour(speed, levels=8, colors="w", linewidths=0.5, alpha=0.6)
axes[0].fill(solid, color="k")
axes[0].set_title("|u|  [lattice units]  (u_in=0.08)")
axes[0].set_aspect("equal")
fig.colorbar(im0, ax=axes[0], label="|u|")
im1 = axes[1].pcolormesh(cp, shading="auto", cmap="RdBu_r")
axes[1].fill(solid, color="k")
axes[1].set_title("C_p  (snapshot, d24_cs015, step 1500)")
axes[1].set_aspect("equal")
fig.colorbar(im1, ax=axes[1], label="C_p")
for a in axes:
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("Flow past a circular cylinder, Re=1000 (d24_cs015, over-damped state)", y=1.02)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig3_field.png"), dpi=75, bbox_inches="tight")
plt.close(fig)

print("figures written:")
for f in ["fig1_cd_history.png", "fig2_force.png", "fig3_field.png"]:
    p = os.path.join(HERE, f)
    print(" ", f, os.path.getsize(p), "bytes")
print(f"cd_tail(d40_9k)={cd_tail:.4f}  F_cfd={f_cfd:.2f} N  rel_err={abs(f_cfd-f_ref)/f_ref:.4f}")
