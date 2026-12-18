#!/usr/bin/env python3
"""Generate a Kelvin wake geometry figure for the TP-KELVIN-WAKE-ANGLE report."""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / "src"))
from tensorphysics.wake_wash.kelvin_wave import (  # noqa: E402
    transverse_wave_angle,
    divergent_wave_angle,
)

theta_t = transverse_wave_angle()
theta_d = divergent_wave_angle()

fig, ax = plt.subplots(figsize=(8, 6), dpi=150)

# Ship track (x-axis), ship at origin, wake behind (x < 0).
L = 10.0
ax.plot([0, L], [0, 0], "k-", lw=1.5, label="Ship track")
ax.plot([0, -L], [0, 0], "k-", lw=1.5)

# Divergent wave cusp lines at angle theta_d from the track (behind ship).
for sgn in (+1, -1):
    ang = math.radians(theta_d)
    x_end = -L * math.cos(ang)
    y_end = sgn * L * math.sin(ang)
    ax.plot([0, x_end], [0, y_end], "b-", lw=2.0,
            label=f"Divergent cusp  $\\theta_d$ = {theta_d:.2f}$^\\circ$" if sgn > 0 else None)

# Transverse wave half-angle lines at angle theta_t from the track.
for sgn in (+1, -1):
    ang = math.radians(theta_t)
    x_end = -L * math.cos(ang)
    y_end = sgn * L * math.sin(ang)
    ax.plot([0, x_end], [0, y_end], "r--", lw=1.8,
            label=f"Transverse half-angle  $\\theta_t$ = {theta_t:.2f}$^\\circ$" if sgn > 0 else None)

# Arcs to label the angles.
r_arc = 2.2
# theta_d arc (from track to cusp line).
phi_d = np.linspace(math.pi, math.pi - math.radians(theta_d), 60)
ax.plot(r_arc * np.cos(phi_d), r_arc * np.sin(phi_d), "b-", lw=1.2)
phi_d2 = np.linspace(math.pi, math.pi + math.radians(theta_d), 60)
ax.plot(r_arc * np.cos(phi_d2), r_arc * np.sin(phi_d2), "b-", lw=1.2)

# theta_t arc (from track to transverse line).
phi_t = np.linspace(math.pi, math.pi - math.radians(theta_t), 40)
ax.plot(1.4 * np.cos(phi_t), 1.4 * np.sin(phi_t), "r-", lw=1.2)
phi_t2 = np.linspace(math.pi, math.pi + math.radians(theta_t), 40)
ax.plot(1.4 * np.cos(phi_t2), 1.4 * np.sin(phi_t2), "r-", lw=1.2)

# Labels.
ax.text(-3.2, 0.35, f"$\\theta_d$ = {theta_d:.2f}$^\\circ$", color="b", fontsize=11)
ax.text(-3.2, -0.95, f"$\\theta_d$ = {theta_d:.2f}$^\\circ$", color="b", fontsize=11)
ax.text(-2.6, 0.28, f"$\\theta_t$ = {theta_t:.2f}$^\\circ$", color="r", fontsize=11)
ax.text(-2.6, -0.75, f"$\\theta_t$ = {theta_t:.2f}$^\\circ$", color="r", fontsize=11)

# Ship marker.
ax.plot(0, 0, "ks", markersize=10)
ax.text(0.3, 0.3, "Ship", fontsize=10)

ax.set_xlim(-L, L)
ax.set_ylim(-L * 0.75, L * 0.75)
ax.set_aspect("equal")
ax.set_xlabel("x (along track, ship at origin)")
ax.set_ylabel("y (transverse)")
ax.set_title("Deep-water Kelvin wake geometry\n"
             f"$\\theta_t$ = arcsin(1/3) = {theta_t:.4f}$^\\circ$,  "
             f"$\\theta_d$ = arccos(1/3) = {theta_d:.4f}$^\\circ$")
ax.legend(loc="upper right", fontsize=9)
ax.grid(True, alpha=0.3)

out = Path(__file__).resolve().parent / "kelvin_wake_geometry.png"
fig.tight_layout()
fig.savefig(out, bbox_inches="tight")
print(f"saved {out}")
