#!/usr/bin/env python3
"""Generate benchmark figure for TP-POTFLOW-CYL."""

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tensorphysics.lbm_bem_cross.bem import PanelMethod2D
from tensorphysics.lbm_bem_cross.geometry import load_geometry

a = 1.0
U = 1.0
R = 10.0
n_panels = 128

geom = load_geometry("nurbs", diameter=2.0 * a, n_vertices=n_panels)
pm = PanelMethod2D(geom, u_inf=U)
sol = pm.solve()

# Exact solution
theta = np.linspace(0, 2 * np.pi, 200)
u_theta_exact = -U * np.sin(theta) * (1.0 + a ** 2 / a ** 2)
u_r_exact = U * np.cos(theta) * (1.0 - a ** 2 / a ** 2)  # 0 on surface

# BEM surface values
u_theta_bem = -sol.u_t  # negate for CCW convention
theta_bem = sol.theta

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Plot 1: Surface velocity
axes[0].plot(np.degrees(theta), u_theta_exact, 'b-', linewidth=2, label='Exact (Milne-Thomson)')
axes[0].plot(np.degrees(theta_bem), u_theta_bem, 'ro', markersize=4, label='BEM (n=128)')
axes[0].set_xlabel('Angle θ (deg)')
axes[0].set_ylabel('Tangential velocity u_θ (m/s)')
axes[0].set_title('Surface velocity: Potential flow past cylinder')
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[0].set_xlim(0, 360)

# Plot 2: Pressure coefficient
cp_exact = 1.0 - (u_theta_exact / U) ** 2
cp_bem = 1.0 - (u_theta_bem / U) ** 2
axes[1].plot(np.degrees(theta), cp_exact, 'b-', linewidth=2, label='Exact')
axes[1].plot(np.degrees(theta_bem), cp_bem, 'ro', markersize=4, label='BEM')
axes[1].set_xlabel('Angle θ (deg)')
axes[1].set_ylabel('Pressure coefficient Cp')
axes[1].set_title('Surface pressure coefficient')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].set_xlim(0, 360)

plt.tight_layout()
fig.savefig('benchmarks/TP-POTFLOW-CYL/figure.png', dpi=150)
print("Figure saved to benchmarks/TP-POTFLOW-CYL/figure.png")
