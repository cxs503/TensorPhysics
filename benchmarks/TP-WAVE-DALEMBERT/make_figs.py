#!/usr/bin/env python3
"""Generate figures for TP-WAVE-DALEMBERT benchmark."""

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ART = Path(__file__).resolve().parents[2] / 'artifacts' / 'TP-WAVE-DALEMBERT'

# Load results
with open(ART / 'results.json') as f:
    results = json.load(f)

with open(ART / 'field_data.json') as f:
    field = json.load(f)

x = np.array(field['x'])
u_num = np.array(field['u_numerical'])
u_ex = np.array(field['u_exact'])
E_hist = np.array(field['energy_history'])
t_hist = np.array(field['t_history'])

L = results['params']['L']
c = results['params']['c']
E_exact = math.pi**2 * c**2 / (4 * L)
dx = x[1] - x[0]

# Figure 1: Final state comparison
fig, ax = plt.subplots(1, 1, figsize=(8, 5))
ax.plot(x, u_num, 'b-', linewidth=1.5, label='Numerical (nx=400)')
ax.plot(x, u_ex, 'r--', linewidth=1.5, label="Exact d'Alembert")
idx_half = int(round(0.5 / dx))
u_half_num = u_num[idx_half]
u_half_ex = u_ex[idx_half]
ax.plot(0.5, u_half_num, 'bo', markersize=8, label=f'u(0.5) = {u_half_num:.6f}')
ax.plot(0.5, u_half_ex, 'rs', markersize=8, label=f'Exact = {u_half_ex:.6f}')
ax.set_xlabel('x / L')
ax.set_ylabel('u(x, t=1.0)')
ax.set_title('1-D Wave Equation: Final State (t=1.0)')
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(ART / 'fig01_final_state.png', dpi=150)
plt.close(fig)
print("Saved fig01_final_state.png")

# Figure 2: Energy conservation
fig, ax = plt.subplots(1, 1, figsize=(8, 5))
ax.plot(t_hist, E_hist, 'b-', linewidth=1.5, label='Numerical energy')
ax.axhline(E_exact, color='r', linestyle='--', linewidth=1.5, label=f'Exact E = {E_exact:.6f}')
ax.set_xlabel('t')
ax.set_ylabel('E (J per unit rho)')
ax.set_title('Energy Conservation')
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(ART / 'fig02_energy.png', dpi=150)
plt.close(fig)
print("Saved fig02_energy.png")

# Figure 3: Convergence study
if 'convergence' in results and 'orders' in results['convergence']:
    conv = results['convergence']
    nxs = sorted([int(k) for k in conv if k != 'orders'])
    errs = [conv[str(nx)]['l2_rel_error'] for nx in nxs]
    
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    nxs_arr = np.array(nxs, dtype=float)
    errs_arr = np.array(errs)
    ax.loglog(nxs_arr, errs_arr, 'bo-', linewidth=2, markersize=8, label='L2 relative error')
    
    # Reference lines for O(dx^2) and O(dx)
    ref2 = errs_arr[0] * (nxs_arr / nxs_arr[0]) ** (-2)
    ref1 = errs_arr[0] * (nxs_arr / nxs_arr[0]) ** (-1)
    ax.loglog(nxs_arr, ref2, 'r--', linewidth=1, alpha=0.7, label='O(dx^2)')
    ax.loglog(nxs_arr, ref1, 'g--', linewidth=1, alpha=0.7, label='O(dx)')
    
    ax.set_xlabel('nx (number of cells)')
    ax.set_ylabel('L2 relative error')
    ax.set_title('Convergence Study')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(ART / 'fig03_convergence.png', dpi=150)
    plt.close(fig)
    print("Saved fig03_convergence.png")

print("All figures generated.")
