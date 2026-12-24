#!/usr/bin/env python3
"""Generate bimoment comparison plot for TP-WARPING-BIMOMENT report."""
import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
from tensorphysics.structural_mechanics.warping import vlasov_ode_solution, bimoment_decay

# Parameters
L, E, G, Iw, J, B0 = 10.0, 200e9, 79.3e9, 1e-7, 1e-8, 1000.0
lam = np.sqrt(G * J / (E * Iw))
lamL = lam * L

# ODE solution
x_ode, theta, theta_prime, B_ode = vlasov_ode_solution(
    L, E, G, Iw, J,
    boundary_condition="free-fixed",
    applied_bimoment_end=B0,
    n_points=200
)

# Closed form
B_closed = bimoment_decay(x_ode, B0, E, Iw, G, J, L)

# Probe points
probe_x = [0.0, L/2, L]
probe_names = ["fixed end\nx=0", "midspan\nx=L/2", "free end\nx=L"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left: B(x) profile
ax = axes[0]
ax.plot(x_ode, B_ode, 'b-', linewidth=2, label='ODE (solve_bvp)')
ax.plot(x_ode, B_closed, 'r--', linewidth=2, label='Closed form')
for x_p, name in zip(probe_x, probe_names):
    B_p = B0 * np.cosh(lam * (L - x_p)) / np.cosh(lamL)
    ax.axvline(x_p, color='gray', alpha=0.3, linestyle=':')
    ax.plot([x_p], [B_p], 'ko', markersize=8)
    ax.annotate(f'{B_p:.1f}', (x_p, B_p), textcoords="offset points",
                xytext=(0, 10), ha='center', fontsize=9)
ax.set_xlabel('x [m]')
ax.set_ylabel('Bimoment B [N·m²]')
ax.set_title(f'Bimoment decay (λ={lam:.4f} 1/m, λL={lamL:.4f})')
ax.legend()
ax.grid(True, alpha=0.3)

# Right: relative error
ax = axes[1]
rel_err = np.abs(B_ode - B_closed) / np.abs(B_closed)
ax.semilogy(x_ode, rel_err, 'g-', linewidth=2)
ax.axhline(0.01, color='r', linestyle='--', label='tolerance 1%')
ax.set_xlabel('x [m]')
ax.set_ylabel('Relative error |B_ode - B_ref| / |B_ref|')
ax.set_title('Relative error vs closed form')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
out_path = os.path.join(os.path.dirname(__file__), 'bimoment_comparison.png')
plt.savefig(out_path, dpi=150, bbox_inches='tight')
print(f"Saved: {out_path}")

# Print summary for report
print(f"\nSummary:")
print(f"  lam = {lam:.6f} 1/m")
print(f"  lamL = {lamL:.6f}")
for x_p, name in zip(probe_x, probe_names):
    B_ref = B0 * np.cosh(lam * (L - x_p)) / np.cosh(lamL)
    B_got = np.interp(x_p, x_ode, B_ode)
    err = abs(B_got - B_ref) / abs(B_ref)
    print(f"  {name}: ref={B_ref:.6f}, got={B_got:.6f}, err={err:.2e}")
