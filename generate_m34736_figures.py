"""Generate figures and results for multi-body hydrodynamic interference verification.

This script generates:
1. Single-body resistance vs Fn curve
2. Interference resistance vs Fn curve
3. Interference resistance vs s/L curve
4. Interference wave field plot
5. Verification results table
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import sys
import json

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from tensorphysics.bem_interference import (
    run_interference_verification,
    run_interference_scan,
    run_spacing_decay,
    MultiBodyInterference,
    analytical_interference_check,
    michell_integral,
    wigley_iii_wave_resistance,
)
from tensorphysics.bem_freq.green_function import RHO_WATER, GRAVITY

# Output directory
output_dir = os.path.join(os.path.dirname(__file__), 'artifacts', 'm34736')
os.makedirs(output_dir, exist_ok=True)

# Hull parameters
L, B, T = 3.0, 0.5, 0.3125
rho, g = RHO_WATER, GRAVITY

# =============================================================================
# 1. Single-body resistance vs Fn
# =============================================================================
print("Generating single-body resistance vs Fn...")
Fn_values = np.linspace(0.1, 0.5, 20)
R_single_values = []
C_W_values = []
C_W_exp_values = []
C_W_exp_Fn = []

for Fn in Fn_values:
    result = wigley_iii_wave_resistance(Fn, L, B, T)
    R_single_values.append(result['R_W'])
    C_W_values.append(result['C_W'])
    if result['C_W_exp'] is not None:
        C_W_exp_values.append(result['C_W_exp'])
        C_W_exp_Fn.append(Fn)

fig, ax = plt.subplots(1, 1, figsize=(8, 6))
ax.plot(Fn_values, C_W_values, 'b-', label='Michell theory', linewidth=2)
if len(C_W_exp_Fn) > 0:
    ax.plot(C_W_exp_Fn, [c/1000 for c in C_W_exp_values], 'ro', label='Nakos (1990) exp.', markersize=6)
ax.set_xlabel('Froude number Fn', fontsize=12)
ax.set_ylabel('Wave-making resistance coefficient C_W', fontsize=12)
ax.set_title('Wigley III Single-Body Wave-Making Resistance', fontsize=14)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(output_dir, 'single_body_resistance.png'), dpi=150)
plt.close(fig)
print(f"  Saved: single_body_resistance.png")

# =============================================================================
# 2. Interference resistance vs Fn
# =============================================================================
print("Generating interference resistance vs Fn...")
sL = 0.5
s = sL * L
R_interf_values = []
R_total_values = []
interference_factor_values = []

for Fn in Fn_values:
    mb = MultiBodyInterference(L=L, B=B, T=T)
    dual = mb.dual_body_resistance(Fn, s)
    R_interf_values.append(dual['R_interf'])
    R_total_values.append(dual['R_total'])
    interference_factor_values.append(dual['R_interf'] / dual['R_single'])

fig, ax = plt.subplots(1, 1, figsize=(8, 6))
ax.plot(Fn_values, R_interf_values, 'g-', label='R_interf', linewidth=2)
ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
ax.set_xlabel('Froude number Fn', fontsize=12)
ax.set_ylabel('Interference resistance R_interf (N)', fontsize=12)
ax.set_title(f'Interference Resistance vs Fn (s/L={sL})', fontsize=14)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(output_dir, 'interference_vs_fn.png'), dpi=150)
plt.close(fig)
print(f"  Saved: interference_vs_fn.png")

# =============================================================================
# 3. Interference resistance vs s/L
# =============================================================================
print("Generating interference resistance vs s/L...")
Fn = 0.25
sL_values = np.linspace(0.1, 1.5, 30)
R_interf_spacing = []
R_single_spacing = []

for sL_t in sL_values:
    mb = MultiBodyInterference(L=L, B=B, T=T)
    dual = mb.dual_body_resistance(Fn, sL_t * L)
    R_interf_spacing.append(dual['R_interf'])
    R_single_spacing.append(dual['R_single'])

fig, ax = plt.subplots(1, 1, figsize=(8, 6))
ax.plot(sL_values, R_interf_spacing, 'm-', label='R_interf', linewidth=2)
ax.axhline(y=0, color='k', linestyle='--', alpha=0.5)
ax.set_xlabel('Normalized separation s/L', fontsize=12)
ax.set_ylabel('Interference resistance R_interf (N)', fontsize=12)
ax.set_title(f'Interference Resistance vs s/L (Fn={Fn})', fontsize=14)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(output_dir, 'interference_vs_sl.png'), dpi=150)
plt.close(fig)
print(f"  Saved: interference_vs_sl.png")

# =============================================================================
# 4. Interference wave field
# =============================================================================
print("Generating interference wave field...")
from tensorphysics.bem_interference.analytical_interference import MovingDoublet

Fn = 0.25
U = Fn * np.sqrt(g * L)
K = g / (U ** 2)
s = 0.5 * L

# Doublet strengths proportional to cross-sectional area
S_cross = B * T / 3.0  # Approximate cross-sectional area
mu = U * S_cross

body1 = MovingDoublet(strength=mu, x0=0.0, y0=-s/2, U=U)
body2 = MovingDoublet(strength=mu, x0=0.0, y0=s/2, U=U)

# Create grid
x = np.linspace(-2*L, 2*L, 200)
y = np.linspace(-2*L, 2*L, 200)
X, Y = np.meshgrid(x, y)

# Compute wave field
eta1 = body1.wave_elevation(X, Y)
eta2 = body2.wave_elevation(X, Y)
eta_total = eta1 + eta2
eta_interf = eta_total - eta1 - eta2  # Cross-term

fig, ax = plt.subplots(1, 1, figsize=(10, 8))
contour = ax.contourf(X, Y, eta_interf, levels=50, cmap='RdBu_r')
ax.contour(X, Y, eta_interf, levels=10, colors='k', alpha=0.3, linewidths=0.5)
ax.set_xlabel('x/L', fontsize=12)
ax.set_ylabel('y/L', fontsize=12)
ax.set_title(f'Interference Wave Field η_interf (Fn={Fn}, s/L=0.5)', fontsize=14)
plt.colorbar(contour, label='η_interf (m)')
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(output_dir, 'interference_wave_field.png'), dpi=150)
plt.close(fig)
print(f"  Saved: interference_wave_field.png")

# =============================================================================
# 5. Verification results table
# =============================================================================
print("Generating verification results...")
result = run_interference_verification(Fn=0.25, sL=0.5)

# Save results to JSON
def convert_numpy(obj):
    """Convert numpy types to Python types for JSON serialization."""
    if isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_numpy(item) for item in obj]
    else:
        return obj

results_json = {
    'Fn': float(result['Fn']),
    's/L': float(result['s/L']),
    'method': result['method'],
    'all_passed': bool(result['all_passed']),
    'criteria': {}
}

for key, value in result['criteria'].items():
    results_json['criteria'][key] = convert_numpy(value)

with open(os.path.join(output_dir, 'verification_results.json'), 'w') as f:
    json.dump(results_json, f, indent=2)
print(f"  Saved: verification_results.json")

# Print summary
print("\n=== Verification Summary ===")
print(f"Fn = {result['Fn']}")
print(f"s/L = {result['s/L']}")
print(f"All passed: {result['all_passed']}")
for key, value in result['criteria'].items():
    print(f"  {key}: {'PASS' if value['passed'] else 'FAIL'}")

print("\nAll figures and results generated successfully.")
