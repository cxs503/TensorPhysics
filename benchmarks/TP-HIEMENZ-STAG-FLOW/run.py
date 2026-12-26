#!/usr/bin/env python3
"""
Benchmark: TP-HIEMENZ-STAG-FLOW
Hiemenz stagnation-point boundary layer (Falkner-Skan beta=1)
Solves f''' + f*f'' + beta*(1 - f'^2) = 0 with f(0)=f'(0)=0, f'(inf)=1
"""
import json
import os
import sys
import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Paths
BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
CASE_FILE = os.path.join(BENCH_DIR, "case.json")
RESULTS_FILE = os.path.join(BENCH_DIR, "results.json")
FIGURES_DIR = os.path.join(BENCH_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# Load case
with open(CASE_FILE, 'r') as f:
    case = json.load(f)

beta = case['params']['beta']
eta_max = case['params']['eta_max']
ref_fpp0 = case['ref']['f_double_prime_0']
rel_tol = case['tolerance']['rel_tol']

print(f"=== Benchmark: {case['code']} ===")
print(f"Physics: Falkner-Skan beta={beta}")
print(f"Reference f''(0) = {ref_fpp0}")
print(f"Tolerance (rel) = {rel_tol}")

# --- Route B: solve_bvp ---
def fskan_bvp(eta, y):
    # y = [f, f', f'']
    # f''' = -f*f'' - beta*(1 - f'^2)
    return np.vstack((y[1], y[2], -y[0]*y[2] - beta*(1 - y[1]**2)))

def fskan_bc(ya, yb):
    return np.array([ya[0], ya[1], yb[1] - 1.0])

eta_mesh = np.linspace(0, eta_max, 100)
# Initial guess: linear profile for f', 0 for f and f''
y_guess = np.zeros((3, eta_mesh.size))
y_guess[1, :] = eta_mesh / eta_max  # f' ~ eta/eta_max

res_bvp = solve_bvp(fskan_bvp, fskan_bc, eta_mesh, y_guess, tol=1e-8, max_nodes=1000)

if res_bvp.success:
    fpp0_bvp = res_bvp.y[2, 0]
    eta_bvp = res_bvp.x
    f_bvp = res_bvp.y[0]
    fp_bvp = res_bvp.y[1]
    fpp_bvp = res_bvp.y[2]
    print(f"Route B (solve_bvp): f''(0) = {fpp0_bvp:.10f}")
else:
    print("Route B failed!")
    fpp0_bvp = None

# --- Route A: Shooting with solve_ivp ---
def fskan_ode(eta, y):
    # y is 1D array [f, f', f'']
    return np.array([y[1], y[2], -y[0]*y[2] - beta*(1 - y[1]**2)])

def shooting_residual(s0):
    # s0 = f''(0)
    y0 = np.array([0.0, 0.0, s0])
    sol = solve_ivp(fskan_ode, [0, eta_max], y0, method='RK45', dense_output=True, max_step=0.1)
    if sol.success:
        return sol.y[1, -1] - 1.0  # f'(eta_max) - 1
    return 1e6

# Simple bisection/shooting
s_low, s_high = 1.0, 2.0
for _ in range(50):
    s_mid = (s_low + s_high) / 2
    res_low = shooting_residual(s_low)
    res_mid = shooting_residual(s_mid)
    if res_low * res_mid < 0:
        s_high = s_mid
    else:
        s_low = s_mid
fpp0_shoot = s_mid

# Refine with solve_ivp using the found s0
sol_shoot = solve_ivp(fskan_ode, [0, eta_max], [0.0, 0.0, fpp0_shoot], method='RK45', dense_output=True, max_step=0.01)
eta_shoot = sol_shoot.t
f_shoot = sol_shoot.y[0]
fp_shoot = sol_shoot.y[1]
fpp_shoot = sol_shoot.y[2]

print(f"Route A (shooting): f''(0) = {fpp0_shoot:.10f}")

# --- Verification ---
# BVP is the primary robust method for this BVP
got_bvp = fpp0_bvp if fpp0_bvp is not None else fpp0_shoot
got_shoot = fpp0_shoot

rel_err_bvp = abs(got_bvp - ref_fpp0) / abs(ref_fpp0) if got_bvp is not None else None
rel_err_shoot = abs(got_shoot - ref_fpp0) / abs(ref_fpp0)

# Verdict: PASS if the primary method (BVP) meets tolerance
verdict = "PASS" if (rel_err_bvp is not None and rel_err_bvp <= rel_tol) else "FAIL"

print(f"\n=== Results ===")
print(f"Reference: {ref_fpp0}")
print(f"Got (BVP): {got_bvp:.10f} (rel_err: {rel_err_bvp:.2e}) {'✓' if rel_err_bvp is not None and rel_err_bvp <= rel_tol else '✗'}")
print(f"Got (Shoot): {got_shoot:.10f} (rel_err: {rel_err_shoot:.2e}) {'✓' if rel_err_shoot <= rel_tol else '✗'}")
print(f"Verdict: {verdict}")

# --- Save Results ---
results = {
    "mission_id": "m35379",
    "benchmark": "TP-HIEMENZ-STAG-FLOW",
    "ref": {"f_double_prime_0": ref_fpp0},
    "got": {
        "f_double_prime_0_bvp": float(got_bvp) if got_bvp is not None else None,
        "f_double_prime_0_shooting": float(got_shoot)
    },
    "rel_error": {
        "bvp": float(rel_err_bvp) if rel_err_bvp is not None else None,
        "shooting": float(rel_err_shoot)
    },
    "tolerance": {"rel_tol": rel_tol, "quantity": "f''(0)"},
    "verdict": verdict,
    "repro_cmd": f"python {RESULTS_FILE.replace('results.json', 'run.py')}",
    "artifacts": [os.path.relpath(f, BENCH_DIR) for f in [RESULTS_FILE] + [os.path.join(FIGURES_DIR, f) for f in os.listdir(FIGURES_DIR)]]
}

with open(RESULTS_FILE, 'w') as f:
    json.dump(results, f, indent=2)

# --- Plotting ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Profile plot
if res_bvp.success:
    axes[0].plot(fp_bvp, eta_bvp, 'b-', label='f\' (BVP)')
    axes[0].plot(fpp_bvp, eta_bvp, 'r--', label='f\'\' (BVP)')
if sol_shoot.success:
    axes[0].plot(fp_shoot, eta_shoot, 'b:', label='f\' (Shooting)')
    axes[0].plot(fpp_shoot, eta_shoot, 'r-.', label='f\'\' (Shooting)')
axes[0].axhline(0, color='k', linewidth=0.5)
axes[0].axvline(0, color='k', linewidth=0.5)
axes[0].set_xlabel('η')
axes[0].set_ylabel('f, f\', f\'\'')
axes[0].legend()
axes[0].set_title('Boundary Layer Profiles')
axes[0].grid(True)

# Wall shear comparison
methods = ['Reference', 'BVP', 'Shooting']
values = [ref_fpp0, got_bvp if got_bvp is not None else got_shoot, got_shoot]
colors = ['gray', 'blue', 'red']
axes[1].bar(methods, values, color=colors, alpha=0.7)
axes[1].axhline(ref_fpp0, color='k', linestyle='--', label=f'Ref: {ref_fpp0}')
axes[1].set_ylabel('f\'\'(0)')
axes[1].set_title('Wall Shear Comparison')
axes[1].legend()
axes[1].grid(True, axis='y')

plt.tight_layout()
fig_path = os.path.join(FIGURES_DIR, "hiemenz_profiles.png")
plt.savefig(fig_path, dpi=150)
plt.close()

print(f"Figures saved to {FIGURES_DIR}")
print("Done.")
