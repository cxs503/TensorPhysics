import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, 'results.json')) as f:
    data = json.load(f)

# 1. Convergence History
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(data['convergence_history']['linear'], 'o-', label='Linear (R-S)', color='blue')
ax.plot(data['convergence_history']['exponential'], 's-', label='Exponential (exp)', color='red')
ax.axhline(y=4.0, color='blue', linestyle='--', alpha=0.5)
ax.axhline(y=2.0, color='red', linestyle='--', alpha=0.5)
ax.set_xlabel('Iteration')
ax.set_ylabel('Reliability Index (β)')
ax.set_title('FORM Convergence History')
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'convergence_plot.png'), dpi=150)
plt.close(fig)

# 2. Design Point & Limit State (Linear)
fig, ax = plt.subplots(figsize=(6, 4))
# Draw the limit state line g = R - S = 0 => S = R
R_vals = np.linspace(0, 500, 100)
S_vals = R_vals
ax.plot(R_vals, S_vals, 'k-', label='Limit State (g=0)')
# Design point
dp_x = data['form_linear']['design_point_x']
ax.plot(dp_x[0], dp_x[1], 'ro', markersize=10, label=f'Design Point ({dp_x[0]:.1f}, {dp_x[1]:.1f})')
# Mean point
mu_R, mu_S = data['params']['mu_R'], data['params']['mu_S']
ax.plot(mu_R, mu_S, 'ko', markersize=8, label=f'Mean ({mu_R}, {mu_S})')
ax.set_xlabel('Resistance R')
ax.set_ylabel('Load S')
ax.set_title('Linear Limit State & Design Point')
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'design_point_linear.png'), dpi=150)
plt.close(fig)

# 3. Monte Carlo vs FORM
fig, ax = plt.subplots(figsize=(6, 4))
mc_lin = data['monte_carlo']['linear']
mc_exp = data['monte_carlo']['exponential']
form_lin = data['form_linear']['beta']
form_exp = data['form_exponential']['beta']

ax.bar(['Linear', 'Exponential'], [form_lin, form_exp], color='blue', alpha=0.6, label='FORM')
ax.errorbar(['Linear', 'Exponential'], [mc_lin['beta'], mc_exp['beta']], 
            yerr=[mc_lin['std_error'], mc_exp['std_error']], fmt='ro', capsize=5, label='Monte Carlo')
ax.set_ylabel('Reliability Index (β)')
ax.set_title('FORM vs Monte Carlo Cross-Check')
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(HERE, 'mc_comparison.png'), dpi=150)
plt.close(fig)

print("Figures generated successfully.")
