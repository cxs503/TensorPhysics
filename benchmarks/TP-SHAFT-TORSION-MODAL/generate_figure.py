#!/usr/bin/env python3
"""Generate comparison figure for TP-SHAFT-TORSION-MODAL benchmark."""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(BASE_DIR, 'results.json')
FIGURE_FILE = os.path.join(BASE_DIR, 'comparison.png')

with open(RESULTS_FILE, 'r') as f:
    results = json.load(f)

modes = [1, 2, 3]
ref_vals = [results['reference'][f'f_{m}'] for m in modes]
got_vals = [results['computed'][f'f_{m}'] for m in modes]
errors = [results['relative_error'][f'f_{m}'] for m in modes]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Left: Frequency comparison bar chart
x = np.arange(len(modes))
width = 0.35
bars1 = ax1.bar(x - width/2, ref_vals, width, label='Reference (analytical)', color='#2196F3', alpha=0.8)
bars2 = ax1.bar(x + width/2, got_vals, width, label='Computed (TensorPhysics)', color='#FF9800', alpha=0.8)
ax1.set_xlabel('Mode Number')
ax1.set_ylabel('Natural Frequency [Hz]')
ax1.set_title('Torsional Natural Frequencies: Reference vs Computed')
ax1.set_xticks(x)
ax1.set_xticklabels([f'Mode {m}' for m in modes])
ax1.legend()
ax1.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar in bars1:
    height = bar.get_height()
    ax1.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', fontsize=8)
for bar in bars2:
    height = bar.get_height()
    ax1.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', fontsize=8)

# Right: Relative error
ax2.bar(x, errors, color='#4CAF50', alpha=0.8)
ax2.set_xlabel('Mode Number')
ax2.set_ylabel('Relative Error')
ax2.set_title('Relative Error vs Reference')
ax2.set_xticks(x)
ax2.set_xticklabels([f'Mode {m}' for m in modes])
ax2.grid(axis='y', alpha=0.3)
ax2.set_yscale('log')

# Add error value labels
for i, (bar, err) in enumerate(zip(ax2.patches, errors)):
    ax2.annotate(f'{err:.2e}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                xytext=(0, 3), textcoords="offset points", ha='center', fontsize=8)

plt.tight_layout()
plt.savefig(FIGURE_FILE, dpi=150, bbox_inches='tight')
plt.close()

print(f"Figure saved to {FIGURE_FILE}")
