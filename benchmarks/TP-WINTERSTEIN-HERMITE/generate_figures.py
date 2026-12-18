#!/usr/bin/env python3
"""Generate figures for TP-WINTERSTEIN-HERMITE benchmark."""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# Parameters
gamma3 = 0.5
gamma4 = 4.0
n_grid = 2001

# Add src to path
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from tensorphysics.non_gaussian_spectral.winterstein import (
    winterstein_hermite_transform,
)

# Create transform
tfm = winterstein_hermite_transform(gamma3, gamma4)

# Generate grid
u_grid = np.linspace(-4, 4, n_grid)
x_grid = tfm.forward(u_grid)
u_back = tfm.inverse(x_grid)

# Plot 1: Forward transform
plt.figure(figsize=(10, 6))
plt.plot(u_grid, x_grid, 'b-', label='x = h(u)')
plt.plot(u_grid, u_grid, 'r--', label='x = u (identity)')
plt.xlabel('u (Gaussian)')
plt.ylabel('x (Non-Gaussian)')
plt.title(f'Winterstein Transform: γ3={gamma3}, γ4={gamma4}')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/forward_transform.png', dpi=150)
plt.close()

# Plot 2: Round-trip error
plt.figure(figsize=(10, 6))
plt.plot(u_grid, u_grid - u_back, 'g-')
plt.xlabel('u (Gaussian)')
plt.ylabel('u - u_back (Round-trip error)')
plt.title(f'Round-trip Error: max = {np.max(np.abs(u_grid - u_back)):.2e}')
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/roundtrip_error.png', dpi=150)
plt.close()

print("Figures generated successfully.")
