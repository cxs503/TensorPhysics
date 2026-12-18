import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from tensorphysics.ice_mechanics.ridge_consolidation import (
    keel_properties,
    stefan_number,
    stefan_constant,
    quasi_steady_constant,
    consolidation_state,
    consolidation_history,
)

# Load case
case_path = os.path.join(os.path.dirname(__file__), '..', 'benchmarks', 'TP-RIDGE-CONSOLIDATE', 'case.json')
with open(case_path, 'r') as f:
    case = json.load(f)

params = case['params']
ref = case['ref']

porosity = params['porosity']
salinity = params['salinity_g_per_kg']
air_temperature = params['air_temperature_C']
keel_depth = params['keel_depth_m']
t_s = params['t_s']

# Compute keel properties
props = keel_properties(porosity=porosity, salinity=salinity)

# Compute consolidation history
times = np.linspace(0, t_s, 100)
states = consolidation_history(times, keel_depth=keel_depth, air_temperature=air_temperature, porosity=porosity, salinity=salinity)

h_c_values = [s.h_consolidated for s in states]

# Analytical solution
ste = stefan_number(props.freezing_point - air_temperature, props)
kc = stefan_constant(ste)
h_c_analytical = kc * np.sqrt(props.kappa_eff * times)

# Quasi-steady solution
kc_qs = quasi_steady_constant(ste)
h_c_qs = kc_qs * np.sqrt(props.kappa_eff * times)

# Plot
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(times / 86400, h_c_values, 'b-', label='TensorPhysics (exact)')
ax.plot(times / 86400, h_c_analytical, 'r--', label='Neumann similarity (analytical)')
ax.plot(times / 86400, h_c_qs, 'g:', label='Quasi-steady approximation')
ax.axhline(y=ref['consolidated_thickness_h_c']['value'], color='k', linestyle=':', alpha=0.5, label='Reference value')
ax.set_xlabel('Time (days)')
ax.set_ylabel('Consolidated thickness (m)')
ax.set_title('Ice Ridge Keel Consolidation Depth vs Time')
ax.legend()
ax.grid(True)

# Save plot
plot_path = os.path.join(os.path.dirname(__file__), '..', 'artifacts', 'TP-RIDGE-CONSOLIDATE', 'consolidation_curve.png')
os.makedirs(os.path.dirname(plot_path), exist_ok=True)
fig.savefig(plot_path)
plt.close(fig)

print(f"Plot saved to {plot_path}")
