"""Generate figures for multi-body hydrodynamic interference verification.

This script generates all figures needed for the paper-level report:
1. Single-body Wigley III C_W vs Fn
2. Interference resistance vs Fn (multiple s/L)
3. Interference resistance vs s/L (multiple Fn)
4. Interference wave height field
5. Tug-towed interference vs x_s/L
6. Verification criteria summary
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import os
import base64
from io import BytesIO

from tensorphysics.bem_interference import (
    MultiBodyInterference,
    run_interference_verification,
    run_interference_scan,
    run_spacing_decay,
    run_tug_towed_verification,
    dual_body_wave_resistance,
    tug_towed_interference,
    TugTowedConfiguration,
    MovingDoublet,
    interference_resistance,
    interference_wave_height,
)
from tensorphysics.bem_freq.green_function import RHO_WATER, GRAVITY
from tensorphysics.bem_freq.wigley import wigley_iii_wave_resistance

OUTPUT_DIR = '/root/tp-agent/work/m34510/artifacts/m34510'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save_figure(fig, name, dpi=150):
    """Save figure to PNG and return base64."""
    path = os.path.join(OUTPUT_DIR, f'{name}.png')
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    with open(path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


def figure_single_body_Cw():
    """Figure 1: Single-body Wigley III C_W vs Fn."""
    mb = MultiBodyInterference(L=3.0, B=0.5, T=0.3125)

    Fn_values = np.linspace(0.1, 0.5, 20)
    C_W_values = []
    R_values = []

    for Fn in Fn_values:
        result = mb.single_body_resistance(Fn)
        C_W_values.append(result['C_W'])
        R_values.append(result['R'])

    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = 'tab:blue'
    ax1.set_xlabel('Froude Number Fn', fontsize=12)
    ax1.set_ylabel('Wave-making Resistance Coefficient C_W', color=color, fontsize=12)
    ax1.plot(Fn_values, C_W_values, 'b-', linewidth=2, label='Michell Theory')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, alpha=0.3)

    # Add experimental data points (Nakos 1990)
    Nakos_data = {0.25: 0.52, 0.30: 1.15, 0.35: 1.85}
    exp_Fn = list(Nakos_data.keys())
    exp_CW = list(Nakos_data.values())
    ax2 = ax1.twinx()
    ax2.set_ylabel('Experimental C_W (Nakos 1990)', color='tab:red', fontsize=12)
    ax2.plot(exp_Fn, exp_CW, 'ro', markersize=8, label='Nakos (1990)')
    ax2.tick_params(axis='y', labelcolor=color)

    ax1.legend(loc='upper left', fontsize=10)
    ax2.legend(loc='upper right', fontsize=10)

    fig.suptitle('Single-body Wigley III Wave-making Resistance', fontsize=14, fontweight='bold')
    fig.tight_layout()

    return save_figure(fig, 'fig01_single_body_Cw')


def figure_interference_vs_Fn():
    """Figure 2: Interference resistance vs Fn (multiple s/L)."""
    mb = MultiBodyInterference(L=3.0, B=0.5, T=0.3125)

    Fn_values = np.linspace(0.1, 0.5, 20)
    sL_values = [0.2, 0.4, 0.6, 0.8, 1.0]
    colors = ['blue', 'green', 'red', 'purple', 'orange']

    fig, ax = plt.subplots(figsize=(10, 6))

    for sL, color in zip(sL_values, colors):
        R_interf_values = []
        for Fn in Fn_values:
            result = mb.dual_body_resistance(Fn, sL * 3.0)
            R_interf_values.append(result['R_interf'])

        ax.plot(Fn_values, R_interf_values, '-', color=color, linewidth=2,
                label=f's/L = {sL}')

    ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax.set_xlabel('Froude Number Fn', fontsize=12)
    ax.set_ylabel('Interference Resistance R_interf (N)', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_title('Dual-body Interference Resistance vs Froude Number', fontsize=14, fontweight='bold')

    return save_figure(fig, 'fig02_interference_vs_Fn')


def figure_interference_vs_spacing():
    """Figure 3: Interference resistance vs s/L (multiple Fn)."""
    mb = MultiBodyInterference(L=3.0, B=0.5, T=0.3125)

    sL_values = np.linspace(0.1, 2.0, 50)
    Fn_values = [0.15, 0.25, 0.35, 0.45]
    colors = ['blue', 'green', 'red', 'purple']

    fig, ax = plt.subplots(figsize=(10, 6))

    for Fn, color in zip(Fn_values, colors):
        R_interf_values = []
        for sL in sL_values:
            result = mb.dual_body_resistance(Fn, sL * 3.0)
            R_interf_values.append(result['R_interf'])

        ax.plot(sL_values, R_interf_values, '-', color=color, linewidth=2,
                label=f'Fn = {Fn}')

    ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax.set_xlabel('Normalized Separation s/L', fontsize=12)
    ax.set_ylabel('Interference Resistance R_interf (N)', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_title('Dual-body Interference Resistance vs Spacing', fontsize=14, fontweight='bold')

    return save_figure(fig, 'fig03_interference_vs_spacing')


def figure_interference_wave_field():
    """Figure 4: Interference wave height field."""
    mb = MultiBodyInterference(L=3.0, B=0.5, T=0.3125)

    Fn = 0.25
    s = 1.0  # s/L = 1/3

    # Create grid
    x = np.linspace(-5, 5, 100)
    y = np.linspace(-3, 3, 60)
    X, Y = np.meshgrid(x, y)

    # Compute wave field
    d1 = MovingDoublet(strength=1.0, U=Fn * np.sqrt(GRAVITY * 3.0), y0=-s/2)
    d2 = MovingDoublet(strength=1.0, U=Fn * np.sqrt(GRAVITY * 3.0), y0=s/2)
    field = interference_wave_height(d1, d2, X, Y)

    eta_total = field['eta_total']
    eta_interf = field['eta_interf']

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Total wave
    im1 = axes[0].contourf(X, Y, eta_total, levels=20, cmap='RdBu_r')
    axes[0].set_xlabel('x/L', fontsize=12)
    axes[0].set_ylabel('y/L', fontsize=12)
    axes[0].set_title('Total Wave Elevation η', fontsize=12)
    axes[0].set_aspect('equal')
    plt.colorbar(im1, ax=axes[0], label='η (m)')

    # Interference wave
    im2 = axes[1].contourf(X, Y, eta_interf, levels=20, cmap='RdBu_r')
    axes[1].set_xlabel('x/L', fontsize=12)
    axes[1].set_ylabel('y/L', fontsize=12)
    axes[1].set_title('Interference Wave η_interf', fontsize=12)
    axes[1].set_aspect('equal')
    plt.colorbar(im2, ax=axes[1], label='η_interf (m)')

    fig.suptitle(f'Wave Field at Fn={Fn}, s/L={s/3.0:.2f}', fontsize=14, fontweight='bold')
    fig.tight_layout()

    return save_figure(fig, 'fig04_interference_wave_field')


def figure_tug_towed_interference():
    """Figure 5: Tug-towed interference vs x_s/L."""
    Fn_values = np.linspace(0.1, 0.4, 20)
    x_sL_values = np.linspace(0.5, 5.0, 50)
    colors = ['blue', 'green', 'red', 'purple']

    fig, ax = plt.subplots(figsize=(10, 6))

    for Fn, color in zip(Fn_values, colors):
        R_interf_values = []
        for x_sL in x_sL_values:
            config = TugTowedConfiguration(
                tug_L=20.0, tug_B=6.0, tug_T=3.0,
                towed_L=100.0, towed_B=15.0, towed_T=5.0,
                x_s=x_sL * 20.0, Fn=Fn
            )
            result = tug_towed_interference(config)
            R_interf_values.append(result['R_interf'])

        ax.plot(x_sL_values, R_interf_values, '-', color=color, linewidth=2,
                label=f'Fn = {Fn}')

    ax.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    ax.set_xlabel('Normalized Longitudinal Spacing x_s/L', fontsize=12)
    ax.set_ylabel('Interference Resistance R_interf (N)', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_title('Tug-Towed Interference Resistance', fontsize=14, fontweight='bold')

    return save_figure(fig, 'fig05_tug_towed_interference')


def figure_verification_summary():
    """Figure 6: Verification criteria summary."""
    mb = MultiBodyInterference(L=3.0, B=0.5, T=0.3125)

    Fn_values = [0.15, 0.25, 0.35, 0.45]
    criteria_names = [
        'C1\nSingle\nResistance',
        'C2\nInterference\nSign',
        'C3\nInterference\nMagnitude',
        'C4\nSpacing\nDecay',
        'C5\nEnergy\nConservation',
        'C6\nDegradation',
        'C7\nSymmetry',
    ]

    results = []
    for Fn in Fn_values:
        result = mb.verify_criteria(Fn=Fn, sL=0.5)
        results.append(result)

    # Extract pass/fail for each criterion
    pass_counts = []
    criterion_keys = [
        'C1_single_resistance',
        'C2_interference_sign',
        'C3_interference_magnitude',
        'C4_spacing_decay',
        'C5_energy_conservation',
        'C6_degradation',
        'C7_symmetry',
    ]
    for i, name in enumerate(criteria_names):
        key = criterion_keys[i]
        passed = sum(1 for r in results if r['criteria'][key]['passed'])
        pass_counts.append(passed / len(results))

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(criteria_names))
    width = 0.6

    ax.bar(x, pass_counts, width, color='steelblue', edgecolor='black')
    ax.set_ylabel('Pass Rate', fontsize=12)
    ax.set_xlabel('Verification Criterion', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(criteria_names, fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.axhline(y=1.0, color='green', linestyle='--', alpha=0.5, label='Perfect')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    fig.suptitle('Verification Criteria Pass Rate (Fn=0.15, 0.25, 0.35, 0.45)',
                 fontsize=14, fontweight='bold')

    return save_figure(fig, 'fig06_verification_summary')


def generate_all_figures():
    """Generate all figures and save metadata."""
    figures = {}

    print("Generating Figure 1: Single-body C_W vs Fn...")
    figures['fig01_single_body_Cw'] = figure_single_body_Cw()

    print("Generating Figure 2: Interference vs Fn...")
    figures['fig02_interference_vs_Fn'] = figure_interference_vs_Fn()

    print("Generating Figure 3: Interference vs spacing...")
    figures['fig03_interference_vs_spacing'] = figure_interference_vs_spacing()

    print("Generating Figure 4: Interference wave field...")
    figures['fig04_interference_wave_field'] = figure_interference_wave_field()

    print("Generating Figure 5: Tug-towed interference...")
    figures['fig05_tug_towed_interference'] = figure_tug_towed_interference()

    print("Generating Figure 6: Verification summary...")
    figures['fig06_verification_summary'] = figure_verification_summary()

    # Save metadata
    metadata = {
        'figures': figures,
        'n_figures': len(figures),
    }

    with open(os.path.join(OUTPUT_DIR, 'figures_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Generated {len(figures)} figures in {OUTPUT_DIR}")
    return figures


if __name__ == '__main__':
    generate_all_figures()
