#!/usr/bin/env python3
"""Generate GZ curve figure for TP-GM-BOXBARGE benchmark report."""

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

from tensorphysics.structural_stability_coupling import (
    HullFormData,
    compute_gz_curve,
    wall_sided_gz,
)


def main():
    # Box barge parameters
    L, B, T, KG, Cb = 100.0, 20.0, 8.0, 6.0, 1.0
    KB = T / 2.0
    I_wp = L * B ** 3 / 12.0
    nabla = L * B * T * Cb
    BM_T = I_wp / nabla

    hull = HullFormData(
        L=L, B=B, T=T, Cb=Cb, Cwp=1.0,
        KG=KG, KB=KB, BM_T=BM_T,
    )

    # Compute GZ curve
    angles = np.arange(0, 91, 2.5)
    gz_numerical = compute_gz_curve(hull, angles_deg=angles.tolist(), method="numerical")
    gz_wall = np.array([wall_sided_gz(a, hull.GM) for a in angles])

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(angles, gz_numerical.gz_m, 'b-', linewidth=2, label='Numerical (waterplane integration)')
    ax.plot(angles, gz_wall, 'r--', linewidth=1.5, label='Wall-sided: GZ = GM·sin(φ)')

    # Mark GM point
    ax.axhline(y=hull.GM, color='g', linestyle=':', alpha=0.5, label=f'GM = {hull.GM:.4f} m')

    # Mark max GZ
    max_idx = np.argmax(gz_numerical.gz_m)
    ax.plot(angles[max_idx], gz_numerical.gz_m[max_idx], 'go', markersize=10,
            label=f'Max GZ = {gz_numerical.max_gz_m:.4f} m at {gz_numerical.max_gz_angle_deg:.1f}°')

    ax.set_xlabel('Heel Angle (degrees)', fontsize=12)
    ax.set_ylabel('Righting Arm GZ (m)', fontsize=12)
    ax.set_title(f'Box Barge GZ Curve (L={L}m, B={B}m, T={T}m, KG={KG}m)', fontsize=14)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 90)

    plt.tight_layout()
    fig_path = Path(__file__).resolve().parent.parent.parent / "artifacts" / "TP-GM-BOXBARGE_gz_curve.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(fig_path), dpi=150)
    print(f"Figure saved to {fig_path}")

    # Also save as base64 for report
    import base64
    with open(fig_path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode('ascii')
    print(f"Base64 length: {len(b64)}")

    plt.close(fig)


if __name__ == "__main__":
    main()
