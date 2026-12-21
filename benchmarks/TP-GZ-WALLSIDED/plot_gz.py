#!/usr/bin/env python3
"""Generate GZ curve comparison plot for TP-GZ-WALLSIDED benchmark."""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from tensorphysics.grounding_damage.stability import HullForm, gz_curve


def wall_sided_gz(phi_deg: float, GM: float, BM: float) -> float:
    phi = math.radians(phi_deg)
    return math.sin(phi) * (GM + 0.5 * BM * math.tan(phi) ** 2)


def main():
    L, B, D, T, KG = 100.0, 20.0, 12.0, 6.0, 5.0
    KB = T / 2.0
    BM = B ** 2 / (12.0 * T)
    GM = KB + BM - KG

    hull = HullForm(length=L, breadth=B, depth=D, draft=T, cb=1.0,
                    flat_ratio=1.0, bilge_height=0.0, n_stations=41, fullness=1000.0)
    volume = hull.displacement_volume()

    # Full GZ curve from 0 to 45 deg
    angles_full = np.linspace(0, 45, 91)
    gz_results = gz_curve(hull=hull, kg=KG, volume=volume, lcg=0.0,
                          angles=angles_full.tolist(), free_surface_moment=0.0)
    gz_num = gz_results["gz"]
    gz_ref = np.array([wall_sided_gz(phi, GM, BM) for phi in angles_full])

    # Plot
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Left: GZ curve comparison
    ax1.plot(angles_full, gz_num, 'b-', linewidth=2, label='Section-clipping hydrostatics')
    ax1.plot(angles_full, gz_ref, 'r--', linewidth=1.5, label='Wall-sided formula (exact)')
    ax1.axvline(x=math.degrees(math.atan2(D - T, B / 2.0)), color='gray',
                linestyle=':', alpha=0.7, label=f'Deck-edge ({math.degrees(math.atan2(D-T, B/2.0)):.1f}°)')
    ax1.axhline(y=GM, color='green', linestyle=':', alpha=0.5, label=f'GM={GM:.4f} m')
    ax1.set_xlabel('Heel angle (deg)')
    ax1.set_ylabel('Righting arm GZ (m)')
    ax1.set_title('GZ Curve: Section-clipping vs Wall-sided Formula')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Right: Relative error
    rel_err = np.abs(gz_num - gz_ref) / np.abs(gz_ref)
    rel_err[0] = 0  # Skip phi=0 where ref=0
    ax2.plot(angles_full[1:], rel_err[1:], 'b-', linewidth=2)
    ax2.axhline(y=0.005, color='red', linestyle='--', linewidth=1.5, label='Tolerance (0.5%)')
    ax2.set_xlabel('Heel angle (deg)')
    ax2.set_ylabel('Relative error')
    ax2.set_title('Relative Error: Numerical vs Analytical')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, max(rel_err[1:].max() * 5, 0.01))

    plt.tight_layout()
    plot_path = os.path.join(os.path.dirname(__file__), 'gz_curve_comparison.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {plot_path}")

    # Also save detailed results
    results_path = os.path.join(os.path.dirname(__file__), 'results.json')
    detailed = {
        "angles_deg": angles_full.tolist(),
        "gz_numerical": gz_num.tolist(),
        "gz_analytical": gz_ref.tolist(),
        "rel_error": rel_err.tolist(),
        "GM": GM,
        "BM": BM,
        "KB": KB,
    }
    with open(results_path, 'w') as f:
        json.dump(detailed, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
