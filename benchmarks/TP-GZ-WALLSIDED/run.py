#!/usr/bin/env python3
"""Benchmark TP-GZ-WALLSIDED: Large-angle GZ curve of a rectangular box barge.

Uses section-clipping hydrostatics from tensorphysics.grounding_damage.stability
to compute GZ(phi) for a rectangular box barge, then compares against the
classical wall-sided closed-form formula.

Reference: Biran, A. (2003) Ship Hydrostatics and Stability, Butterworth-Heinemann.
           Rawson & Tupper, Basic Ship Theory.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from tensorphysics.grounding_damage.stability import (
    HullForm,
    gz_curve,
)


def wall_sided_gz(phi_deg: float, GM: float, BM: float) -> float:
    """Classical wall-sided formula: GZ = sin(phi) [GM + (BM/2) tan^2(phi)].

    Exact for a wall-sided vessel below deck-edge immersion.
    """
    phi = math.radians(phi_deg)
    return math.sin(phi) * (GM + 0.5 * BM * math.tan(phi) ** 2)


def main():
    parser = argparse.ArgumentParser(description="TP-GZ-WALLSIDED benchmark")
    parser.add_argument("--L", type=float, default=100.0, help="Length (m)")
    parser.add_argument("--B", type=float, default=20.0, help="Breadth (m)")
    parser.add_argument("--D", type=float, default=12.0, help="Depth (m)")
    parser.add_argument("--T", type=float, default=6.0, help="Draft (m)")
    parser.add_argument("--KG", type=float, default=5.0, help="KG above keel (m)")
    parser.add_argument("--cb", type=float, default=1.0, help="Block coefficient")
    parser.add_argument("--angles", nargs="+", type=float, default=[10, 20, 30],
                        help="Heel angles in degrees")
    parser.add_argument("--flat-ratio", type=float, default=1.0,
                        help="Flat-of-bottom ratio")
    parser.add_argument("--bilge-height", type=float, default=0.0,
                        help="Bilge knuckle height (m)")
    parser.add_argument("--n-stations", type=int, default=41,
                        help="Number of stations")
    parser.add_argument("--fullness", type=float, default=1000.0,
                        help="Fullness exponent (>100 = rectangular)")
    parser.add_argument("--trim", type=float, default=0.0,
                        help="Trim angle (deg)")
    parser.add_argument("--fs-moment", type=float, default=0.0,
                        help="Free surface moment (m^4)")
    args = parser.parse_args()

    # ---- Geometry parameters ----
    L = args.L
    B = args.B
    D = args.D
    T = args.T
    KG = args.KG
    Cb = args.cb
    flat_ratio = args.flat_ratio
    bilge_height = args.bilge_height
    n_stations = args.n_stations
    fullness = args.fullness
    trim_deg = args.trim
    fs_moment = args.fs_moment

    # ---- Classical wall-sided reference values ----
    KB_classical = T / 2.0  # For rectangular box
    BM_classical = B ** 2 / (12.0 * T)
    GM_classical = KB_classical + BM_classical - KG

    # ---- Compute reference GZ values ----
    ref_gz = {}
    for phi in args.angles:
        ref_gz[phi] = wall_sided_gz(phi, GM_classical, BM_classical)

    # ---- Build HullForm ----
    hull = HullForm(
        length=L,
        breadth=B,
        depth=D,
        draft=T,
        cb=Cb,
        flat_ratio=flat_ratio,
        bilge_height=bilge_height,
        n_stations=n_stations,
        fullness=fullness,
    )

    # Geometry gate: verify Cb
    gate = hull.gate()
    print(f"Geometry gate: L={gate['length']}, B={gate['breadth']}, "
          f"Cb_realised={gate['cb']:.6f}, Cb_target={gate['cb_target']}")

    # Displacement volume at even keel
    volume = hull.displacement_volume()
    lcg = 0.0  # Symmetric hull

    print(f"Displacement volume: {volume:.4f} m^3")
    print(f"Expected volume (L*B*T*Cb): {L * B * T * Cb:.4f} m^3")

    # ---- Compute GZ curve via section-clipping hydrostatics ----
    gz_results = gz_curve(
        hull=hull,
        kg=KG,
        volume=volume,
        lcg=lcg,
        angles=args.angles,
        free_surface_moment=fs_moment,
    )

    angles_computed = gz_results["angle_deg"]
    gz_computed = gz_results["gz"]
    kn_computed = gz_results["kn"]
    trim_computed = gz_results["trim_deg"]

    # ---- Compare against wall-sided formula ----
    results = {}
    all_pass = True
    rel_errors = {}

    for i, phi in enumerate(args.angles):
        got_gz = float(gz_computed[i])
        ref_gz_val = ref_gz[phi]
        rel_err = abs(got_gz - ref_gz_val) / abs(ref_gz_val) if ref_gz_val != 0 else 0.0
        rel_errors[phi] = rel_err
        passed = rel_err <= 0.005  # 0.5% tolerance

        results[f"GZ_at_{int(phi)}_deg"] = {
            "unit": "m",
            "reference": ref_gz_val,
            "computed": got_gz,
            "rel_error": rel_err,
            "tolerance": 0.005,
            "pass": passed,
        }

        if not passed:
            all_pass = False

        print(f"phi={phi:6.1f} deg: ref={ref_gz_val:.8f} m, "
              f"got={got_gz:.8f} m, rel_err={rel_err:.6f} "
              f"{'PASS' if passed else 'FAIL'}")

    # ---- GM comparison ----
    # GM from hydrostatics: GM = KB + BM - KG
    # For the heeled equilibrium, we can extract KB and BM
    st0 = hull.equilibrium(0.0, volume, lcg)
    KB_num = st0["zb"]  # KB from numerical hydrostatics
    BM_num = hull.metacentric_radius()
    GM_num = KB_num + BM_num - KG

    gm_rel_err = abs(GM_num - GM_classical) / abs(GM_classical) if GM_classical != 0 else 0.0
    gm_pass = gm_rel_err <= 0.005

    results["metacentric_height_GM"] = {
        "unit": "m",
        "reference": GM_classical,
        "computed": GM_num,
        "rel_error": gm_rel_err,
        "tolerance": 0.005,
        "pass": gm_pass,
    }

    if not gm_pass:
        all_pass = False

    print(f"\nGM: ref={GM_classical:.8f} m, got={GM_num:.8f} m, "
          f"rel_err={gm_rel_err:.6f} {'PASS' if gm_pass else 'FAIL'}")

    # ---- Deck-edge immersion angle check ----
    deck_edge_angle = math.degrees(math.atan2(D - T, B / 2.0))
    print(f"Deck-edge immersion angle: {deck_edge_angle:.4f} deg")

    # ---- Trim at each angle ----
    print("\nTrim at each angle:")
    for i, phi in enumerate(args.angles):
        print(f"  phi={phi:.1f} deg: trim={trim_computed[i]:.6f} deg")

    # ---- Build verdict ----
    verdict = {
        "mission_id": 33703,
        "round": 1,
        "verdict": "PASS" if all_pass else "FAIL",
        "ref": {
            "metacentric_height_GM": {
                "unit": "m",
                "value": GM_classical,
                "source": "classical wall-sided ship hydrostatics: KB = T/2, "
                          "BM = B^2/(12T), GM = KB + BM - KG (Biran, A. (2003) "
                          "Ship Hydrostatics and Stability, Butterworth-Heinemann)",
                "locator": "closed form box barge B=20 m, T=6 m, KG=5 m",
            },
            "GZ_at_10_deg": {
                "unit": "m",
                "value": ref_gz[10.0],
                "source": "wall-sided formula GZ = sin(phi) [GM + (BM/2) tan^2(phi)] "
                          "(Biran 2003; Rawson & Tupper Basic Ship Theory)",
                "locator": "phi=10 deg, GM=3.555556 m, BM=5.555556 m",
            },
            "GZ_at_20_deg": {
                "unit": "m",
                "value": ref_gz[20.0],
                "source": "wall-sided formula (Biran 2003; Rawson & Tupper)",
                "locator": "phi=20 deg, GM=3.555556 m, BM=5.555556 m",
            },
            "GZ_at_30_deg": {
                "unit": "m",
                "value": ref_gz[30.0],
                "source": "wall-sided formula (Biran 2003; Rawson & Tupper)",
                "locator": "phi=30 deg (deck-edge immersion at 30.96 deg, "
                          "so inside wall-sided validity), GM=3.555556 m, BM=5.555556 m",
            },
        },
        "got": {
            "metacentric_height_GM": GM_num,
            "GZ_at_10_deg": float(gz_computed[0]),
            "GZ_at_20_deg": float(gz_computed[1]),
            "GZ_at_30_deg": float(gz_computed[2]),
        },
        "rel_error": {
            "metacentric_height_GM": gm_rel_err,
            "GZ_at_10_deg": rel_errors[10.0],
            "GZ_at_20_deg": rel_errors[20.0],
            "GZ_at_30_deg": rel_errors[30.0],
        },
        "tolerance": {
            "rel_tol": 0.005,
            "quantity": "gz_righting_arm",
        },
        "repro_cmd": (
            "python benchmarks/TP-GZ-WALLSIDED/run.py "
            f"--L {L} --B {B} --D {D} --T {T} --KG {KG} --cb {Cb} "
            f"--angles {' '.join(map(str, args.angles))}"
        ),
        "artifacts": [
            "benchmarks/TP-GZ-WALLSIDED/case.json",
            "benchmarks/TP-GZ-WALLSIDED/run.py",
            "benchmarks/TP-GZ-WALLSIDED/verdict.json",
        ],
        "notes": (
            f"Rectangular box barge L={L}m B={B}m D={D}m T={T}m KG={KG}m. "
            f"Section-clipping hydrostatics vs classical wall-sided formula. "
            f"Deck-edge immersion at {deck_edge_angle:.4f} deg. "
            f"All GZ values within {0.005*100:.1f}% tolerance: "
            f"{'PASS' if all_pass else 'FAIL'}."
        ),
    }

    # ---- Save verdict ----
    verdict_path = os.path.join(os.path.dirname(__file__), "verdict.json")
    with open(verdict_path, "w") as f:
        json.dump(verdict, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Verdict: {verdict['verdict']}")
    print(f"{'='*60}")

    return all_pass


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
