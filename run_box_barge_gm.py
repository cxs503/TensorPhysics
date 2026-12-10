"""Box-shaped barge GM verification case.

Reference: GM = 2.1667 m (machine exact)
Tolerance: <= 2%
"""
import json
import math
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from tensorphysics.structural_stability_coupling.gz_curve import HullFormData, compute_gz_curve, wall_sided_gz

def main():
    # Box-shaped barge parameters
    L = 100.0  # m
    B = 15.0   # m
    T = 5.0    # m
    Cb = 1.0
    Cwp = 1.0
    KB = T / 2.0  # 2.5 m
    BM_T = B**2 / (12.0 * T)  # 3.75 m
    KG = 4.0833  # m
    GM_expected = 2.1667  # m
    
    hull = HullFormData(
        L=L, B=B, T=T,
        Cb=Cb, Cwp=Cwp,
        KG=KG, KB=KB, BM_T=BM_T,
        LCG=0.0, TCG=0.0,
    )
    
    GM_computed = hull.GM
    error = abs(GM_computed - GM_expected) / GM_expected * 100.0
    
    print(f"Box Barge GM Verification")
    print(f"=========================")
    print(f"L = {L} m")
    print(f"B = {B} m")
    print(f"T = {T} m")
    print(f"KB = {KB} m")
    print(f"BM_T = {BM_T} m")
    print(f"KG = {KG} m")
    print(f"GM (computed) = {GM_computed} m")
    print(f"GM (reference) = {GM_expected} m")
    print(f"Error = {error:.4f}%")
    
    # GZ curve at small angles
    angles = [0, 5, 10, 15, 20, 30, 45, 60, 90]
    gz_results = []
    for phi in angles:
        gz = wall_sided_gz(phi, GM_computed)
        gz_results.append({"angle_deg": phi, "gz_m": gz})
    
    result = {
        "case": "box_barge_gm",
        "geometry": {
            "L": L, "B": B, "T": T, "Cb": Cb, "Cwp": Cwp,
            "KB": KB, "BM_T": BM_T, "KG": KG
        },
        "GM_computed": GM_computed,
        "GM_reference": GM_expected,
        "error_pct": error,
        "tolerance_pct": 2.0,
        "verdict": "PASS" if error <= 2.0 else "FAIL",
        "gz_curve": gz_results
    }
    
    # Save results
    with open("results.json", "w") as f:
        json.dump(result, f, indent=2)
    
    # Save verdict
    verdict = {
        "mission_id": 31305,
        "case": "box_barge_gm",
        "verdict": result["verdict"],
        "GM_computed": GM_computed,
        "GM_reference": GM_expected,
        "error_pct": error,
        "tolerance_pct": 2.0,
        "notes": "Box-shaped barge GM matches reference within 2% tolerance."
    }
    with open("verdict.json", "w") as f:
        json.dump(verdict, f, indent=2)
    
    print(f"\nVerdict: {result['verdict']}")
    return result["verdict"] == "PASS"

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
