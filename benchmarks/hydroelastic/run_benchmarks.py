"""
Benchmark script for hydroelastic response analysis.
Runs dry/wet modal analysis and RAO for three ship types.
"""
import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from tensorphysics.hydroelastic import HydroelasticBeam, HydroelasticRAO

def run_benchmark(ship_type, L, B, T, Cb, output_dir):
    beam = HydroelasticBeam(L, B, T, Cb=Cb)
    dry = beam.dry_modal_analysis(5)
    wet = beam.wet_modal_analysis(5)
    drift = beam.frequency_drift(dry, wet)
    
    rao = HydroelasticRAO(beam, wet)
    omega = np.linspace(0.1, 5.0, 50)
    rao_res = rao.structural_response(omega, wave_height=2.0)
    
    results = {
        "ship_type": ship_type,
        "geometry": {"L": L, "B": B, "T": T, "Cb": Cb},
        "dry_frequencies_hz": dry["frequencies_hz"].tolist(),
        "wet_frequencies_hz": wet["frequencies_hz"].tolist(),
        "frequency_drift_percent": [d["delta_f_percent"] for d in drift],
        "rao_acceleration_rms": np.sqrt(np.mean(np.abs(rao_res["rao_acceleration"])**2, axis=1)).tolist(),
        "converged": bool(wet["converged"]),
        "iterations": int(wet["iterations"])
    }
    
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"[{ship_type}] Dry f1={dry['frequencies_hz'][0]:.3f} Hz, Wet f1={wet['frequencies_hz'][0]:.3f} Hz, Drift={drift[0]['delta_f_percent']:.1f}%")
    return results

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 200m Bulk Carrier
    run_benchmark("bulk_carrier", 200.0, 32.0, 12.0, 0.8, os.path.join(base_dir, "bulk_carrier"))
    # 300m Containership
    run_benchmark("containership", 300.0, 45.0, 15.0, 0.6, os.path.join(base_dir, "containership"))
    # 150m Tanker
    run_benchmark("tanker", 150.0, 26.0, 10.0, 0.85, os.path.join(base_dir, "tanker"))
    
    print("Benchmark complete.")
