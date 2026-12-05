import sys
import json
import math
import numpy as np

# Add TensorPhysics to path
sys.path.insert(0, 'src')

from tensorphysics.slamming.similarity_impact import SelfSimilarWedgeImpact

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--beta', type=float, default=30.0)
    parser.add_argument('--V', type=float, default=1.0)
    parser.add_argument('--t', type=float, default=1.0)
    args = parser.parse_args()

    # Create the model
    model = SelfSimilarWedgeImpact(beta_deg=args.beta, mode='velocity', speed=args.V)
    
    # Calculate wetted half-width (Wagner)
    c_wagner = model.wetted_half_width(args.t)
    
    # Calculate waterline half-width (von Karman)
    c_von_karman = model.waterline_half_width(args.t)
    
    # Calculate ratio
    ratio_got = c_wagner / c_von_karman
    
    # Reference value
    ref_value = math.pi / 2.0
    
    # Relative error
    rel_error = abs(ratio_got - ref_value) / ref_value
    
    # Verdict
    verdict = "PASS" if rel_error < 0.02 else "FAIL"
    
    results = {
        "beta_deg": args.beta,
        "V_ms": args.V,
        "t_s": args.t,
        "c_wagner": c_wagner,
        "c_von_karman": c_von_karman,
        "ratio_got": ratio_got,
        "ref_value": ref_value,
        "rel_error": rel_error,
        "verdict": verdict
    }
    
    # Save results
    with open('results.json', 'w') as f:
        json.dump(results, f, indent=2)
        
    # Save verdict
    verdict_json = {
        "mission_id": "m30252",
        "round": 1,
        "verdict": verdict,
        "ref": {
            "quantity": "wagner_over_karman_width_ratio",
            "value": ref_value,
            "source": "Wagner (1932), von Karman (1929)"
        },
        "got": {
            "quantity": "wagner_over_karman_width_ratio",
            "value": ratio_got
        },
        "rel_error": {
            "quantity": "wagner_over_karman_width_ratio",
            "value": rel_error
        },
        "tolerance": {
            "rel_tol": 0.02,
            "quantity": "wagner_over_karman_width_ratio"
        },
        "repro_cmd": "python benchmarks/TP-SLAMMING-WAGNER/run.py --beta 30 --V 1 --t 1",
        "artifacts": ["results.json"],
        "notes": "Self-similar wedge water entry. Wagner wetted half-width c(t) = kappa V t. von Karman waterline U t / tan(beta). Ratio c_wagner/c_von_karman = pi/2."
    }
    
    with open('verdict.json', 'w') as f:
        json.dump(verdict_json, f, indent=2)
        
    print(f"Verdict: {verdict}")
    print(f"Ratio: {ratio_got}")
    print(f"Ref: {ref_value}")
    print(f"Rel Error: {rel_error}")

if __name__ == '__main__':
    main()
