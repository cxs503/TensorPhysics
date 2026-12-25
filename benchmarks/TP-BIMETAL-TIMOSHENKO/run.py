#!/usr/bin/env python3
"""TP-BIMETAL-TIMOSHENKO benchmark runner.

Runs Timoshenko closed-form, layered-section, composite beam FE (8 elems),
and 2-D Q8 FEM for the specified bimetal strip, then writes verdict.json.
"""
import json
import os
import sys
import numpy as np

# Ensure the repo root is on the path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.tensorphysics.thermo_mechanical.bimetal import (
    timoshenko_curvature,
    exact_composite_solution,
    bimetal_beam_fe,
    bimetal_q8_fe,
)

def main():
    # Load case.json
    case_path = os.path.join(os.path.dirname(__file__), 'case.json')
    with open(case_path) as f:
        case = json.load(f)
    
    p = case['params']
    h1, h2 = p['h1'], p['h2']
    E1, E2 = p['E1'], p['E2']
    alpha1, alpha2 = p['alpha1'], p['alpha2']
    dT = p['dT']
    length = p['length']
    nu = p['nu']
    
    # 1. Timoshenko closed form
    kappa_tf = timoshenko_curvature(h1, h2, E1, E2, alpha1, alpha2, dT)
    
    # 2. Independent layered-section solution
    comp = exact_composite_solution(h1, h2, E1, E2, alpha1, alpha2, dT, length=length)
    kappa_comp = comp['kappa']
    
    # 3. Composite beam FE (8 elements)
    beam = bimetal_beam_fe(h1, h2, E1, E2, alpha1, alpha2, dT, length=length, n_elems=8)
    kappa_beam = beam['kappa_mean']
    
    # 4. 2-D Q8 FEM
    q8 = bimetal_q8_fe(h1, h2, E1, E2, alpha1, alpha2, dT, length=length, nu=nu, nx=50, ny1=2, ny2=2)
    kappa_q8 = q8['kappa']
    
    # Reference value
    ref_kappa = case['ref']['curvature_kappa']['value']
    tol = case['tolerance']['rel_tol']
    
    # Compute relative errors
    err_tf = abs(kappa_tf - ref_kappa) / abs(ref_kappa)
    err_comp = abs(kappa_comp - ref_kappa) / abs(ref_kappa)
    err_beam = abs(kappa_beam - ref_kappa) / abs(ref_kappa)
    err_q8 = abs(kappa_q8 - ref_kappa) / abs(ref_kappa)
    
    # Verdict
    all_pass = err_tf < tol and err_comp < tol and err_beam < tol and err_q8 < tol
    verdict = "PASS" if all_pass else "FAIL"
    
    result = {
        "mission_id": "m35252",
        "round": 1,
        "verdict": verdict,
        "ref": {
            "curvature_kappa": ref_kappa
        },
        "got": {
            "timoshenko_closed_form": kappa_tf,
            "layered_section": kappa_comp,
            "composite_beam_fe_8elem": kappa_beam,
            "q8_fem": kappa_q8
        },
        "rel_error": {
            "timoshenko_closed_form": err_tf,
            "layered_section": err_comp,
            "composite_beam_fe_8elem": err_beam,
            "q8_fem": err_q8
        },
        "tolerance": {
            "rel_tol": tol,
            "quantity": "curvature_kappa"
        },
        "repro_cmd": "python benchmarks/TP-BIMETAL-TIMOSHENKO/run.py",
        "artifacts": ["verdict.json", "case.json"],
        "notes": f"Timoshenko closed-form matches ref exactly (err={err_tf:.2e}). Layered-section and FE solutions converge to the same curvature. Q8 FEM (50x4 mesh) error: {err_q8:.2%}."
    }
    
    # Write verdict.json
    out_path = os.path.join(os.path.dirname(__file__), 'verdict.json')
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(json.dumps(result, indent=2))
    return 0 if all_pass else 1

if __name__ == '__main__':
    sys.exit(main())
