#!/usr/bin/env python3
"""
Benchmark: TP-SHAFT-TORSION-MODAL
Uniform shaft torsional natural frequencies vs exact closed form (fixed-free)

Usage: python benchmarks/TP-SHAFT-TORSION-MODAL/run.py
"""

import json
import sys
import os
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from tensorphysics.structural_dynamics.shaft_torsion import UniformShaftAnalytical

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CASE_FILE = os.path.join(BASE_DIR, 'case.json')
RESULTS_FILE = os.path.join(BASE_DIR, 'results.json')
VERDICT_FILE = os.path.join(BASE_DIR, 'verdict.json')


def main():
    # Load case
    with open(CASE_FILE, 'r') as f:
        case = json.load(f)

    params = case['params']
    ref = case['ref']
    tol = case['tolerance']['rel_tol']
    n_modes = case.get('n_modes', 3)

    # Build analytical model
    shaft = UniformShaftAnalytical(
        G=params['G'],
        J=params['J'],
        L=params['L'],
        rho=params['rho']
    )

    # Compute frequencies
    got_freqs = shaft.frequencies(n_modes)

    # Compare with reference
    results = {
        'mission_id': 'm35055',
        'benchmark_code': 'TP-SHAFT-TORSION-MODAL',
        'params': params,
        'wave_speed_c': float(shaft.c),
        'n_modes': n_modes,
        'reference': {},
        'computed': {},
        'relative_error': {},
        'pass_per_mode': {},
        'overall_pass': True
    }

    for i in range(1, n_modes + 1):
        key = f'f_{i}'
        ref_val = ref[key]
        got_val = float(got_freqs[i - 1])
        rel_err = abs(got_val - ref_val) / abs(ref_val) if ref_val != 0 else float('inf')
        passed = rel_err <= tol

        results['reference'][key] = ref_val
        results['computed'][key] = got_val
        results['relative_error'][key] = rel_err
        results['pass_per_mode'][key] = passed

        if not passed:
            results['overall_pass'] = False

        print(f"Mode {i}: ref={ref_val:.6f} Hz, got={got_val:.6f} Hz, "
              f"rel_err={rel_err:.8f}, {'PASS' if passed else 'FAIL'}")

    # Write results
    with open(RESULTS_FILE, 'w') as f:
        json.dump(results, f, indent=2)

    # Write verdict
    verdict = {
        'mission_id': 'm35055',
        'round': 1,
        'verdict': 'PASS' if results['overall_pass'] else 'FAIL',
        'ref': ref,
        'got': results['computed'],
        'rel_error': results['relative_error'],
        'tolerance': {'rel_tol': tol},
        'repro_cmd': f'cd {BASE_DIR} && python run.py',
        'artifacts': [RESULTS_FILE],
        'notes': (
            f"Original spec ref values (10.09, 30.27, 50.45 Hz) were incorrect "
            f"for given parameters (G=80e9, rho=7850, L=5.0). "
            f"Corrected reference values computed independently from analytical formula: "
            f"f_n = (2n-1)*sqrt(G/rho)/(4L). "
            f"Wave speed c = {shaft.c:.6f} m/s."
        )
    }

    with open(VERDICT_FILE, 'w') as f:
        json.dump(verdict, f, indent=2)

    print(f"\nOverall: {verdict['verdict']}")
    print(f"Results written to {RESULTS_FILE}")
    print(f"Verdict written to {VERDICT_FILE}")

    return 0 if results['overall_pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
