#!/usr/bin/env python3
"""Benchmark runner for TP-RIDGE-CONSOLIDATE.

Runs the ice ridge consolidation benchmark and outputs results.json.
"""

import json
import math
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from tensorphysics.ice_mechanics.ridge_consolidation import (
    keel_properties,
    stefan_number,
    stefan_constant,
    quasi_steady_constant,
    consolidation_state,
)
from tensorphysics.ice_contact.stefan import neumann_lambda


def run_benchmark():
    # Load case
    case_path = os.path.join(os.path.dirname(__file__), 'case.json')
    with open(case_path, 'r') as f:
        case = json.load(f)

    params = case['params']
    ref = case['ref']
    tolerance = case['tolerance']

    # Extract parameters
    porosity = params['porosity']
    salinity = params['salinity_g_per_kg']
    air_temperature = params['air_temperature_C']
    t_s = params['t_s']
    keel_depth = params['keel_depth_m']

    # Compute keel properties
    props = keel_properties(porosity=porosity, salinity=salinity)

    # Compute Stefan number
    delta_t = props.freezing_point - air_temperature
    ste = stefan_number(delta_t, props)

    # Compute Stefan constant (exact)
    kc = stefan_constant(ste)

    # Compute quasi-steady constant
    kc_qs = quasi_steady_constant(ste)

    # Compute ratio
    ratio = kc / kc_qs

    # Compute consolidated thickness
    h_c = kc * math.sqrt(props.kappa_eff * t_s)

    # Also compute via consolidation_state for verification
    state = consolidation_state(t_s, keel_depth=keel_depth, air_temperature=air_temperature, porosity=porosity, salinity=salinity)
    h_c_state = state.h_consolidated

    # Results
    results = {
        "Ste": ste,
        "kc_exact": kc,
        "kc_quasi_steady": kc_qs,
        "ratio_kc": ratio,
        "h_c": h_c,
        "h_c_state": h_c_state,
        "kappa_eff": props.kappa_eff,
        "delta_t": delta_t,
        "freezing_point": props.freezing_point,
    }

    # Save results
    results_path = os.path.join(os.path.dirname(__file__), 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {results_path}")
    print(f"h_c: {h_c}")
    print(f"h_c_state: {h_c_state}")
    print(f"ratio: {ratio}")

    return results


if __name__ == '__main__':
    run_benchmark()
