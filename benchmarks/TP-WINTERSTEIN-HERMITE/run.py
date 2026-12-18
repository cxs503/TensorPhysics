#!/usr/bin/env python3
"""Benchmark runner for TP-WINTERSTEIN-HERMITE."""

import json
import sys
import os
import numpy as np

# Add src to path
# run.py is in benchmarks/TP-WINTERSTEIN-HERMITE/
# src is in src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from tensorphysics.non_gaussian_spectral.winterstein import (
    winterstein_hermite_transform,
    _compute_hermite_moments,
)

def run_benchmark():
    # Parameters from case.json
    gamma3 = 0.5
    gamma4 = 4.0
    n_quad = 80
    n_grid = 2001
    
    # Create transform
    tfm = winterstein_hermite_transform(gamma3, gamma4)
    
    # 1. Verify moments using Gauss-Hermite quadrature
    m1, m2, m3_raw, m4_raw = _compute_hermite_moments(tfm.c3, tfm.c4, n_quad)
    
    # Compute skewness and kurtosis from moments
    # Skewness = E[(x-mu)^3] / sigma^3. Since mean is 0 (symmetric transform for u~N(0,1) if c3=0, but here c3!=0)
    # Actually, for u~N(0,1), E[u]=0, E[u^2]=1, E[u^3]=0, E[u^4]=3.
    # The transform is x = u + c3(u^2-1) + c4(u^3-3u).
    # E[x] = E[u] + c3(E[u^2]-1) + c4(E[u^3]-3E[u]) = 0 + c3(1-1) + c4(0-0) = 0.
    # So mean is 0.
    # Variance = E[x^2] = m2.
    # Skewness = E[x^3] / (E[x^2])^(3/2) = m3_raw / m2^(3/2).
    # Kurtosis = E[x^4] / (E[x^2])^2 = m4_raw / m2^2.
    
    var = m2
    skewness = m3_raw / (var ** 1.5)
    kurtosis = m4_raw / (var ** 2)
    
    # 2. Verify round-trip error
    # Generate grid u in [-4, 4]
    u_grid = np.linspace(-4, 4, n_grid)
    x_grid = tfm.forward(u_grid)
    u_back = tfm.inverse(x_grid)
    
    roundtrip_max_error = np.max(np.abs(u_grid - u_back))
    
    # Results
    results = {
        "computed_skewness": float(skewness),
        "computed_kurtosis": float(kurtosis),
        "roundtrip_max_error": float(roundtrip_max_error),
        "gamma3_target": gamma3,
        "gamma4_target": gamma4,
        "n_quad": n_quad,
        "n_grid": n_grid,
        "c3": float(tfm.c3),
        "c4": float(tfm.c4),
    }
    
    # Print results
    print(json.dumps(results, indent=2))
    
    # Save results
    with open('results.json', 'w') as f:
        json.dump(results, f, indent=2)
        
    return results

if __name__ == '__main__':
    run_benchmark()
