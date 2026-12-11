#!/usr/bin/env python3
"""FEM convergence study: Sneddon rigid flat circular punch - v2.

Tries different mesh families to find one with better convergence behavior.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from tensorphysics.ice_indentation.analytics import (
    sneddon_flat_punch_force,
    reduced_modulus,
)
from tensorphysics.ice_indentation.verification import flat_punch_fem_crosscheck

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
E_Pa = 1.0e9
nu = 0.3
a = 0.1          # punch radius (m)
delta = 0.001    # penetration (m)
half_width = 20.0 * a   # 2 m
height = 20.0 * a       # 2 m

# Analytic reference
F_analytic = sneddon_flat_punch_force(E_Pa, nu, a, delta)
E_star = reduced_modulus(E_Pa, nu)

print("=== Sneddon Flat Punch FEM Convergence Study v2 ===")
print(f"Analytic force P = {F_analytic:.6f} N")
print()

# --------------------------------------------------------------------------- #
# Test different mesh families
# --------------------------------------------------------------------------- #
mesh_families = {
    "original": [
        (10, 10, 4),
        (16, 16, 6),
        (24, 24, 8),
        (32, 32, 10),
    ],
    "finer_contact": [
        (12, 12, 4),
        (20, 20, 6),
        (30, 30, 8),
        (40, 40, 10),
    ],
    "uniform_refine": [
        (12, 12, 6),
        (20, 20, 10),
        (28, 28, 14),
        (36, 36, 18),
    ],
}

for family_name, dims_list in mesh_families.items():
    print(f"=== Family: {family_name} ===")
    runs = []
    for dims in dims_list:
        t0 = time.time()
        fem = flat_punch_fem_crosscheck(
            E_Pa, nu, a, delta,
            half_width=half_width, height=height,
            dims=dims,
            power=2.0,
        )
        t_solve = time.time() - t0
        runs.append({
            "dims": list(dims),
            "n_elem": int(fem["n_elem"]),
            "n_nodes": int(fem["n_nodes"]),
            "n_punch_nodes": int(fem["n_punch_nodes"]),
            "F_N": float(fem["force_N"]),
            "rel_error": float(fem["relative_error"]),
            "solve_time_s": float(t_solve),
        })
        print(f"  {dims}: F={fem['force_N']:.2f} N, rel_err={fem['relative_error']:.6f} "
              f"({fem['relative_error']*100:.4f}%), punch_nodes={fem['n_punch_nodes']}, "
              f"time={t_solve:.1f}s")
    
    # Convergence analysis
    errs = np.array([r["rel_error"] for r in runs], dtype=float)
    hs = np.array([half_width / (r["dims"][0] - 1) for r in runs], dtype=float)
    
    log_h = np.log(hs)
    log_e = np.log(np.maximum(errs, 1e-30))
    A = np.vstack([log_h, np.ones_like(log_h)]).T
    coeffs, _, _, _ = np.linalg.lstsq(A, log_e, rcond=None)
    p_order = float(coeffs[0])
    
    err_decreasing = bool(np.all(np.diff(errs) < 0))
    
    print(f"  Convergence order: {p_order:.4f}")
    print(f"  Error decreasing: {err_decreasing}")
    print(f"  Finest error: {errs[-1]:.6f} ({errs[-1]*100:.4f}%)")
    print()

print("=== Done ===")
