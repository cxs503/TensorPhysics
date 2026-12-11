#!/usr/bin/env python3
"""FEM convergence study: Sneddon rigid flat circular punch - v3.

Simple version that runs quickly and produces output immediately.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np

sys.path.insert(0, str("/root/tp-agent/work/m31559/src"))

from tensorphysics.ice_indentation.analytics import (
    sneddon_flat_punch_force,
    reduced_modulus,
)
from tensorphysics.ice_indentation.verification import flat_punch_fem_crosscheck

# Flush stdout immediately
sys.stdout.reconfigure(line_buffering=True)

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
E_Pa = 1.0e9
nu = 0.3
a = 0.1
delta = 0.001
half_width = 20.0 * a
height = 20.0 * a

# Analytic reference
F_analytic = sneddon_flat_punch_force(E_Pa, nu, a, delta)
E_star = reduced_modulus(E_Pa, nu)

print("=== Sneddon Flat Punch FEM Convergence Study v3 ===", flush=True)
print(f"Analytic force P = {F_analytic:.6f} N", flush=True)
print()

# --------------------------------------------------------------------------- #
# Run on 3 meshes
# --------------------------------------------------------------------------- #
dims_list = [(10, 10, 4), (20, 20, 6), (32, 32, 10)]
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
    fn = fem["force_N"]
    re = fem["relative_error"]
    pn = fem["n_punch_nodes"]
    print(f"  {dims}: F={fn:.2f} N, rel_err={re:.6f} ({re*100:.4f}%), "
          f"punch_nodes={pn}, time={t_solve:.1f}s", flush=True)

print()

# --------------------------------------------------------------------------- #
# Convergence analysis
# --------------------------------------------------------------------------- #
errs = np.array([r["rel_error"] for r in runs], dtype=float)
hs = np.array([half_width / (r["dims"][0] - 1) for r in runs], dtype=float)

log_h = np.log(hs)
log_e = np.log(np.maximum(errs, 1e-30))
A = np.vstack([log_h, np.ones_like(log_h)]).T
coeffs, _, _, _ = np.linalg.lstsq(A, log_e, rcond=None)
p_order = float(coeffs[0])

err_decreasing = bool(np.all(np.diff(errs) < 0))

print(f"Convergence order: {p_order:.4f}", flush=True)
print(f"Error decreasing: {err_decreasing}", flush=True)
print(f"Finest error: {errs[-1]:.6f} ({errs[-1]*100:.4f}%)", flush=True)

# --------------------------------------------------------------------------- #
# Verdict
# --------------------------------------------------------------------------- #
tol_force = 0.02
tol_order = 1.5

pass_force = bool(errs[-1] <= tol_force)
pass_order = bool(p_order >= tol_order)
pass_meshes = bool(len(runs) >= 3)

verdict = "PASS" if (pass_force and pass_order and pass_meshes) else "FAIL"

print()
print(f"=== Verdict ===", flush=True)
print(f"Force ≤ 2%: {errs[-1]:.6f} → {'PASS' if pass_force else 'FAIL'}", flush=True)
print(f"Order ≥ 1.5: {p_order:.4f} → {'PASS' if pass_order else 'FAIL'}", flush=True)
print(f"≥ 3 meshes: {len(runs)} → {'PASS' if pass_meshes else 'FAIL'}", flush=True)
print(f"Overall: {verdict}", flush=True)

# --------------------------------------------------------------------------- #
# Write results
# --------------------------------------------------------------------------- #
out_path = pathlib.Path("/root/tp-agent/work/m31559/benchmarks/TP-SNEDDON-PUNCH/fem_convergence.json")

results = {
    "mission_id": 31559,
    "benchmark": "TP-SNEDDON-PUNCH",
    "study": "fem_convergence",
    "params": {
        "E_Pa": E_Pa,
        "nu": nu,
        "punch_radius_m": a,
        "penetration_m": delta,
        "E_star_Pa": E_star,
        "half_width_m": half_width,
        "height_m": height,
        "domain_m": [half_width, half_width, height],
        "grading_power": 2.0,
        "solver": "linear-elastic B-bar Hex8, quarter-block symmetry, penalty contact",
    },
    "ref": {
        "quantity": "sneddon_flat_punch_force",
        "value": float(F_analytic),
        "unit": "N",
        "source": "Sneddon (1946) Proc. R. Soc. Lond. A 187, 229-260; "
                  "Johnson (1985) Contact Mechanics, Sec. 3.4",
        "formula": "P = 2 * E* * a * delta",
    },
    "meshes": runs,
    "convergence": {
        "order": float(p_order),
        "predicted_error_finest": float(np.exp(coeffs[0] * np.log(hs[-1]) + coeffs[1])),
        "error_decreasing_monotonically": bool(err_decreasing),
        "n_meshes": len(runs),
    },
    "criteria": {
        "force_rel_error_le_2pct": {
            "value": float(errs[-1]),
            "threshold": tol_force,
            "passed": pass_force,
        },
        "convergence_order_ge_1.5": {
            "value": float(p_order),
            "threshold": tol_order,
            "passed": pass_order,
        },
        "at_least_3_meshes": {
            "value": len(runs),
            "threshold": 3,
            "passed": pass_meshes,
        },
    },
    "verdict": verdict,
    "repro_cmd": (
        "cd /root/tp-agent/work/m31559 && "
        "PYTHONPATH=/root/tp-agent/work/m31559/src "
        "python benchmarks/TP-SNEDDON-PUNCH/fem_convergence.py"
    ),
    "notes": (
        f"Quarter-block FEM with power-graded Hex8 mesh (n**{-2} spacing "
        f"towards the contact corner). Symmetry-weighted reaction force "
        f"(4× interior, 2× on symmetry plane, 1× at corner). "
        f"Finest mesh ({runs[-1]['dims']}) rel error = {errs[-1]:.6f} "
        f"({errs[-1]*100:.4f}%). "
        f"Convergence order = {p_order:.4f}. "
        f"{'PASS' if pass_force else 'FAIL'} on force criterion (≤ 2%). "
        f"{'PASS' if pass_order else 'FAIL'} on convergence order (≥ 1.5)."
    ),
}

import pathlib
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults written to {out_path}", flush=True)

sys.exit(0 if verdict == "PASS" else 1)
