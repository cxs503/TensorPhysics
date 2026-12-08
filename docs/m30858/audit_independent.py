#!/usr/bin/env python3
"""Independent R2 audit for BENCH-TP-MODAL-FREEFREE (mission m30858).

Independence guarantees (deliberately does NOT import the benchmark's run.py):
  1. Reference roots: cos(x) cosh(x) = 1 solved from scratch with mpmath at
     80-digit precision, bracketed between successive half-integer multiples
     of pi (the classical interlacing of the free-free beam roots).
  2. FEM "got": a from-scratch dense Hermite-beam assembly (numpy only)
     solved with scipy.linalg.eigh (dense LAPACK, a different code path than
     the benchmark's sparse ARPACK shift-invert), 200 elements, same
     parameters as the task spec.
  3. Tolerance: 1% relative on natural frequencies [Hz], per task spec.

Outputs docs/m30858/audit_independent.json.
"""

import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.linalg import eigh

OUT = Path(__file__).resolve().parent / "audit_independent.json"

# Task spec parameters (benchmarks/TP-MODAL-FREEFREE/case.json)
L = 150.0
EI = 1e12
M_PRIME = 50000.0
N_MODES = 4
REL_TOL = 0.01

# Tabulated reference (Timoshenko & Young, 4th ed., Table 2, p. 52)
TABULATED = [4.73004074, 7.85320462, 10.99560784, 14.13716549]


def find_roots(n_roots: int):
    """Roots of cos(x) cosh(x) = 1 via mpmath findroot, 80 digits.

    Robust approach: scan [0, 15] on a fine grid, collect every sign change
    of g(x) = cos(x) cosh(x) - 1, refine each with mpmath.findroot, and drop
    the trivial root at x = 0 (the rigid-body mode).  Returns the first
    ``n_roots`` non-trivial roots.  This is fully independent of any
    tabulated bracketing.
    """
    mp.mp.dps = 80
    g = lambda x: mp.cos(x) * mp.cosh(x) - 1
    N = 4000
    xs = [mp.mpf(i) * mp.mpf(15) / N for i in range(N + 1)]
    vals = [g(x) for x in xs]
    brackets = []
    for i in range(N):
        if vals[i] == 0:
            continue
        if vals[i] * vals[i + 1] < 0:
            brackets.append((xs[i], xs[i + 1]))
    roots = []
    for lo, hi in brackets:
        r = mp.findroot(g, (lo, hi))
        if abs(r) > 1e-30:  # drop the trivial x=0 root
            roots.append(r)
    roots.sort()
    return roots[:n_roots]


def main():
    roots_mp = find_roots(N_MODES)
    roots = [float(r) for r in roots_mp]

    # 1) reference check: tabulated vs independently solved roots
    ref_check = []
    for i, (tab, ind) in enumerate(zip(TABULATED, roots)):
        ref_check.append(
            {
                "mode": i + 1,
                "tabulated": tab,
                "independent_mpmath": ind,
                "rel_diff": abs(tab - ind) / ind,
            }
        )

    # 2) analytical frequencies from the INDEPENDENTLY solved roots
    scale = math.sqrt(EI / M_PRIME) / (2.0 * math.pi * L**2)
    ana = [r**2 * scale for r in roots]

    # 3) independent dense FEM
    n_el = 200
    Le = L / n_el
    n_nodes = n_el + 1
    ndof = 2 * n_nodes
    Ke = EI / Le**3 * np.array(
        [
            [12.0, 6.0 * Le, -12.0, 6.0 * Le],
            [6.0 * Le, 4.0 * Le**2, -6.0 * Le, 2.0 * Le**2],
            [-12.0, -6.0 * Le, 12.0, -6.0 * Le],
            [6.0 * Le, 2.0 * Le**2, -6.0 * Le, 4.0 * Le**2],
        ]
    )
    Me = M_PRIME * Le / 420.0 * np.array(
        [
            [156.0, 22.0 * Le, 54.0, -13.0 * Le],
            [22.0 * Le, 4.0 * Le**2, 13.0 * Le, -3.0 * Le**2],
            [54.0, 13.0 * Le, 156.0, -22.0 * Le],
            [-13.0 * Le, -3.0 * Le**2, -22.0 * Le, 4.0 * Le**2],
        ]
    )
    K = np.zeros((ndof, ndof))
    M = np.zeros((ndof, ndof))
    for e in range(n_el):
        d = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
        for i in range(4):
            for j in range(4):
                K[d[i], d[j]] += Ke[i, j]
                M[d[i], d[j]] += Me[i, j]

    # sanity: K and M symmetric, M positive definite
    assert np.allclose(K, K.T) and np.allclose(M, M.T)
    w2, _ = eigh(K, M)  # ascending eigenvalues of K phi = w2 M phi
    w2 = np.sort(w2)
    freqs = np.sqrt(np.maximum(w2, 0.0)) / (2.0 * math.pi)
    # free-free: two rigid-body modes at ~0; drop them
    flex = freqs[2 : 2 + N_MODES]

    # 4) comparison: independent FEM vs independent analytical reference
    comparisons = []
    for i in range(N_MODES):
        comparisons.append(
            {
                "mode": i + 1,
                "fem_independent_hz": float(flex[i]),
                "analytical_independent_hz": float(ana[i]),
                "rel_error": float(abs(flex[i] - ana[i]) / ana[i]),
                "pass": bool(abs(flex[i] - ana[i]) / ana[i] <= REL_TOL),
            }
        )

    # 5) cross-check against the benchmark's own rerun results.json
    bench = json.loads(
        (Path(__file__).resolve().parents[2] / "benchmarks" / "TP-MODAL-FREEFREE" / "results.json").read_text()
    )
    cross = []
    for i in range(N_MODES):
        f_bench = bench["fem_frequencies_hz"][i]
        f_ind = float(flex[i])
        cross.append(
            {
                "mode": i + 1,
                "benchmark_rerun_hz": f_bench,
                "independent_fem_hz": f_ind,
                "rel_diff": abs(f_bench - f_ind) / f_ind,
            }
        )

    out = {
        "mission_id": "m30858",
        "params": {"L_m": L, "EI_Nm2": EI, "mass_per_length_kg_m": M_PRIME, "n_modes": N_MODES, "n_elements": n_el},
        "ref_check": ref_check,
        "comparisons": comparisons,
        "cross_check_vs_benchmark_rerun": cross,
        "rel_tol": REL_TOL,
        "all_pass": all(c["pass"] for c in comparisons),
        "max_rel_error": max(c["rel_error"] for c in comparisons),
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
