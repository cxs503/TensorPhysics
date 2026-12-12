#!/usr/bin/env python3
"""Benchmark: Simply-supported Timoshenko beam natural frequencies.

FEM eigenvalues (shear-flexible Timoshenko beam element) vs the closed-form
shear-deformation formula of Timoshenko (1921).

Reference (rotary inertia neglected):
    omega_n = (n*pi/L)^2 * sqrt(EI/rhoA) / sqrt(1 + (n*pi/L)^2 * EI/(kappa*G*A))

The FEM reuses the standard two-node shear-flexible Timoshenko element
(phi = 12 EI/(kappa G A L_e^2)) with the consistent mass matrix (translational
+ rotary inertia) implemented in
``tensorphysics.hull_hydroelastic.timoshenko``.  Simply-supported boundary
conditions pin the transverse displacement at both ends (w(0)=w(L)=0); the
section rotation is free (pinned support, zero moment).

Usage:
    python benchmarks/TP-TIMOSHENKO-FREQ/run.py --n_elem 80 --n_modes 3
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# --- path bootstrap: run from anywhere inside the worktree -----------------
_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from tensorphysics.hull_hydroelastic.timoshenko import (  # noqa: E402
    BeamProperties,
    TimoshenkoBeam,
)

# ---------------------------------------------------------------------------
# Case parameters (from case.json / design sheet)
# ---------------------------------------------------------------------------

CASE = {
    "A": 0.0001,
    "E": 210000000000.0,
    "G": 80769230769.23,
    "I": 1e-08,
    "L": 1.0,
    "nu": 0.3,
    "rho": 7850.0,
    "kappa": 0.8333333333,
    "n_elem": [20, 40, 80, 160],
    "n_modes": 3,
}

#: Closed-form reference (Timoshenko 1921, rotary inertia neglected).
REF_OMEGA = {1: 509.691, 2: 2029.44, 3: 4531.91}
REL_TOL = 0.01


# ---------------------------------------------------------------------------
# Closed-form reference
# ---------------------------------------------------------------------------


def closed_form_omega(n: int, p: dict) -> float:
    """``omega_n = (n pi/L)^2 sqrt(EI/rhoA) / sqrt(1 + (n pi/L)^2 EI/(kappa G A))``."""
    EI = p["E"] * p["I"]
    rhoA = p["rho"] * p["A"]
    kGA = p["kappa"] * p["G"] * p["A"]
    beta = (n * math.pi / p["L"]) ** 2
    return beta * math.sqrt(EI / rhoA) / math.sqrt(1.0 + beta * EI / kGA)


# ---------------------------------------------------------------------------
# FEM: simply-supported Timoshenko beam
# ---------------------------------------------------------------------------


def build_ss_beam(p: dict, n_elem: int) -> BeamProperties:
    """Uniform simply-supported Timoshenko beam (x in [0, L])."""
    n_nodes = int(n_elem) + 1
    x = np.linspace(0.0, p["L"], n_nodes)
    EI = np.full(n_nodes, p["E"] * p["I"])
    GAs = np.full(n_nodes, p["kappa"] * p["G"] * p["A"])
    m = np.full(n_nodes, p["rho"] * p["A"])
    rI = np.full(n_nodes, p["rho"] * p["I"])
    return BeamProperties(x=x, EI=EI, GAs=GAs, m=m, rI=rI)


def _whitened_eigh(K: np.ndarray, M: np.ndarray) -> np.ndarray:
    """``K phi = lam M phi`` via Cholesky whitening (ascending eigenvalues).

    Same reduction as the production kernel (avoids the generalised LAPACK
    driver that aborts on the loong64 nodes); M is symmetric positive definite
    after the simply-supported constraints are applied.
    """
    M = 0.5 * (M + M.T)
    K = 0.5 * (K + K.T)
    low = np.linalg.cholesky(M)
    low_inv = np.linalg.inv(low)
    a = low_inv @ K @ low_inv.T
    a = 0.5 * (a + a.T)
    return np.linalg.eigvalsh(a)


def fem_ss_frequencies(p: dict, n_elem: int, n_modes: int) -> np.ndarray:
    """First ``n_modes`` natural frequencies [rad/s] of the SS Timoshenko beam.

    Reuses the element assembly of :class:`TimoshenkoBeam` (stiffness with the
    shear parameter ``phi``, consistent mass with rotary inertia) and applies
    the simply-supported constraints ``w(0)=w(L)=0`` by removing the two
    transverse-displacement DOFs.
    """
    beam = TimoshenkoBeam(build_ss_beam(p, n_elem))
    K = beam.stiffness
    M = beam.mass
    n_dof = K.shape[0]
    keep = np.ones(n_dof, dtype=bool)
    keep[0] = False            # w at node 0
    keep[n_dof - 2] = False    # w at node n_nodes-1
    K_ss = K[np.ix_(keep, keep)]
    M_ss = M[np.ix_(keep, keep)]
    lam = _whitened_eigh(K_ss, M_ss)
    lam = np.clip(lam, 0.0, None)
    return np.sqrt(lam[:n_modes])


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------


def _compare(ref: dict, got: np.ndarray, n_modes: int) -> tuple:
    """Per-mode relative errors; returns (rel_error, per_mode, all_pass)."""
    rel_error = {}
    per_mode = []
    all_pass = True
    for n in range(1, n_modes + 1):
        r = ref[n]
        g = float(got[n - 1])
        err = abs(g - r) / abs(r)
        rel_error[f"omega_{n}"] = float(err)
        per_mode.append(
            {
                "mode": n,
                "ref_rad_s": float(r),
                "fem_rad_s": g,
                "rel_error": float(err),
                "pass": bool(err <= REL_TOL),
            }
        )
        if err > REL_TOL:
            all_pass = False
    return rel_error, per_mode, all_pass


def run_benchmark(n_elem: int = 80, n_modes: int = 3) -> dict:
    """Run the main case and a mesh-convergence sweep over the case's n_elem list."""
    p = dict(CASE)
    p["n_elem"] = n_elem
    p["n_modes"] = n_modes

    # Closed-form reference (recomputed from the case parameters, not copied)
    ref = {n: closed_form_omega(n, p) for n in range(1, n_modes + 1)}

    # Main run
    got = fem_ss_frequencies(p, n_elem, n_modes)
    rel_error, per_mode, all_pass = _compare(ref, got, n_modes)

    # Convergence sweep over the case's n_elem list
    convergence = []
    for ne in CASE["n_elem"]:
        g = fem_ss_frequencies(p, ne, n_modes)
        _, _, _ = _compare(ref, g, n_modes)
        convergence.append(
            {
                "n_elem": ne,
                "fem_rad_s": {f"omega_{n}": float(g[n - 1]) for n in range(1, n_modes + 1)},
                "rel_error": {
                    f"omega_{n}": float(abs(g[n - 1] - ref[n]) / abs(ref[n]))
                    for n in range(1, n_modes + 1)
                },
            }
        )

    return {
        "n_elem": n_elem,
        "n_modes": n_modes,
        "ref_rad_s": {f"omega_{n}": float(ref[n]) for n in range(1, n_modes + 1)},
        "fem_rad_s": {f"omega_{n}": float(got[n - 1]) for n in range(1, n_modes + 1)},
        "rel_error": rel_error,
        "per_mode": per_mode,
        "convergence": convergence,
        "pass": all_pass,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Simply-supported Timoshenko beam benchmark")
    ap.add_argument("--n_elem", type=int, default=80, help="number of beam elements")
    ap.add_argument("--n_modes", type=int, default=3, help="number of modes")
    args = ap.parse_args()

    print(
        f"TP-TIMOSHENKO-FREQ: SS Timoshenko beam, n_elem={args.n_elem}, "
        f"n_modes={args.n_modes}"
    )
    results = run_benchmark(args.n_elem, args.n_modes)

    out_dir = Path(__file__).parent
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"results -> {out_dir / 'results.json'}")

    # Verdict (overwrite any stale file from a previous round)
    verdict = {
        "mission_id": "m31595",
        "round": 1,
        "verdict": "PASS" if results["pass"] else "FAIL",
        "ref": {f"omega_{n}": REF_OMEGA[n] for n in range(1, args.n_modes + 1)},
        "got": results["fem_rad_s"],
        "rel_error": results["rel_error"],
        "tolerance": {"rel_tol": REL_TOL, "quantity": "natural frequencies omega_n (n=1,2,3)"},
        "repro_cmd": f"python benchmarks/TP-TIMOSHENKO-FREQ/run.py --n_elem {args.n_elem} --n_modes {args.n_modes}",
        "artifacts": [
            "benchmarks/TP-TIMOSHENKO-FREQ/case.json",
            "benchmarks/TP-TIMOSHENKO-FREQ/run.py",
            "benchmarks/TP-TIMOSHENKO-FREQ/results.json",
        ],
        "notes": (
            "Reference values independently recomputed from the case parameters "
            "(omega_1=509.690955, omega_2=2029.440082, omega_3=4531.906794) and "
            "match the design sheet to <1e-4. FEM reuses the standard shear-flexible "
            "Timoshenko element of tensorphysics.hull_hydroelastic.timoshenko "
            "(consistent mass includes rotary inertia; the closed-form reference "
            "neglects it - the rotary contribution is <0.5% at n=3, inside the 1% "
            "tolerance). Simply-supported BCs pin w(0)=w(L)=0."
        ),
    }
    with open(out_dir / "verdict.json", "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"verdict -> {out_dir / 'verdict.json'}")
    print(f"VERDICT: {verdict['verdict']}")

    return 0 if results["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
