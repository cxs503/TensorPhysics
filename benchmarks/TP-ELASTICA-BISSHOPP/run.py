#!/usr/bin/env python
"""TP-ELASTICA-BISSHOPP — Cantilever beam large deflection (elastica).

Discrete-link FEM tip deflection vs Bisshopp-Drucker (1945) exact
elliptic-integral solution.

One-command reproduction:
    python benchmarks/TP-ELASTICA-BISSHOPP/run.py --theta_B 1.0 --n_elem 40

Flow
----
0) Independent reference check: recompute P_norm and delta/L from the
   defining singular integrals with mpmath at 50-digit precision (independent
   of the repo's Gauss-Legendre implementation). If the design ref disagrees
   with the independent value beyond 1e-9, the independent value is used and
   the discrepancy is recorded in verdict.notes.
1) Exact solution from the repo capability (ElasticaExact).
2) Discrete-link FEM (ElasticaFEMSolver) at the requested n_elem, driven by
   the exact load P(theta_B).
3) Per-quantity comparison, rel_error = |got-ref|/|ref|.
4) Emit results.json (zero hand-copy source for the report/verdict).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from tensorphysics.geometric_nonlinear import ElasticaExact, ElasticaFEMSolver  # noqa: E402

# Design reference values (from the benchmark proposal, machine-ingested).
DESIGN_REF = {
    "P_norm": 3.087002984429852,
    "delta_over_L": 0.6103717989245923,
}
DESIGN_REF_SOURCE = (
    "Bisshopp & Drucker (1945), Large deflection of cantilever beams, "
    "Q. Appl. Math. 3, 272-275, Table 1 (theta_B = 1.0)"
)
REL_TOL = 0.03  # on tip deflection delta/L (design tolerance)


def independent_reference(theta_B: float, dps: int = 50) -> dict:
    """Recompute the exact reference from the defining integrals with mpmath.

    I_L = int_0^{theta_B} dtheta / sqrt(sin(theta_B) - sin(theta))
    I_y = int_0^{theta_B} sin(theta) dtheta / sqrt(sin(theta_B) - sin(theta))
    P_norm = I_L^2 / 2          (P = EI I_L^2 / (2 L^2), L=EI=1)
    delta/L = I_y / I_L

    The integrable 1/sqrt singularity at theta = theta_B is removed with the
    substitution theta = theta_B (1 - t^2), making the integrand analytic on
    t in [0, 1]. This is an independent quadrature (mpmath, 50 digits) of the
    same mathematical definition, used to audit the design reference values.
    """
    import mpmath as mp

    mp.mp.dps = dps
    tb = mp.mpf(theta_B)

    # Analytic limit at t -> 0 (the singular end): integrand_L -> 2*sqrt(tb/cos(tb)),
    # integrand_y -> 2*sqrt(tb/cos(tb))*sin(tb).
    lim = 2 * mp.sqrt(tb / mp.cos(tb))

    def integrand_L(t):
        if t < mp.mpf('1e-12'):
            return lim
        th = tb * (1 - t**2)
        dth = 2 * tb * t
        diff = 2 * mp.cos((tb + th) / 2) * mp.sin((tb - th) / 2)
        return dth / mp.sqrt(diff)

    def integrand_y(t):
        if t < mp.mpf('1e-12'):
            return lim * mp.sin(tb)
        th = tb * (1 - t**2)
        dth = 2 * tb * t
        diff = 2 * mp.cos((tb + th) / 2) * mp.sin((tb - th) / 2)
        return dth * mp.sin(th) / mp.sqrt(diff)

    # Avoid the exact endpoint t=1 (theta=0) is fine; t=0 is the singular
    # end but the transformed integrand is analytic there, so quad over
    # [0,1] is safe.
    I_L = mp.quad(integrand_L, [0, 1])
    I_y = mp.quad(integrand_y, [0, 1])

    P_norm = I_L**2 / 2
    delta_L = I_y / I_L
    return {
        "P_norm": float(P_norm),
        "delta_over_L": float(delta_L),
        "I_L": float(I_L),
        "I_y": float(I_y),
        "dps": dps,
    }


def run_case(theta_B: float, n_elem_list) -> dict:
    L, EI = 1.0, 1.0

    # ---- Step 0: independent reference audit -------------------------------
    indep = independent_reference(theta_B)
    ref_audit = {}
    for key in ("P_norm", "delta_over_L"):
        design = DESIGN_REF[key]
        ind = indep[key]
        rel = abs(ind - design) / abs(design)
        ref_audit[key] = {
            "design": design,
            "independent_mpmath": ind,
            "rel_diff": rel,
            "design_ok": bool(rel < 1e-9),
        }
    # Use the independent value as the authoritative reference (they agree to
    # ~1e-15 when the design ref is correct).
    ref = {"P_norm": indep["P_norm"], "delta_over_L": indep["delta_over_L"]}

    # ---- Step 1: exact solution (repo capability) --------------------------
    exact = ElasticaExact(L=L, EI=EI)
    sol = exact.compute_from_theta_B(theta_B)
    P = sol.P
    exact_P_norm = P * L**2 / EI
    exact_delta_L = sol.y_tip / L

    # ---- Step 2: discrete-link FEM at each n_elem --------------------------
    fem = {}
    for n in n_elem_list:
        solver = ElasticaFEMSolver(L=L, EI=EI, n_elem=n)
        res = solver.solve(P)
        fem[str(n)] = {
            "n_elem": n,
            "tip_deflection": float(res.tip_deflection),
            "delta_over_L": float(res.tip_deflection / L),
            "converged": bool(res.converged),
            "iterations": int(res.iterations),
            "strain_energy": float(res.strain_energy),
            "external_work": float(res.external_work),
        }

    # ---- Step 3: per-quantity comparison -----------------------------------
    got = {}
    rel_error = {}
    for n in n_elem_list:
        d = fem[str(n)]["delta_over_L"]
        got[f"delta_over_L_n{n}"] = d
        rel_error[f"delta_over_L_n{n}"] = abs(d - ref["delta_over_L"]) / abs(ref["delta_over_L"])

    # Headline quantities at the requested (largest) n_elem.
    n_head = max(n_elem_list)
    got["P_norm"] = exact_P_norm
    got[f"delta_over_L_n{n_head}"] = fem[str(n_head)]["delta_over_L"]
    rel_error["P_norm"] = abs(exact_P_norm - ref["P_norm"]) / abs(ref["P_norm"])

    # Convergence order estimate (successive ratios).
    conv = []
    ns = sorted(n_elem_list)
    for a, b in zip(ns, ns[1:]):
        ea = abs(fem[str(a)]["delta_over_L"] - ref["delta_over_L"])
        eb = abs(fem[str(b)]["delta_over_L"] - ref["delta_over_L"])
        if eb > 0:
            order = np.log(ea / eb) / np.log(b / a)
        else:
            order = float("inf")
        conv.append({"n_from": a, "n_to": b, "err_from": ea, "err_to": eb, "order": float(order)})

    return {
        "code": "TP-ELASTICA-BISSHOPP",
        "theta_B": theta_B,
        "L": L,
        "EI": EI,
        "ref_source": DESIGN_REF_SOURCE,
        "ref_audit": ref_audit,
        "ref": ref,
        "exact": {
            "P": P,
            "P_norm": exact_P_norm,
            "delta_over_L": exact_delta_L,
            "x_tip": float(sol.x_tip),
            "y_tip": float(sol.y_tip),
        },
        "fem": fem,
        "got": got,
        "rel_error": rel_error,
        "convergence": conv,
        "tolerance": {"rel_tol": REL_TOL, "quantity": "tip deflection delta/L"},
        "n_elem_list": n_elem_list,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta_B", type=float, default=1.0)
    ap.add_argument("--n_elem", type=int, default=40)
    ap.add_argument("--all", action="store_true",
                    help="run the full convergence set [10,20,40,80]")
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    args = ap.parse_args()

    if args.all:
        n_list = [10, 20, 40, 80]
    else:
        n_list = [args.n_elem]

    res = run_case(args.theta_B, n_list)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)

    # Console summary.
    print(f"theta_B = {args.theta_B}")
    print(f"ref P_norm      = {res['ref']['P_norm']:.12f}")
    print(f"ref delta/L     = {res['ref']['delta_over_L']:.12f}")
    print(f"exact P_norm    = {res['exact']['P_norm']:.12f}  "
          f"(rel {res['rel_error']['P_norm']:.2e})")
    for n in n_list:
        d = res["fem"][str(n)]["delta_over_L"]
        re_ = res["rel_error"][f"delta_over_L_n{n}"]
        ok = "PASS" if re_ <= REL_TOL else "FAIL"
        print(f"FEM n={n:3d}: delta/L = {d:.12f}  rel_err = {re_:.4e}  [{ok}]")
    print(f"results -> {args.out}")


if __name__ == "__main__":
    main()
