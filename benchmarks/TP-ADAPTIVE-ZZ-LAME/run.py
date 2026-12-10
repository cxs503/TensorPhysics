#!/usr/bin/env python
"""TP-ADAPTIVE-ZZ-LAME: ZZ/SPR effectivity index on the Lamé thick-walled cylinder.

Verifies that the Zienkiewicz–Zhu (ZZ) a-posteriori error estimator with
superconvergent patch recovery (SPR) has an effectivity index

    theta = ||eta|| / ||e_true||

that converges to 1 as the mesh is refined, on the plane-strain Lamé
thick-walled cylinder (quarter annulus a=0.1 m, b=0.25 m, internal pressure
p=100 MPa, E=200 GPa, nu=0.3).  The exact Lamé solution (LameFields) supplies
the true energy-norm error at every refinement level, so the effectivity is
measurable without any external reference.

Reference: Zienkiewicz & Zhu (1987), "A simple error estimator and adaptive
procedure for practical engineering analysis", Int. J. Numer. Meth. Engng 24,
337-357 — the SPR estimator is asymptotically exact (effectivity -> 1).

One-command reproduction:
    python benchmarks/TP-ADAPTIVE-ZZ-LAME/run.py --a 0.1 --b 0.25 --p 100e6 \
        --E 200e9 --nu 0.3 --refine 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from tensorphysics.adaptive_fem.adaptive import (  # noqa: E402
    adaptive_refinement,
    doubling_refinement,
)
from tensorphysics.adaptive_fem.cases import LameFields, annulus_mesh, lame_problem  # noqa: E402
from tensorphysics.adaptive_fem.estimator import (  # noqa: E402
    actual_energy_error,
    effectivity_index,
    zz_estimate,
)


def run_adaptive(prob, fields, init, n_steps, recovery):
    """Adaptive ZZ/SPR loop; returns per-level dicts + final effectivity."""
    ref = lambda c: fields.stress(c)  # noqa: E731
    run = adaptive_refinement(
        prob, annulus_mesh(*init, fields.a, fields.b),
        n_steps=n_steps, reference=ref, recovery=recovery,
    )
    steps = [s.as_dict() for s in run.steps]
    return steps, run.final.effectivity


def run_uniform(prob, fields, init, n_steps, recovery):
    """Uniform (global red) refinement cross-check."""
    ref = lambda c: fields.stress(c)  # noqa: E731
    run = doubling_refinement(
        prob, annulus_mesh(*init, fields.a, fields.b),
        n_steps=n_steps, reference=ref, recovery=recovery,
    )
    steps = [s.as_dict() for s in run.steps]
    return steps, run.final.effectivity


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a", type=float, default=0.1, help="inner radius (m)")
    p.add_argument("--b", type=float, default=0.25, help="outer radius (m)")
    p.add_argument("--p", type=float, default=100e6, help="internal pressure (Pa)")
    p.add_argument("--E", type=float, default=200e9, help="Young modulus (Pa)")
    p.add_argument("--nu", type=float, default=0.3, help="Poisson ratio")
    p.add_argument("--refine", type=int, default=3, help="number of refinement levels")
    p.add_argument("--init", type=int, nargs=2, default=[4, 8],
                   help="initial mesh divisions (nr, nt)")
    p.add_argument("--recovery", default="spr", choices=["spr", "average"],
                   help="stress recovery: SPR (default) or plain nodal average")
    p.add_argument("--out", default=None, help="results.json path (default: here)")
    args = p.parse_args()

    prob = lame_problem(args.a, args.b, args.p, args.E, args.nu)
    fields = LameFields(args.a, args.b, args.p, prob.material)

    t0 = time.time()
    adaptive_steps, adaptive_eff = run_adaptive(
        prob, fields, args.init, args.refine, args.recovery)
    uniform_steps, uniform_eff = run_uniform(
        prob, fields, args.init, args.refine, args.recovery)
    wall = time.time() - t0

    # --- sensitivity: recovery method (SPR vs plain average) on the same mesh ---
    sens_recovery = {}
    for rec in ("spr", "average"):
        steps, eff = run_adaptive(prob, fields, args.init, args.refine, rec)
        sens_recovery[rec] = {
            "final_effectivity": eff,
            "final_n_tris": steps[-1]["n_tris"],
            "final_n_nodes": steps[0]["n_nodes"] if False else steps[-1]["n_nodes"],
        }

    # --- sensitivity: initial mesh density ---
    sens_init = {}
    for init in ((4, 8), (6, 12), (8, 16)):
        steps, eff = run_adaptive(prob, fields, init, args.refine, args.recovery)
        sens_init[f"{init[0]}x{init[1]}"] = {
            "final_effectivity": eff,
            "final_n_tris": steps[-1]["n_tris"],
            "final_n_nodes": steps[-1]["n_nodes"],
        }

    # --- geometry sanity: mesh area vs analytic quarter-annulus ---
    mesh0 = annulus_mesh(*args.init, args.a, args.b)
    area_analytic = 0.25 * np.pi * (args.b**2 - args.a**2)
    area_mesh = float(np.abs(np.sum(
        0.5 * ((mesh0.nodes[mesh0.tris[:, 1], 0] - mesh0.nodes[mesh0.tris[:, 0], 0])
               * (mesh0.nodes[mesh0.tris[:, 2], 1] - mesh0.nodes[mesh0.tris[:, 0], 1])
               - (mesh0.nodes[mesh0.tris[:, 2], 0] - mesh0.nodes[mesh0.tris[:, 0], 0])
               * (mesh0.nodes[mesh0.tris[:, 1], 1] - mesh0.nodes[mesh0.tris[:, 0], 1])))))

    # --- verdict quantity: effectivity at the finest adaptive level ---
    ref_val = 1.0
    got_val = adaptive_eff
    rel_err = abs(got_val - ref_val) / abs(ref_val)
    tol = 0.1
    verdict = "PASS" if rel_err <= tol else "FAIL"

    results = {
        "code": "TP-ADAPTIVE-ZZ-LAME",
        "params": {
            "a_m": args.a, "b_m": args.b, "p_Pa": args.p,
            "E_Pa": args.E, "nu": args.nu, "plane": "strain",
            "refine_levels": args.refine,
            "init_mesh": list(args.init),
            "recovery": args.recovery,
        },
        "ref": {
            "quantity": "zz_effectivity_index",
            "unit": "dimensionless",
            "value": ref_val,
            "source": "Zienkiewicz & Zhu (1987), Int. J. Numer. Meth. Engng 24, 337-357 (SPR asymptotically exact)",
            "locator": "src/tensorphysics/adaptive_fem/estimator.py zz_estimate / actual_energy_error; LameFields (cases.py)",
        },
        "got": {
            "quantity": "zz_effectivity_index",
            "unit": "dimensionless",
            "value": got_val,
            "eta_total": adaptive_steps[-1]["eta_total"],
            "error_energy": adaptive_steps[-1]["error_energy"],
            "n_tris_final": adaptive_steps[-1]["n_tris"],
            "n_nodes_final": adaptive_steps[-1]["n_nodes"],
        },
        "rel_error": rel_err,
        "tolerance": {"rel_tol": tol, "quantity": "zz_effectivity_index"},
        "verdict": verdict,
        "adaptive_sequence": adaptive_steps,
        "uniform_sequence": uniform_steps,
        "sensitivity_recovery": sens_recovery,
        "sensitivity_init_mesh": sens_init,
        "geometry": {
            "area_analytic_m2": area_analytic,
            "area_mesh_m2": area_mesh,
            "area_rel_error": abs(area_mesh - area_analytic) / area_analytic,
        },
        "wall_s": wall,
    }

    out = args.out or os.path.join(HERE, "results.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)

    # --- console summary ---
    print(f"TP-ADAPTIVE-ZZ-LAME  (a={args.a}, b={args.b}, p={args.p:.3g}, "
          f"E={args.E:.3g}, nu={args.nu}, plane=strain, {args.refine} refinements)")
    print(f"geometry: mesh area {area_mesh:.6f} vs analytic {area_analytic:.6f} "
          f"(rel {abs(area_mesh-area_analytic)/area_analytic:.2e})")
    print("\nadaptive ZZ/SPR sequence:")
    print(f"  {'L':<3}{'n_nodes':>8}{'n_tris':>8}{'eta':>12}{'e_true':>12}{'theta':>10}")
    for s in adaptive_steps:
        print(f"  {s['level']:<3}{s['n_nodes']:>8}{s['n_tris']:>8}"
              f"{s['eta_total']:>12.6f}{s['error_energy']:>12.6f}{s['effectivity']:>10.4f}")
    print(f"\nuniform (global red) cross-check:")
    for s in uniform_steps:
        print(f"  {s['level']:<3}{s['n_nodes']:>8}{s['n_tris']:>8}"
              f"{s['eta_total']:>12.6f}{s['error_energy']:>12.6f}{s['effectivity']:>10.4f}")
    print(f"\nverdict quantity: theta_final = {got_val:.6f} vs ref 1.0 "
          f"(rel_error {rel_err:.4f} <= {tol}) -> {verdict}")
    print(f"wall time: {wall:.2f} s")


if __name__ == "__main__":
    main()
