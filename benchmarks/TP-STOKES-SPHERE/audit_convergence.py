#!/usr/bin/env python3
"""Independent convergence verification for the TP-STOKES-SPHERE audit.

Runs the FEM drag at several radial resolutions and checks the claimed
monotonic convergence trend (vs the exact container solution and vs the
unbounded Stokes reference).  Outputs a JSON table for the audit.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from run import solve_drag  # noqa: E402


def main():
    a, U, mu, L = 0.01, 0.01, 1.0, 2.0
    rows = []
    for n_radial in (16, 20, 24, 30, 40):
        r = solve_drag(a, U, mu, L, n_radial=n_radial, n_theta=16, n_phi=32)
        rows.append({
            "n_radial": n_radial,
            "F_drag": r["F_drag"],
            "F_ref": r["F_ref"],
            "F_container_exact": r["F_container_exact"],
            "err_vs_ref": r["err_vs_ref"],
            "err_vs_container": r["err_vs_container"],
            "n_elem": r["n_elem"],
            "n_dof": r["n_dof"],
        })
        print(f"n_radial={n_radial:3d}  F_drag={r['F_drag']:.6e}  "
              f"err_vs_ref={r['err_vs_ref']:.4%}  "
              f"err_vs_container={r['err_vs_container']:.4%}")

    # monotonicity check
    errs_cont = [x["err_vs_container"] for x in rows]
    errs_ref = [x["err_vs_ref"] for x in rows]
    mono_cont = all(errs_cont[i] < errs_cont[i - 1] for i in range(1, len(errs_cont)))
    mono_ref = all(errs_ref[i] < errs_ref[i - 1] for i in range(1, len(errs_ref)))
    print(f"\nmonotonic vs container: {mono_cont}")
    print(f"monotonic vs reference: {mono_ref}")

    out = {
        "rows": rows,
        "monotonic_vs_container": mono_cont,
        "monotonic_vs_reference": mono_ref,
    }
    with open("audit_convergence.json", "w") as f:
        json.dump(out, f, indent=2)
    print("written audit_convergence.json")


if __name__ == "__main__":
    main()
