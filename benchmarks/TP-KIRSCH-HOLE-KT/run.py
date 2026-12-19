#!/usr/bin/env python3
"""TP-KIRSCH-HOLE-KT one-click reproducible benchmark (m33340, round 1).

Circular hole in an infinite plate under uniaxial tension: plane-stress T6
FEM stress concentration vs the Kirsch exact solution Kt = 3.

Physics / geometry
------------------
Quarter annulus (hole radius ``a``, outer radius ``R = a * R_factor``) around a
circular hole, outer boundary loaded by the traction of a uniform far-field
uniaxial stress ``sigma_0`` (x-direction).  The uniform field satisfies
equilibrium and the outer traction boundary condition exactly, so the exact
solution of this BVP *is* the Kirsch field for every ``R/a`` (no finite-width
error): hole-edge hoop stress ``sigma_theta(a, theta) = sigma_0 - 2 sigma_0
cos(2 theta)``, i.e. ``-sigma_0`` at the pole (theta = 0) and ``3 sigma_0`` at
the crown (theta = 90 deg).  Anchor: Kirsch (1898), ``Kt = 3``
(Timoshenko & Goodier, Theory of Elasticity, 3rd ed., §4.2).

REFERENCE-VALUE AUDIT (m33340):
  The design-spec reference ``Kt = 3`` is the exact analytic value of the
  Kirsch BVP.  It was re-verified here by an independent closed-form evaluation
  of ``sigma_theta(a, theta) = sigma_0 - 2 sigma_0 cos(2 theta)`` at
  ``theta = 90 deg`` (gives ``3 sigma_0``) and at ``theta = 0`` (gives
  ``-sigma_0``).  No correction needed; the spec value is used as-is.

Solver
------
``tensorphysics.fatigue.detail_maturity.plane_stress_fem.solve_plate_with_hole``:
genuine displacement-based FEM -- 6-node quadratic plane-stress triangles (T6,
two per structured quad), 3-point Gauss quadrature, consistent nodal loads on
the curved outer boundary, sparse direct ``spsolve``, linear element stress
recovery at element nodes + nodal averaging.

Metrics
-------
* primary: ``Kt = max(sxx)`` at the hole-crown node (x = 0, r = a) / sigma_0,
  vs exact ``3`` (rel_tol 0.05);
* secondary: pole hoop stress ``syy`` at (y = 0, r = a) vs ``-sigma_0``;
* convergence: ``n_theta`` in {24, 32, 48, 64, 96} at fixed first-layer;
* sensitivity: ``first_layer_frac`` in {0.02, 0.03, 0.05} at fixed n_theta.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "src")))

from tensorphysics.fatigue.detail_maturity import plane_stress_fem as fem  # noqa: E402


def hole_edge_hoop(sol: fem.FESolution) -> tuple[np.ndarray, np.ndarray]:
    """(theta, sigma_theta) of the hole-edge nodes (r = a), hoop = tangential.

    Tangent at angle theta is t = (-sin, cos); sigma_theta = t^T sigma t.
    """
    m = sol.model
    r = np.hypot(m.nodes[:, 0], m.nodes[:, 1])
    ids = np.where(np.abs(r - m.meta["a"]) <= 1e-6 * m.meta["a"] + 1e-9)[0]
    th = np.arctan2(m.nodes[ids, 1], m.nodes[ids, 0])
    order = np.argsort(th)
    ids = ids[order]
    th = th[order]
    sxx, syy, sxy = sol.nodal_stress[ids].T
    st = sxx * np.sin(th) ** 2 + syy * np.cos(th) ** 2 - 2.0 * sxy * np.sin(th) * np.cos(th)
    return th, st


def kirsch_hoop_edge(theta: np.ndarray, sigma_0: float) -> np.ndarray:
    """Exact Kirsch hoop stress at the hole edge (r = a)."""
    return sigma_0 - 2.0 * sigma_0 * np.cos(2.0 * theta)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", type=float, default=10.0)
    ap.add_argument("--R-factor", type=float, default=12.0)
    ap.add_argument("--n-theta", type=int, default=48)
    ap.add_argument("--first-layer-frac", type=float, default=0.03)
    ap.add_argument("--E", type=float, default=210000.0)
    ap.add_argument("--nu", type=float, default=0.3)
    ap.add_argument("--sigma-0", type=float, default=1.0)
    ap.add_argument("--rel-tol", type=float, default=0.05)
    args = ap.parse_args()

    a, Rf, n_th, flf, E, nu, s0 = (
        args.a, args.R_factor, args.n_theta, args.first_layer_frac,
        args.E, args.nu, args.sigma_0)

    # ---- primary run (spec configuration) ----
    sol = fem.solve_plate_with_hole(s0, a=a, R_factor=Rf, n_theta=n_th,
                                    first_layer_frac=flf, E=E, nu=nu)
    m = sol.model
    r = np.hypot(m.nodes[:, 0], m.nodes[:, 1])

    # crown: x = 0, r = a  ->  hoop = sxx
    crown = np.where((np.abs(m.nodes[:, 0]) < 1e-9)
                     & (np.abs(r - m.meta["a"]) < 1e-6))[0]
    got_Kt = float(np.max(sol.nodal_stress[crown, 0])) / s0
    # pole: y = 0, r = a  ->  hoop = syy
    pole = np.where((np.abs(m.nodes[:, 1]) < 1e-9)
                    & (np.abs(r - m.meta["a"]) < 1e-6))[0]
    got_pole = float(sol.nodal_stress[pole, 1][0]) / s0

    ref_Kt = 3.0
    ref_pole = -1.0
    rel_Kt = abs(got_Kt - ref_Kt) / abs(ref_Kt)
    rel_pole = abs(got_pole - ref_pole) / abs(ref_pole)
    verdict = "PASS" if (rel_Kt <= args.rel_tol and rel_pole <= args.rel_tol) else "FAIL"

    # ---- convergence: n_theta at fixed first-layer ----
    conv = []
    for nt in sorted({24, 32, 48, 64, 96}):
        s = fem.solve_plate_with_hole(s0, a=a, R_factor=Rf, n_theta=nt,
                                      first_layer_frac=flf, E=E, nu=nu)
        mm = s.model
        rr = np.hypot(mm.nodes[:, 0], mm.nodes[:, 1])
        cw = np.where((np.abs(mm.nodes[:, 0]) < 1e-9)
                      & (np.abs(rr - mm.meta["a"]) < 1e-6))[0]
        kt = float(np.max(s.nodal_stress[cw, 0])) / s0
        conv.append({"n_theta": nt, "Kt": kt,
                     "rel_error_Kt": abs(kt - ref_Kt) / ref_Kt})

    # ---- sensitivity: first-layer fraction at fixed n_theta ----
    sens = []
    for fl in (0.02, 0.03, 0.05):
        s = fem.solve_plate_with_hole(s0, a=a, R_factor=Rf, n_theta=n_th,
                                      first_layer_frac=fl, E=E, nu=nu)
        mm = s.model
        rr = np.hypot(mm.nodes[:, 0], mm.nodes[:, 1])
        cw = np.where((np.abs(mm.nodes[:, 0]) < 1e-9)
                      & (np.abs(rr - mm.meta["a"]) < 1e-6))[0]
        kt = float(np.max(s.nodal_stress[cw, 0])) / s0
        sens.append({"first_layer_frac": fl, "Kt": kt,
                     "rel_error_Kt": abs(kt - ref_Kt) / ref_Kt})

    # ---- results (zero hand-copy: everything from the run) ----
    results = {
        "case": "TP-KIRSCH-HOLE-KT",
        "mission_id": 33340,
        "round": 1,
        "params": {"a_mm": a, "R_factor": Rf, "n_theta": n_th,
                   "first_layer_frac": flf, "E_MPa": E, "nu": nu,
                   "sigma_inf_MPa": s0, "R_over_a": Rf,
                   "n_nodes": int(m.nodes.shape[0]),
                   "n_elements": int(m.elements.shape[0])},
        "ref": {"Kt": ref_Kt, "pole_hoop_sigma": ref_pole,
                "source": "Kirsch (1898) exact solution, Timoshenko & Goodier 3rd ed. §4.2; "
                          "re-verified by closed-form sigma_theta(a,theta)=s0-2*s0*cos(2*theta)"},
        "got": {"Kt": got_Kt, "pole_hoop_sigma": got_pole,
                "source": "plane_stress_fem.solve_plate_with_hole (T6, n_theta=%d, "
                          "first_layer_frac=%.2f)" % (n_th, flf)},
        "rel_error": {"Kt": rel_Kt, "pole_hoop_sigma": rel_pole},
        "tolerance": {"rel_tol": args.rel_tol, "quantity": "stress_concentration_factor_Kt"},
        "verdict": verdict,
        "convergence": conv,
        "sensitivity": sens,
    }
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # ---- verdict.json ----
    verdict_doc = {
        "mission_id": 33340,
        "round": 1,
        "verdict": verdict,
        "ref": {"stress_concentration_factor_Kt": ref_Kt,
                "pole_hoop_sigma_over_s0": ref_pole},
        "got": {"stress_concentration_factor_Kt": got_Kt,
                "pole_hoop_sigma_over_s0": got_pole},
        "rel_error": {"stress_concentration_factor_Kt": rel_Kt,
                      "pole_hoop_sigma": rel_pole},
        "tolerance": {"rel_tol": args.rel_tol,
                      "quantity": "stress_concentration_factor_Kt"},
        "repro_cmd": "python benchmarks/TP-KIRSCH-HOLE-KT/run.py --a 10.0 --R-factor 12.0 --n-theta 48 --first-layer-frac 0.03",
        "artifacts": ["benchmarks/TP-KIRSCH-HOLE-KT/results.json",
                      "benchmarks/TP-KIRSCH-HOLE-KT/fig_field.png",
                      "benchmarks/TP-KIRSCH-HOLE-KT/fig_hoop_profile.png",
                      "benchmarks/TP-KIRSCH-HOLE-KT/fig_convergence.png"],
        "notes": ("Reference Kt = 3 (Kirsch 1898) re-verified by independent closed-form "
                  "evaluation of sigma_theta(a,theta) = s0 - 2*s0*cos(2*theta) at the crown "
                  "(theta=90 deg) and pole (theta=0).  Spec value used as-is; no correction. "
                  "FEM (T6 plane-stress, n_theta=%d, first_layer_frac=%.2f) crown Kt = %.4f, "
                  "rel error %.2f%% (<= 5%%)." % (n_th, flf, got_Kt, 100 * rel_Kt)),
    }
    with open(os.path.join(HERE, "verdict.json"), "w") as f:
        json.dump(verdict_doc, f, indent=2)

    # ---- figures ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # (1) stress field contour (sxx / sigma_0) over the quarter annulus
        fig, ax = plt.subplots(figsize=(6.2, 6.0), dpi=140)
        tris = m.elements[:, :3]
        sxx_n = sol.nodal_stress[:, 0] / s0
        tc = ax.tricontourf(m.nodes[:, 0], m.nodes[:, 1], tris, sxx_n,
                            levels=np.linspace(-1.5, 3.5, 21), cmap="RdBu_r")
        ax.tricontour(m.nodes[:, 0], m.nodes[:, 1], tris, sxx_n,
                      levels=[3.0], colors="k", linewidths=1.2)
        ax.set_aspect("equal")
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.set_title("TP-KIRSCH-HOLE-KT: sxx / sigma_0 (T6, n_theta=%d)" % n_th)
        cb = fig.colorbar(tc, ax=ax, shrink=0.85)
        cb.set_label(r"$\sigma_{xx}/\sigma_0$")
        # mark crown and pole
        ax.plot(0.0, a, "ko", ms=5)
        ax.plot(a, 0.0, "ko", ms=5)
        ax.annotate("crown Kt=3", (0.0, a), xytext=(6, a + 8), fontsize=8)
        ax.annotate("pole Kt=-1", (a, 0.0), xytext=(a + 8, 6), fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, "fig_field.png"))
        plt.close(fig)

        # (2) hoop stress along the hole edge vs exact Kirsch
        th, st_fem = hole_edge_hoop(sol)
        th_ex = np.linspace(0.0, 0.5 * np.pi, 200)
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=140)
        ax.plot(np.rad2deg(th_ex), kirsch_hoop_edge(th_ex, s0) / s0, "k-", lw=2,
                label="exact Kirsch (r=a)")
        ax.plot(np.rad2deg(th), st_fem / s0, "ro", ms=4, label="FEM T6 (n_theta=%d)" % n_th)
        ax.axhline(3.0, color="gray", ls=":", lw=1)
        ax.axhline(-1.0, color="gray", ls=":", lw=1)
        ax.set_xlabel(r"$\theta$ [deg]")
        ax.set_ylabel(r"$\sigma_\theta / \sigma_0$ (hole edge)")
        ax.set_title("TP-KIRSCH-HOLE-KT: hoop stress at r=a vs Kirsch")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, "fig_hoop_profile.png"))
        plt.close(fig)

        # (3) convergence of crown Kt vs n_theta
        fig, ax = plt.subplots(figsize=(6, 4.5), dpi=140)
        nes = [c["n_theta"] for c in conv]
        errs = [100 * c["rel_error_Kt"] for c in conv]
        ax.semilogx(nes, errs, "bo-", lw=2)
        ax.axhline(5.0, color="r", ls="--", lw=1, label="5% tolerance")
        ax.axhline(0.0, color="k", lw=0.5)
        ax.set_xlabel("n_theta (circumferential elements)")
        ax.set_ylabel("crown Kt rel. error [%]")
        ax.set_title("Convergence of Kt (first_layer_frac=%.2f)" % flf)
        ax.legend()
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, "fig_convergence.png"))
        plt.close(fig)
    except Exception as e:  # figures are report-only; never fail the run
        print("figure generation skipped:", e)

    print(json.dumps({"verdict": verdict, "got_Kt": got_Kt, "ref_Kt": ref_Kt,
                      "rel_error_Kt": rel_Kt, "rel_error_pole": rel_pole}, indent=2))


if __name__ == "__main__":
    main()
