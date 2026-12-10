#!/usr/bin/env python
"""Independent re-check of TP-ADAPTIVE-ZZ-LAME (audit mission m31177).

Purpose
-------
The benchmark run (``run.py``) reports the ZZ/SPR *effectivity index*
``theta = ||eta|| / ||e_true||`` on the Lamé thick-walled cylinder.  This script
does **not** reuse the benchmark's own estimator / true-error code paths:

* ``eta`` is recomputed with a **separate SPR implementation** (per-node
  area-weighted least squares via ``numpy.linalg.lstsq`` instead of the repo's
  closed-form 3x3 Cramer/adjugate solve) and the ZZ indicator
  ``eta_K^2 = |K| t (sigma*_K - sigma_h,K)^T D^-1 (sigma*_K - sigma_h,K)``
  written out explicitly;
* ``e_true`` is recomputed by **Gauss quadrature over every triangle**
  (7-point Dunavant degree-5 rule, exact Lamé stress evaluated at the Gauss
  points) instead of the benchmark's "evaluate the exact stress at the element
  centroid and treat it as constant" approximation;
* the FEM displacement field is checked against the closed-form Lamé
  displacement, and the SPR-recovered nodal stress against the closed-form
  Lamé stress (both independent of the estimator);
* the effectivity is then followed over 9 adaptive levels and 5 uniform levels
  to test the *asymptotic* claim (theta -> 1).

Writes ``audit_independent.json`` next to this file.  Nothing in the benchmark
configuration (``case.json`` / ``run.py`` / ``verdict.json``) is modified.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from tensorphysics.adaptive_fem.adaptive import (  # noqa: E402
    adaptive_refinement,
    doubling_refinement,
)
from tensorphysics.adaptive_fem.cases import LameFields, annulus_mesh, lame_problem  # noqa: E402

# --- 7-point Dunavant degree-5 rule on the reference triangle (barycentric) ---
_D5 = np.array([
    [1 / 3, 1 / 3, 1 / 3, 0.225000000000000],
    [0.059715871789770, 0.059715871789770, 0.880568859396, 0.132394152788506],
    [0.059715871789770, 0.880568859396, 0.059715871789770, 0.132394152788506],
    [0.880568859396, 0.059715871789770, 0.059715871789770, 0.132394152788506],
    [0.797426985353087, 0.101286507323456, 0.101286507323456, 0.125939180544827],
    [0.101286507323456, 0.797426985353087, 0.101286507323456, 0.125939180544827],
    [0.101286507323456, 0.101286507323456, 0.797426985353087, 0.125939180544827],
])


# ---------------------------------------------------------------------------
# independent SPR recovery (per-node area-weighted least squares)
# ---------------------------------------------------------------------------
def spr_recover_independent(nodes, tris, elem_stress, elem_area):
    """Recovered nodal stress, computed with ``numpy.linalg.lstsq`` per node."""
    n_nodes = len(nodes)
    out = np.zeros((n_nodes, 3))
    node_elements = [[] for _ in range(n_nodes)]
    for e, tri in enumerate(tris):
        for v in tri:
            node_elements[v].append(e)
    for a in range(n_nodes):
        els = node_elements[a]
        if not els:
            continue
        els = np.asarray(els, dtype=int)
        tri_pts = nodes[tris[els]]                       # (k,3,2)
        cent = tri_pts.mean(axis=1)                      # (k,2)
        vals = elem_stress[els]                          # (k,3)
        w = elem_area[els]                               # (k,)
        dx = cent[:, 0] - nodes[a, 0]
        dy = cent[:, 1] - nodes[a, 1]
        A = np.stack([np.ones_like(dx), dx, dy], axis=1)  # (k,3)
        if len(els) < 3:                                 # rank-deficient patch
            out[a] = np.average(vals, axis=0, weights=w)
            continue
        # area-weighted normal equations -> lstsq on the weighted system
        Aw = A * np.sqrt(w)[:, None]
        for c in range(3):
            yw = vals[:, c] * np.sqrt(w)
            try:
                coef, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
            except np.linalg.LinAlgError:  # pragma: no cover
                out[a, c] = np.average(vals[:, c], weights=w)
                continue
            out[a, c] = coef[0]
    return out


# ---------------------------------------------------------------------------
# independent ZZ indicator and independent true energy-norm error
# ---------------------------------------------------------------------------
def zz_eta_independent(sol, nodal_recovered):
    """``eta = (sum_K eta_K^2)^0.5`` with the ZZ indicator written out."""
    mat = sol.material
    S = mat.compliance
    smoothed = nodal_recovered[sol.mesh.tris].mean(axis=1)   # sigma*_K
    diff = smoothed - sol.stress                            # sigma*_K - sigma_h,K
    dens = np.einsum("mi,ij,mj->m", diff, S, diff)          # (diff)^T D^-1 (diff)
    eta_sq = dens * sol.area * mat.thickness                # |K| t (...)
    return float(np.sqrt(np.sum(eta_sq))), np.sqrt(eta_sq), smoothed


def true_error_quadrature(sol, fields):
    """``||sigma_exact - sigma_h||_E`` by 7-point quadrature on every triangle."""
    mat = sol.material
    S = mat.compliance
    nodes = sol.mesh.nodes
    tris = sol.mesh.tris
    total = 0.0
    for e, tri in enumerate(tris):
        p = nodes[tri]                                        # (3,2)
        A = sol.area[e]
        w = _D5[:, 3] * 2.0 * A
        bary = _D5[:, :3]
        pts = np.einsum("gk,kd->gd", bary, p)                 # (7,2) physical points
        s_ex = fields.stress(pts)                             # (7,3) exact Lamé stress
        diff = s_ex - sol.stress[e]                           # (7,3)
        dens = np.einsum("gi,ij,gj->g", diff, S, diff)
        total += float(np.sum(w * dens))
    return math.sqrt(total * mat.thickness)


def true_error_centroid(sol, fields):
    """Benchmark-style true error: exact stress sampled at element centroids."""
    mat = sol.material
    S = mat.compliance
    diff = fields.stress(sol.mesh.centroids()) - sol.stress
    dens = np.einsum("mi,ij,mj->m", diff, S, diff)
    return math.sqrt(float(np.sum(dens * sol.area)) * mat.thickness)


# ---------------------------------------------------------------------------
def main():
    a, b, p, E, nu = 0.1, 0.25, 100e6, 200e9, 0.3
    prob = lame_problem(a, b, p, E, nu)
    fields = LameFields(a, b, p, prob.material)
    ref = lambda c: fields.stress(c)  # noqa: E731

    out = {
        "code": "TP-ADAPTIVE-ZZ-LAME",
        "mission_id": "m31177",
        "independent": True,
        "params": {"a_m": a, "b_m": b, "p_Pa": p, "E_Pa": E, "nu": nu, "plane": "strain"},
    }

    # ---- geometry pre-check ------------------------------------------------
    mesh0 = annulus_mesh(4, 8, a, b)
    area_analytic = 0.25 * math.pi * (b**2 - a**2)
    area_mesh = float(np.abs(np.sum(0.5 * (
        (mesh0.nodes[mesh0.tris[:, 1], 0] - mesh0.nodes[mesh0.tris[:, 0], 0])
        * (mesh0.nodes[mesh0.tris[:, 2], 1] - mesh0.nodes[mesh0.tris[:, 0], 1])
        - (mesh0.nodes[mesh0.tris[:, 2], 0] - mesh0.nodes[mesh0.tris[:, 0], 0])
        * (mesh0.nodes[mesh0.tris[:, 1], 1] - mesh0.nodes[mesh0.tris[:, 0], 1])))))
    r = np.hypot(mesh0.nodes[:, 0], mesh0.nodes[:, 1])
    on_inner = np.abs(r - a) < 1e-12
    on_outer = np.abs(r - b) < 1e-12
    out["geometry"] = {
        "b_over_a": b / a,
        "area_analytic_m2": area_analytic,
        "area_mesh_m2": area_mesh,
        "area_rel_error": abs(area_mesh - area_analytic) / area_analytic,
        "n_nodes_on_inner_arc": int(on_inner.sum()),
        "n_nodes_on_outer_arc": int(on_outer.sum()),
        "lamé_A": fields.A,
        "lamé_B": fields.B,
    }

    # ---- analytic Lamé constants (independent algebra) ---------------------
    A_alg = p * a**2 / (b**2 - a**2)
    B_alg = p * a**2 * b**2 / (b**2 - a**2)
    out["lame_constants_check"] = {
        "A_independent": A_alg, "A_repo": fields.A, "A_rel_diff": abs(A_alg - fields.A) / A_alg,
        "B_independent": B_alg, "B_repo": fields.B, "B_rel_diff": abs(B_alg - fields.B) / B_alg,
    }

    # ---- adaptive chain (repo mesh sequence) with independent a-posteriori --
    run = adaptive_refinement(prob, annulus_mesh(4, 8, a, b), n_steps=8,
                               reference=ref, recovery="spr")
    levels = []
    for lvl, (step, mesh) in enumerate(zip(run.steps, run.meshes)):
        sol = prob.solve(mesh)
        nodal = spr_recover_independent(mesh.nodes, mesh.tris, sol.stress, sol.area)
        eta_ind, eta_elem_ind, _ = zz_eta_independent(sol, nodal)
        e_q = true_error_quadrature(sol, fields)
        e_c = true_error_centroid(sol, fields)
        # displacement check against the closed-form Lamé solution
        u = sol.u.reshape(-1, 2)
        rr = np.hypot(mesh.nodes[:, 0], mesh.nodes[:, 1])
        u_r_num = np.hypot(u[:, 0], u[:, 1])
        u_r_ex = fields.u_r(rr)
        du_rel = float(np.max(np.abs(u_r_num - u_r_ex) / np.maximum(np.abs(u_r_ex), 1e-30)))
        # recovered stress vs exact stress at the nodes
        s_ex_nodes = fields.stress(mesh.nodes)
        s_spr_err = float(np.max(np.linalg.norm(nodal - s_ex_nodes, axis=1)))
        levels.append({
            "level": lvl,
            "n_nodes": int(step.n_nodes),
            "n_tris": int(step.n_tris),
            "eta_repo": float(step.eta_total),
            "eta_independent": eta_ind,
            "eta_rel_diff": abs(eta_ind - float(step.eta_total)) / abs(step.eta_total),
            "e_true_centroid_repo": float(step.error_energy),
            "e_true_centroid_independent": e_c,
            "e_true_quadrature_independent": e_q,
            "theta_repo_centroid": float(step.effectivity),
            "theta_independent_centroid": eta_ind / e_c,
            "theta_independent_quadrature": eta_ind / e_q,
            "u_r_max_rel_err_vs_analytic": du_rel,
            "spr_max_abs_err_vs_exact_stress": s_spr_err,
        })
    out["adaptive_levels"] = levels

    # ---- uniform (global red) chain, independent a-posteriori --------------
    urun = doubling_refinement(prob, annulus_mesh(4, 8, a, b), n_steps=4, reference=ref,
                               recovery="spr")
    ulevels = []
    for lvl, (step, mesh) in enumerate(zip(urun.steps, urun.meshes)):
        sol = prob.solve(mesh)
        nodal = spr_recover_independent(mesh.nodes, mesh.tris, sol.stress, sol.area)
        eta_ind, _, _ = zz_eta_independent(sol, nodal)
        e_q = true_error_quadrature(sol, fields)
        e_c = true_error_centroid(sol, fields)
        ulevels.append({
            "level": lvl,
            "n_nodes": int(step.n_nodes),
            "n_tris": int(step.n_tris),
            "eta_repo": float(step.eta_total),
            "eta_independent": eta_ind,
            "e_true_centroid_repo": float(step.error_energy),
            "e_true_quadrature_independent": e_q,
            "theta_repo_centroid": float(step.effectivity),
            "theta_independent_centroid": eta_ind / e_c,
            "theta_independent_quadrature": eta_ind / e_q,
        })
    out["uniform_levels"] = ulevels

    # ---- verdict quantity, independent -------------------------------------
    # the benchmark verdict quantity is the effectivity at the finest adaptive
    # level of the 3-level benchmark chain (4x8 start mesh, 3 refinements)
    run3 = adaptive_refinement(prob, annulus_mesh(4, 8, a, b), n_steps=3,
                                reference=ref, recovery="spr")
    sol3 = prob.solve(run3.meshes[-1])
    nodal3 = spr_recover_independent(run3.meshes[-1].nodes, run3.meshes[-1].tris,
                                     sol3.stress, sol3.area)
    eta3, _, _ = zz_eta_independent(sol3, nodal3)
    e3_c = true_error_centroid(sol3, fields)
    e3_q = true_error_quadrature(sol3, fields)
    ref_val = 1.0
    out["verdict_quantity"] = {
        "ref_value": ref_val,
        "theta_repo_centroid": float(run3.final.effectivity),
        "theta_independent_centroid": eta3 / e3_c,
        "theta_independent_quadrature": eta3 / e3_q,
        "rel_error_repo": abs(float(run3.final.effectivity) - ref_val) / ref_val,
        "rel_error_independent_centroid": abs(eta3 / e3_c - ref_val) / ref_val,
        "rel_error_independent_quadrature": abs(eta3 / e3_q - ref_val) / ref_val,
        "tolerance_rel": 0.1,
        "verdict_repo": "PASS" if abs(float(run3.final.effectivity) - 1.0) <= 0.1 else "FAIL",
        "verdict_independent_quadrature":
            "PASS" if abs(eta3 / e3_q - 1.0) <= 0.1 else "FAIL",
    }

    with open(os.path.join(HERE, "audit_independent.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("TP-ADAPTIVE-ZZ-LAME independent re-check (m31177)")
    print(f"geometry: b/a={b/a}, mesh area {area_mesh:.6f} vs analytic {area_analytic:.6f} "
          f"(rel {out['geometry']['area_rel_error']:.2e}); "
          f"nodes on inner/outer arc: {out['geometry']['n_nodes_on_inner_arc']}/"
          f"{out['geometry']['n_nodes_on_outer_arc']}")
    print("\nadaptive chain: level  n_tris   eta_repo  eta_ind   rel_diff   "
          "e_true_c   e_true_q   th_repo   th_ind_c  th_ind_q   du_max")
    for L in levels:
        print(f"  {L['level']:>3}{L['n_tris']:>9}{L['eta_repo']:>11.5f}"
              f"{L['eta_independent']:>11.5f}{L['eta_rel_diff']:>10.2e}"
              f"{L['e_true_centroid_repo']:>11.5f}{L['e_true_quadrature_independent']:>11.5f}"
              f"{L['theta_repo_centroid']:>10.4f}{L['theta_independent_centroid']:>10.4f}"
              f"{L['theta_independent_quadrature']:>10.4f}{L['u_r_max_rel_err_vs_analytic']:>10.2e}")
    print("\nuniform chain:")
    for L in ulevels:
        print(f"  {L['level']:>3}{L['n_tris']:>9}{L['eta_repo']:>11.5f}"
              f"{L['eta_independent']:>11.5f}{'':>10}"
              f"{L['e_true_centroid_repo']:>11.5f}{L['e_true_quadrature_independent']:>11.5f}"
              f"{L['theta_repo_centroid']:>10.4f}{L['theta_independent_centroid']:>10.4f}"
              f"{L['theta_independent_quadrature']:>10.4f}")
    v = out["verdict_quantity"]
    print(f"\nverdict quantity theta: repo(c)={v['theta_repo_centroid']:.6f}  "
          f"ind(c)={v['theta_independent_centroid']:.6f}  ind(quad)={v['theta_independent_quadrature']:.6f}")
    print(f"rel_error vs ref 1.0: repo {v['rel_error_repo']:.4f} | ind(c) "
          f"{v['rel_error_independent_centroid']:.4f} | ind(quad) {v['rel_error_independent_quadrature']:.4f} "
          f"(tol 0.1)")
    print(f"verdict: repo {v['verdict_repo']}, independent(quadrature) {v['verdict_independent_quadrature']}")


if __name__ == "__main__":
    main()
