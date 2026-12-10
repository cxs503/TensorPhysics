#!/usr/bin/env python
"""m31177: dissect the definition of the "true error" used by TP-ADAPTIVE-ZZ-LAME.

The benchmark computes the true error by sampling the exact Lamé stress at the
*element centroid* and treating it as constant over the element.  This script
quantifies the alternative definitions of the true error and cross-checks every
numerical measure against an independent Monte-Carlo integration:

  (A) centroid-sampled stress energy error  -> what the benchmark uses
  (B) quadrature stress energy error        -> ||sigma_exact - sigma_h||_E
  (C) energy-difference error 2|U_exact - U_h|
  (D) displacement L2 error of the FE solution
  (E) intra-element stress variation (max |sigma_exact - sigma_h| inside an element)

Numerical care taken here:
  * the 7-point Dunavant degree-5 rule on the reference triangle has weights
    summing to 1, so the physical weight is ``w_ref * A_element`` (NOT
    ``2 * A_element``); the rule is self-tested on an exactly integrable
    integrand before use;
  * every quadrature result is cross-checked by independent Monte-Carlo
    integration (barycentric sampling inside the elements, and uniform
    area-sampling of the analytic quarter annulus).

Writes ``audit_trueerror_dissection.json`` next to this file.  Nothing in the
benchmark configuration (``case.json`` / ``run.py`` / ``verdict.json``) is
modified.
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

from tensorphysics.adaptive_fem.adaptive import adaptive_refinement  # noqa: E402
from tensorphysics.adaptive_fem.cases import LameFields, annulus_mesh, lame_problem  # noqa: E402

# 7-point Dunavant degree-5 rule on the reference triangle:
#   columns: lambda_0, lambda_1, lambda_2, weight   (weights sum to 1)
_D5 = np.array([
    [1 / 3, 1 / 3, 1 / 3, 0.225000000000000],
    [0.059715871789770, 0.059715871789770, 0.880568859396, 0.132394152788506],
    [0.059715871789770, 0.880568859396, 0.059715871789770, 0.132394152788506],
    [0.880568859396, 0.059715871789770, 0.059715871789770, 0.132394152788506],
    [0.797426985353087, 0.101286507323456, 0.101286507323456, 0.125939180544827],
    [0.101286507323456, 0.797426985353087, 0.101286507323456, 0.125939180544827],
    [0.101286507323456, 0.101286507323456, 0.797426985353087, 0.125939180544827],
])


def elem_area(p):
    return 0.5 * abs((p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1])
                     - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1]))


def quad_points_weights(p):
    """7-point Dunavant points/weights on a physical triangle (weights = w*A)."""
    A = elem_area(p)
    pts = np.einsum("gk,kd->gd", _D5[:, :3], p)
    return pts, _D5[:, 3] * A


def quad_self_test():
    """Integrate x^2 over the analytic quarter annulus; compare with the closed form."""
    a, b = 0.1, 0.25
    ana_x2 = (math.pi / 4.0) * (b ** 4 - a ** 4) / 4.0
    ana_area = 0.25 * math.pi * (b ** 2 - a ** 2)
    m = annulus_mesh(24, 48, a, b)
    acc = 0.0
    area = 0.0
    for tri in m.tris:
        pts, w = quad_points_weights(m.nodes[tri])
        acc += float(np.sum(w * pts[:, 0] ** 2))
        area += float(np.sum(w))
    # exact value of int x^2 over the *chordal* mesh is unknown; compare with the
    # analytic annulus value and report the mesh-area deficit separately
    return {
        "int_x2_quadrature": acc,
        "int_x2_analytic_annulus": ana_x2,
        "rel_error_vs_analytic": abs(acc - ana_x2) / ana_x2,
        "mesh_area": area,
        "analytic_area": ana_area,
        "area_rel_error": abs(area - ana_area) / ana_area,
    }


def measures(sol, mesh, fields, S, thickness, rng, mc_per_elem=400):
    """All error measures for one mesh + Monte-Carlo cross-checks."""
    nodes, tris = mesh.nodes, mesh.tris
    # (A) centroid-sampled (benchmark definition)
    s_c = fields.stress(mesh.centroids())
    d_c = s_c - sol.stress
    dens_c = np.einsum("mi,ij,mj->m", d_c, S, d_c)
    e_centroid = math.sqrt(float(np.sum(dens_c * sol.area)) * thickness)

    # (B) quadrature + energy terms
    e_q = 0.0
    sq_exact = 0.0
    cross = 0.0
    u_h = 0.0
    intra_dev = 0.0
    mc_sum = 0.0
    mc_area = 0.0
    for e, tri in enumerate(tris):
        pv = nodes[tri]
        A = elem_area(pv)
        pts, w = quad_points_weights(pv)
        s_ex = fields.stress(pts)
        sh_b = np.broadcast_to(sol.stress[e], s_ex.shape)
        d = s_ex - sol.stress[e]
        dens = np.einsum("gi,ij,gj->g", d, S, d)
        e_q += float(np.sum(w * dens))
        se = np.einsum("gi,ij,gj->g", s_ex, S, s_ex)
        sc = np.einsum("gi,ij,gj->g", s_ex, S, sh_b)
        sq_exact += float(np.sum(w * se))
        cross += float(np.sum(w * sc))
        sh = sol.stress[e]
        u_h += 0.5 * A * float(sh @ S @ sh)
        intra_dev = max(intra_dev, float(np.max(np.linalg.norm(s_ex - sol.stress[e], axis=1))))
        # Monte-Carlo inside the element (barycentric sampling, uniform in area)
        r1 = rng.random(mc_per_elem)
        r2 = rng.random(mc_per_elem)
        sq = np.sqrt(r1)
        l0 = 1.0 - sq
        l1 = sq * (1.0 - r2)
        l2 = sq * r2
        bary = np.stack([l0, l1, l2], axis=1)
        pts_mc = np.einsum("gk,kd->gd", bary, pv)
        s_mc = fields.stress(pts_mc)
        d_mc = s_mc - sol.stress[e]
        dens_mc = np.einsum("gi,ij,gj->g", d_mc, S, d_mc)
        mc_sum += A * float(np.mean(dens_mc))
        mc_area += A
    e_q = math.sqrt(e_q * thickness)
    e_mc = math.sqrt(mc_sum * thickness)
    u_h_raw = u_h
    u_exact = 0.5 * sq_exact * thickness
    u_h = u_h_raw * thickness
    energy_diff = 2.0 * abs(u_exact - u_h)
    norm_exact = math.sqrt(sq_exact * thickness)
    # cross term identity check (all terms un-thickened):
    # ||s_ex-s_h||^2 = ||s_ex||^2 + ||s_h||^2 - 2*<s_ex,s_h>
    ident = sq_exact + 2.0 * u_h_raw - 2.0 * cross
    return {
        "e_centroid_benchmark": e_centroid,
        "e_quadrature": e_q,
        "e_monte_carlo": e_mc,
        "energy_diff_2dU": energy_diff,
        "norm_sigma_exact": norm_exact,
        "max_intra_element_stress_dev_Pa": intra_dev,
        "quadrature_vs_mc_rel": abs(e_q - e_mc) / e_mc,
        "identity_residual": abs(e_q ** 2 - ident * thickness) / (ident * thickness),
    }


def main():
    a, b, p, E, nu = 0.1, 0.25, 100e6, 200e9, 0.3
    prob = lame_problem(a, b, p, E, nu)
    fields = LameFields(a, b, p, prob.material)
    S = prob.material.compliance
    th = prob.material.thickness
    rng = np.random.default_rng(20261210)

    out = {"code": "TP-ADAPTIVE-ZZ-LAME", "mission_id": "m31177"}
    out["quadrature_self_test"] = quad_self_test()

    run = adaptive_refinement(prob, annulus_mesh(4, 8, a, b), n_steps=6,
                               reference=lambda c: fields.stress(c), recovery="spr")
    rows = []
    for lvl, (step, mesh) in enumerate(zip(run.steps, run.meshes)):
        sol = prob.solve(mesh)
        m = measures(sol, mesh, fields, S, th, rng)
        u = sol.u.reshape(-1, 2)
        u_ex = fields.displacement(mesh.nodes)
        l2 = math.sqrt(float(np.sum((u - u_ex) ** 2)))
        l2_ex = math.sqrt(float(np.sum(u_ex ** 2)))
        m.update({
            "level": lvl,
            "n_tris": int(step.n_tris),
            "eta_repo": float(step.eta_total),
            "theta_centroid": float(step.eta_total) / m["e_centroid_benchmark"],
            "theta_quadrature": float(step.eta_total) / m["e_quadrature"],
            "theta_monte_carlo": float(step.eta_total) / m["e_monte_carlo"],
            "theta_energy_diff": float(step.eta_total) / m["energy_diff_2dU"],
            "u_L2_rel": l2 / l2_ex,
        })
        rows.append(m)
    out["levels"] = rows

    # ---- independent Monte-Carlo over the *analytic* quarter annulus --------
    # (points outside the chordal mesh are detected and excluded)
    mc_rows = []
    for lvl in (0, 3, 6):
        mesh = run.meshes[lvl]
        sol = prob.solve(mesh)
        n_s = 400000
        r = np.sqrt(rng.uniform(a ** 2, b ** 2, n_s))
        th_ang = rng.uniform(0.0, 0.5 * math.pi, n_s)
        pts = np.stack([r * np.cos(th_ang), r * np.sin(th_ang)], axis=1)
        hits = np.full(n_s, -1, dtype=int)
        for e, tri in enumerate(mesh.tris):
            pv = mesh.nodes[tri]
            v0 = pv[1] - pv[0]
            v1 = pv[2] - pv[0]
            v2 = pts - pv[0]
            den = v0[0] * v1[1] - v1[0] * v0[1]
            l1 = (v2[:, 0] * v1[1] - v1[0] * v2[:, 1]) / den
            l2 = (v0[0] * v2[:, 1] - v2[:, 0] * v0[1]) / den
            l0 = 1.0 - l1 - l2
            inside = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
            hits[inside] = e
        ok = hits >= 0
        s_h = sol.stress[hits[ok]]
        s_ex = fields.stress(pts[ok])
        d = s_ex - s_h
        dens = np.einsum("mi,ij,mj->m", d, S, d)
        mesh_area = float(np.sum(sol.area))
        e_mc_domain = math.sqrt(float(np.mean(dens)) * mesh_area * th)
        # centroid-sampled variant (the benchmark rule) on the same point set
        s_c = fields.stress(mesh.centroids())[hits[ok]]
        d2 = s_c - s_h
        dens2 = np.einsum("mi,ij,mj->m", d2, S, d2)
        e_mc_domain_centroid = math.sqrt(float(np.mean(dens2)) * mesh_area * th)
        mc_rows.append({
            "level": lvl,
            "n_tris": int(run.steps[lvl].n_tris),
            "frac_points_inside_mesh": float(ok.mean()),
            "e_mc_domain_quadrature_equivalent": e_mc_domain,
            "e_quadrature": rows[lvl]["e_quadrature"],
            "rel_diff_quadrature": abs(e_mc_domain - rows[lvl]["e_quadrature"]) / rows[lvl]["e_quadrature"],
            "e_mc_domain_centroid_equivalent": e_mc_domain_centroid,
            "e_centroid_benchmark": rows[lvl]["e_centroid_benchmark"],
        })
    out["monte_carlo_domain"] = mc_rows

    with open(os.path.join(HERE, "audit_trueerror_dissection.json"), "w") as f:
        json.dump(out, f, indent=2)

    st = out["quadrature_self_test"]
    print("quadrature self-test: int x^2 = %.6e vs analytic %.6e (rel %.2e); "
          "mesh area rel deficit %.2e"
          % (st["int_x2_quadrature"], st["int_x2_analytic_annulus"],
             st["rel_error_vs_analytic"], st["area_rel_error"]))
    print("\n lvl  n_tris      eta   e_cent   e_quad    e_mc   2dU     th_c    th_q    th_mc   th_dU  "
          "||sig||  intra_dev[MPa]  quad_vs_mc  ident_res")
    for r_ in rows:
        print(f"{r_['level']:>4}{r_['n_tris']:>8}{r_['eta_repo']:>9.4f}"
              f"{r_['e_centroid_benchmark']:>9.4f}{r_['e_quadrature']:>9.4f}"
              f"{r_['e_monte_carlo']:>9.4f}{r_['energy_diff_2dU']:>8.3f}"
              f"{r_['theta_centroid']:>8.4f}{r_['theta_quadrature']:>8.4f}"
              f"{r_['theta_monte_carlo']:>8.4f}{r_['theta_energy_diff']:>8.4f}"
              f"{r_['norm_sigma_exact']:>9.3f}{r_['max_intra_element_stress_dev_Pa']/1e6:>10.3f}"
              f"{r_['quadrature_vs_mc_rel']:>12.2e}{r_['identity_residual']:>11.2e}")
    print("\nMonte-Carlo over the analytic quarter annulus (points inside the mesh only):")
    for m_ in mc_rows:
        print(f"  lvl {m_['level']}  inside {m_['frac_points_inside_mesh']:.4f}  "
              f"e_mc={m_['e_mc_domain_quadrature_equivalent']:.5f}  "
              f"e_quad={m_['e_quadrature']:.5f}  rel {m_['rel_diff_quadrature']:.2e}  |  "
              f"e_mc_centroid={m_['e_mc_domain_centroid_equivalent']:.5f}  "
              f"e_centroid={m_['e_centroid_benchmark']:.5f}")


if __name__ == "__main__":
    main()
