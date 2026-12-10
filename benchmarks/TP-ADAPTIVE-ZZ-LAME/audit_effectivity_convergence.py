#!/usr/bin/env python
"""m31177: converged effectivity study for TP-ADAPTIVE-ZZ-LAME.

The benchmark compares the ZZ/SPR estimate ``eta`` against a *centroid-sampled*
true error.  This script establishes, with convergent numerics, what the true
energy-norm error ``||sigma_exact - sigma_h||_E`` actually is on the same meshes,
and therefore what the effectivity index ``theta = eta / e_true`` is:

  * quadrature: 7-point Dunavant rule, refined by subdividing every element
    into 4^k sub-triangles (k = 0, 1, 2) -> convergence check;
  * Monte-Carlo: barycentric sampling inside every element with 500 / 2000 /
    8000 samples per element -> statistical convergence check;
  * the benchmark's own centroid-sampled rule is recomputed for reference;
  * the effectivity sequence is reported for the adaptive chain and for the
    uniform (global red) chain up to 16384 elements.

Writes ``audit_effectivity_convergence.json`` next to this file.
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

sys.path.insert(0, HERE)
from audit_trueerror_dissection import _D5, elem_area  # noqa: E402


def subdivide(p, k):
    """Split a triangle (3x2 coordinates) into 4^k sub-triangles."""
    tris = [np.asarray(p, dtype=float)]
    for _ in range(k):
        new = []
        for t in tris:
            pts = t
            m01 = 0.5 * (pts[0] + pts[1])
            m12 = 0.5 * (pts[1] + pts[2])
            m20 = 0.5 * (pts[2] + pts[0])
            new += [np.array([pts[0], m01, m20]),
                    np.array([m01, pts[1], m12]),
                    np.array([m20, m12, pts[2]]),
                    np.array([m01, m12, m20])]
        tris = new
    return tris


def quad_error(sol, fields, S, th, k):
    """True error by 7-point Dunavant quadrature with 4^k subdivision."""
    total = 0.0
    for e, tri in enumerate(sol.mesh.tris):
        pv = sol.mesh.nodes[tri]
        for p in subdivide(pv, k):
            A = elem_area(p)
            pts = np.einsum("gk,kd->gd", _D5[:, :3], p)
            s_ex = fields.stress(pts)
            d = s_ex - sol.stress[e]
            dens = np.einsum("gi,ij,gj->g", d, S, d)
            total += float(np.sum(_D5[:, 3] * A * dens))
    return math.sqrt(total * th)


def mc_error(sol, fields, S, th, n_per_elem, seed):
    """True error by Monte-Carlo (barycentric sampling inside every element)."""
    rng = np.random.default_rng(seed)
    total = 0.0
    for e, tri in enumerate(sol.mesh.tris):
        pv = sol.mesh.nodes[tri]
        A = elem_area(pv)
        r1 = rng.random(n_per_elem)
        r2 = rng.random(n_per_elem)
        sq = np.sqrt(r1)
        bary = np.stack([1.0 - sq, sq * (1.0 - r2), sq * r2], axis=1)
        pts = np.einsum("gk,kd->gd", bary, pv)
        s_ex = fields.stress(pts)
        d = s_ex - sol.stress[e]
        dens = np.einsum("gi,ij,gj->g", d, S, d)
        total += A * float(np.mean(dens))
    return math.sqrt(total * th)


def strain_route_error(sol, fields, D, S, th, k):
    """True error via the *strain* field: int (eps_exact - eps_h)^T D (eps_exact - eps_h) dA.

    Fully independent of the stress route: it uses the analytic Lamé displacement
    gradient (not the analytic stress) and the FE strain obtained from D^-1 sigma_h.
    """
    A = fields.A
    B = fields.B
    E, nu = sol.material.E, sol.material.nu
    c = (1.0 + nu) / E

    def lame_strain(pts):
        r = np.hypot(pts[:, 0], pts[:, 1])
        ct = pts[:, 0] / r
        st = pts[:, 1] / r
        err = c * ((1.0 - 2.0 * nu) * A - B / r ** 2)
        ett = c * ((1.0 - 2.0 * nu) * A + B / r ** 2)
        return np.stack([err * ct ** 2 + ett * st ** 2,
                         err * st ** 2 + ett * ct ** 2,
                         2.0 * (err - ett) * st * ct], axis=1)

    total = 0.0
    for e, tri in enumerate(sol.mesh.tris):
        pv = sol.mesh.nodes[tri]
        eh = S @ sol.stress[e]
        for p in subdivide(pv, k):
            pts = np.einsum("gk,kd->gd", _D5[:, :3], p)
            de = lame_strain(pts) - eh
            dens = np.einsum("gi,ij,gj->g", de, D, de)
            total += float(np.sum(_D5[:, 3] * elem_area(p) * dens))
    return math.sqrt(total * th)


def centroid_error(sol, fields, S, th):
    """The benchmark's rule: exact stress sampled at element centroids."""
    d = fields.stress(sol.mesh.centroids()) - sol.stress
    dens = np.einsum("mi,ij,mj->m", d, S, d)
    return math.sqrt(float(np.sum(dens * sol.area)) * th)


def main():
    a, b, p, E, nu = 0.1, 0.25, 100e6, 200e9, 0.3
    prob = lame_problem(a, b, p, E, nu)
    fields = LameFields(a, b, p, prob.material)
    S = prob.material.compliance
    D = prob.material.D
    th = prob.material.thickness

    out = {"code": "TP-ADAPTIVE-ZZ-LAME", "mission_id": "m31177",
           "params": {"a_m": a, "b_m": b, "p_Pa": p, "E_Pa": E, "nu": nu}}

    # ---------------- adaptive chain -------------------------------------
    run = adaptive_refinement(prob, annulus_mesh(4, 8, a, b), n_steps=8,
                               reference=lambda c: fields.stress(c), recovery="spr")
    arows = []
    for lvl, (step, mesh) in enumerate(zip(run.steps, run.meshes)):
        sol = prob.solve(mesh)
        q0 = quad_error(sol, fields, S, th, 0)
        q1 = quad_error(sol, fields, S, th, 1)
        q2 = quad_error(sol, fields, S, th, 2)
        mc500 = mc_error(sol, fields, S, th, 500, 11 + lvl)
        mc2000 = mc_error(sol, fields, S, th, 2000, 22 + lvl)
        mc8000 = mc_error(sol, fields, S, th, 8000, 33 + lvl)
        mc32000 = (mc_error(sol, fields, S, th, 32000, 77 + lvl)
                   if lvl in (0, 3, 6) else None)
        st1 = strain_route_error(sol, fields, D, S, th, 1)
        st2 = strain_route_error(sol, fields, D, S, th, 2)
        ec = centroid_error(sol, fields, S, th)
        arows.append({
            "level": lvl, "n_tris": int(step.n_tris), "n_nodes": int(step.n_nodes),
            "eta": float(step.eta_total),
            "e_centroid_benchmark": ec,
            "e_quad_k0": q0, "e_quad_k1": q1, "e_quad_k2": q2,
            "e_mc_500": mc500, "e_mc_2000": mc2000, "e_mc_8000": mc8000,
            "e_mc_32000": mc32000,
            "e_strain_route_k1": st1, "e_strain_route_k2": st2,
            "theta_centroid": float(step.eta_total) / ec,
            "theta_quad_k1": float(step.eta_total) / q1,
            "theta_mc_8000": float(step.eta_total) / mc8000,
            "theta_band": [float(step.eta_total) / max(q1, mc8000),
                           float(step.eta_total) / min(q1, mc8000)],
        })
        print(f"adaptive L{lvl}: tris={step.n_tris:>6} eta={step.eta_total:8.4f} "
              f"e_cent={ec:8.4f} e_quad(k1)={q1:8.4f} e_quad(k2)={q2:8.4f} "
              f"e_strain(k1)={st1:8.4f} e_strain(k2)={st2:8.4f} e_mc8000={mc8000:8.4f} "
              f"theta_c={float(step.eta_total)/ec:6.4f} theta_q={float(step.eta_total)/q1:6.4f} "
              f"theta_mc={float(step.eta_total)/mc8000:6.4f}")
    out["adaptive"] = arows

    # ---------------- uniform chain ---------------------------------------
    urun = doubling_refinement(prob, annulus_mesh(4, 8, a, b), n_steps=4,
                                reference=lambda c: fields.stress(c), recovery="spr")
    urows = []
    for lvl, (step, mesh) in enumerate(zip(urun.steps, urun.meshes)):
        sol = prob.solve(mesh)
        q1 = quad_error(sol, fields, S, th, 1)
        mc = mc_error(sol, fields, S, th, 2000, 44 + lvl)
        ec = centroid_error(sol, fields, S, th)
        urows.append({
            "level": lvl, "n_tris": int(step.n_tris),
            "eta": float(step.eta_total),
            "e_centroid_benchmark": ec, "e_quad_k1": q1, "e_mc_2000": mc,
            "theta_centroid": float(step.eta_total) / ec,
            "theta_quad_k1": float(step.eta_total) / q1,
            "theta_mc_2000": float(step.eta_total) / mc,
        })
        print(f"uniform  L{lvl}: tris={step.n_tris:>6} eta={step.eta_total:8.4f} "
              f"e_cent={ec:8.4f} e_quad(k1)={q1:8.4f} e_mc={mc:8.4f} "
              f"theta_c={float(step.eta_total)/ec:6.4f} theta_q={float(step.eta_total)/q1:6.4f} "
              f"theta_mc={float(step.eta_total)/mc:6.4f}")
    out["uniform"] = urows

    with open(os.path.join(HERE, "audit_effectivity_convergence.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
