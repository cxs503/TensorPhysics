#!/usr/bin/env python3
"""Independent re-verification of BENCH-TP-ICE-CRACK-SIF (m30934, R1 audit of m30911).

Independence:
- ref: recomputed from first principles (K_I = sigma*sqrt(pi*a), infinite
  plate centre crack; Muskhelishvili limit of the exact strip solution).
- J-integral: recomputed with an INDEPENDENT quadrature (1-pt centroid rule
  per triangle) instead of the library's exact linear-weight integration.
- cross-checks: ki_from_cod (different extraction path) and an alternate
  J-domain (r_in=0.10a, r_out=0.75a) for path independence.

Run:  python benchmarks/TP-ICE-CRACK-SIF/audit_repro.py
Writes: benchmarks/TP-ICE-CRACK-SIF/audit_out.json
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run import build_graded_mesh  # same graded-mesh config as the benchmark

from tensorphysics.adaptive_fem import (
    crack_problem,
    ki_from_cod,
    ki_from_jintegral,
)

a, sigma, E, nu = 0.1, 1e6, 2e9, 0.3
W_full = 20.0 * a
Wq, Hq = W_full / 2.0, 10.0 * W_full / 2.0

# ---------- 1. reference, independent ----------
K_ref = sigma * math.sqrt(math.pi * a)
# exact finite-strip (Muskhelishvili) cross-check of the formula family:
x = math.pi * a / W_full
K_strip = sigma * math.sqrt(math.pi * a) * math.sqrt(x / math.sin(x))
print(f"ref infinite  K_I = {K_ref:.6f} Pa*sqrt(m) = {K_ref/1e6:.9f} MPa*sqrt(m)")
print(f"ref strip(W=20a) K_I = {K_strip:.6f} Pa*sqrt(m)  (corr {K_strip/K_ref-1:+.5%})")
print(f"spec ref 0.5605 MPa*sqrt(m) -> match: {abs(K_ref/1e6 - 0.5605) < 5e-5}")

# ---------- 2. FEM solve (same config as benchmark, 'fine' level) ----------
mesh = build_graded_mesh(a, Wq, Hq, 0.02, 1.25)
prob = crack_problem(a=a, W=Wq, H=Hq, sigma=sigma, E=E, nu=nu, plane="stress")
sol = prob.solve(mesh)
print(f"mesh fine: {mesh.n_nodes} nodes, {mesh.n_tris} tris, {mesh.n_dof} dof")

# ---------- 3. independent J quadrature (centroid rule) ----------
tip = np.array([a, 0.0])
r_in, r_out = 0.15 * a, 0.5 * a
nodes, tris = mesh.nodes, mesh.tris
r_nodes = np.hypot(nodes[:, 0] - tip[0], nodes[:, 1] - tip[1])
q = np.clip((r_out - r_nodes) / (r_out - r_in), 0.0, 1.0)

qe = q[tris]
# gradients of linear shape functions (exact for linear fields on T3)
x = nodes[tris, 0]; y = nodes[tris, 1]
b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], axis=1)
c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1)
area2 = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
area = 0.5 * area2
inv2a = 1.0 / area2

ue = sol.u[np.stack([2 * tris, 2 * tris + 1], axis=2).reshape(len(tris), 6)]
ux, uy = ue[:, 0::2], ue[:, 1::2]
dux_dx = np.einsum("mi,mi->m", b, ux) * inv2a
duy_dx = np.einsum("mi,mi->m", b, uy) * inv2a
dq_dx = np.einsum("mi,mi->m", b, qe) * inv2a
dq_dy = np.einsum("mi,mi->m", c, qe) * inv2a

sxx, syy, sxy = sol.stress[:, 0], sol.stress[:, 1], sol.stress[:, 2]
C = prob.material.compliance
W = 0.5 * np.einsum("mi,ij,mj->m", sol.stress, C, sol.stress)
integrand = (sxx * dux_dx + sxy * duy_dx - W) * dq_dx + (sxy * dux_dx + syy * duy_dx) * dq_dy
J_half_cent = float(np.sum(integrand * area))
E_eff = prob.material.E_eff
K_cent = math.sqrt(2.0 * J_half_cent * E_eff)

K_lib, info = ki_from_jintegral(mesh, sol.u, sol.stress, a, prob.material)
print(f"J_half (my centroid quadrature) = {J_half_cent:.6e}  K = {K_cent/1e6:.9f} MPa*sqrt(m)")
print(f"J_half (library)                = {info['J_half']:.6e}  K = {K_lib/1e6:.9f} MPa*sqrt(m)")
print(f"quadrature agreement: {abs(K_cent-K_lib)/K_lib:.2e} rel")

# ---------- 4. independent extraction paths ----------
K_cod, _ = ki_from_cod(mesh, sol.u, a, prob.material)
K_alt, _ = ki_from_jintegral(mesh, sol.u, sol.stress, a, prob.material,
                             r_in_fraction=0.10, r_out_fraction=0.75)
print(f"K from COD fit        = {K_cod/1e6:.6f} MPa*sqrt(m)  (rel vs ref {abs(K_cod-K_ref)/K_ref:.4%})")
print(f"K from alt J domain   = {K_alt/1e6:.6f} MPa*sqrt(m)  (path-indep spread {abs(K_alt-K_lib)/K_lib:.2e})")

# ---------- 5. verdict numbers ----------
rel = abs(K_lib - K_ref) / K_ref
rel_finite = abs(K_lib - K_strip) / K_strip
print(f"\nHEADLINE (fine, J-integral): got = {K_lib/1e6:.9f} MPa*sqrt(m)")
print(f"rel vs infinite ref = {rel:.6f}  (tol 0.02) -> {'PASS' if rel <= 0.02 else 'FAIL'}")
print(f"rel vs exact strip  = {rel_finite:.6f}")

out = {
    "K_ref_Pa_sqrt_m": K_ref,
    "K_ref_MPa_sqrt_m": K_ref / 1e6,
    "K_strip_exact_Pa_sqrt_m": K_strip,
    "strip_correction": K_strip / K_ref - 1.0,
    "K_J_library_Pa_sqrt_m": K_lib,
    "K_J_centroid_Pa_sqrt_m": K_cent,
    "J_half_library": info["J_half"],
    "J_half_centroid": J_half_cent,
    "K_cod_Pa_sqrt_m": K_cod,
    "K_J_alt_domain_Pa_sqrt_m": K_alt,
    "path_indep_spread": abs(K_alt - K_lib) / K_lib,
    "rel_vs_infinite_ref": rel,
    "rel_vs_strip_ref": rel_finite,
    "verdict": "PASS" if rel <= 0.02 else "FAIL",
}
with open(os.path.join(HERE, "audit_out.json"), "w") as f:
    json.dump(out, f, indent=2)
print(f"wrote {os.path.join(HERE, 'audit_out.json')}")
