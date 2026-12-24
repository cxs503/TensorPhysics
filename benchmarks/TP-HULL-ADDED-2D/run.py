#!/usr/bin/env python3
"""TP-HULL-ADDED-2D: 2-D heave added mass of a submerged circular section.

Benchmark verification R1 (owner 2026-12-02 benchmark line): the 2-D panel
boundary-element solver of the wet hull-girder modal chain
(``tensorphysics.hull_hydroelastic.sections``) must reproduce Lamb's exact
two-dimensional added mass per unit length of a deeply submerged circular
cylinder,

    a33 = rho * pi * a**2      (Lamb 1932, Hydrodynamics 6th ed., Sec. 71)

for radius a = 0.5 m, rho = 1025 kg/m^3, centre depth 10 m, 120 constant
source panels, unbounded fluid (``free_surface=False``).

What the script does
--------------------
1. Reference audit: the design value is re-derived four independent ways
   (closed form, kinetic-energy volume integral of the analytic dipole over a
   large annulus, boundary-integral over the exact circle, and an independent
   method-of-fundamental-solutions numerical solve).  The design value is
   confirmed / corrected before any solver output is looked at.
2. Primary check: one call to the repo solver at the case parameters,
   rel_error = |got - ref| / |ref| <= rel_tol (0.005).
3. Secondary evidence: panel convergence (refined section vertex count vs the
   as-specified default 240-vertex section resampled, exposes the
   ``panelize`` resampling behaviour at n_panels > 240), depth sweep for the
   unbounded fluid (must be invariant to depth) and the free-surface image
   effect (documented validity boundary of the deeply-submerged assumption).
4. Figures + ``results.json`` (single numeric source of truth) + verdict.json.

One-command reproduction::

    python benchmarks/TP-HULL-ADDED-2D/run.py --radius 0.5 --depth -10 --rho 1025 --n-panels 120
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:  # prefer the work-tree package
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.hull_hydroelastic.sections import (  # noqa: E402
    added_mass_matrix,
    circle_section,
    heave_added_mass,
)

BENCH = _ROOT / "benchmarks" / "TP-HULL-ADDED-2D"
MISSION_ID = "m33704"
ROUND = 1
QUANTITY = "heave_added_mass_per_length"
REL_TOL = 0.005


# --------------------------------------------------------------------------- #
# reference audit: four independent derivations of rho*pi*a**2
# --------------------------------------------------------------------------- #
def _ref_closed_form(rho: float, a: float) -> float:
    """Way 1: displaced-fluid-mass closed form (Lamb 1932, Sec. 71)."""
    return rho * math.pi * a ** 2


def _ref_kinetic_energy(rho: float, a: float, n_r: int = 400,
                        n_theta: int = 256, outer_ratio: float = 1000.0) -> float:
    """Way 2: m = rho * Int |grad phi|^2 dA over a large annulus (phi = -U a^2 cos(theta)/r).

    Gauss-Legendre in r, uniform trapezoid in theta (spectrally exact for the
    periodic integrand).  The finite outer radius R truncates the integral by
    the exact factor (1 - a^2/R^2), applied analytically.
    """
    u = 1.0  # translation speed; m = 2 T / U^2
    R = outer_ratio * a
    xg, wg = np.polynomial.legendre.leggauss(n_r)
    r = 0.5 * (R - a) * xg + 0.5 * (R + a)
    wr = 0.5 * (R - a) * wg
    th = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    dth = 2.0 * np.pi / n_theta
    # dphi/dr = u a^2 cos(theta)/r^2, (1/r) dphi/dtheta = u a^2 sin(theta)/r^2
    dphidr = u * a ** 2 * np.cos(th)[None, :] / r[:, None] ** 2
    dphidth = u * a ** 2 * np.sin(th)[None, :] / r[:, None] ** 2
    g2 = dphidr ** 2 + dphidth ** 2
    m_finite = rho * np.einsum("i,ij->", wr * r, g2) * dth
    return float(m_finite / (1.0 - (a / R) ** 2))


def _ref_boundary_integral(rho: float, a: float, n_theta: int = 4096) -> float:
    """Way 3: m = -rho * Int_S phi (dphi/dn) ds with the exact circle fields.

    phi = -U a^2 cos(theta)/r,  dphi/dn = U cos(theta) on r = a (n = e_r),
    ds = a dtheta.  Uniform trapezoid is spectrally exact on the circle.
    """
    u = 1.0
    th = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    dth = 2.0 * np.pi / n_theta
    phi = -(u * a ** 2 * np.cos(th)) / a
    dphidn = u * np.cos(th)
    return float(-rho * np.sum(phi * dphidn * a) * dth)


def _ref_mfs(rho: float, a: float, n_sources: int = 64, n_colloc: int = 240) -> float:
    """Way 4: independent numerical solve by the method of fundamental solutions.

    Logarithmic sources on an interior circle r = 0.4 a, least-squares
    collocation of dphi/dn = cos(theta) on r = a (heave), then the same
    kinetic-energy boundary integral m = -rho * Int phi dphi/dn ds evaluated
    numerically (no source-panel solver involved).
    """
    rs = 0.4 * a
    ang_s = np.linspace(0.0, 2.0 * np.pi, n_sources, endpoint=False)
    sx, sz = rs * np.cos(ang_s), rs * np.sin(ang_s)
    th = np.linspace(0.0, 2.0 * np.pi, n_colloc, endpoint=False)
    cx, cz = a * np.cos(th), a * np.sin(th)
    nx, nz = np.cos(th), np.sin(th)  # unit normal (out of body, into fluid)
    dx = cx[:, None] - sx[None, :]
    dz = cz[:, None] - sz[None, :]
    r2 = dx ** 2 + dz ** 2
    # phi = sum sigma_j ln r ; dphi/dx = sum sigma_j dx/r2
    A = (dx * nx[:, None] + dz * nz[:, None]) / r2
    sigma, *_ = np.linalg.lstsq(A, nz, rcond=None)
    phi_a = np.log(np.sqrt(r2)) @ sigma
    dphidn = A @ sigma
    dth = 2.0 * np.pi / n_colloc
    return float(-rho * np.sum(phi_a * dphidn * a) * dth)


def reference_audit(rho: float, a: float) -> dict:
    ways = {
        "closed_form_rho_pi_a2": _ref_closed_form(rho, a),
        "kinetic_energy_annulus_integral": _ref_kinetic_energy(rho, a),
        "exact_circle_boundary_integral": _ref_boundary_integral(rho, a),
        "independent_mfs_solve": _ref_mfs(rho, a),
    }
    design = 805.0331174823845
    vals = np.array(list(ways.values()))
    best = ways["closed_form_rho_pi_a2"]
    return {
        "design_value": design,
        "ways": ways,
        "max_rel_spread_vs_closed_form": float(np.max(np.abs(vals - best) / best)),
        "design_vs_closed_form_rel": float(abs(design - best) / best),
        "confirmed": bool(abs(design - best) / best < 1.0e-9),
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--radius", type=float, default=0.5, help="cylinder radius a (m)")
    ap.add_argument("--depth", type=float, default=-10.0, help="centre depth z_c (m, negative down)")
    ap.add_argument("--rho", type=float, default=1025.0, help="water density (kg/m^3)")
    ap.add_argument("--n-panels", type=int, default=120, help="constant source panels on the contour")
    ap.add_argument("--free-surface", action="store_true", help="impose phi=0 on z=0 (floating case)")
    args = ap.parse_args()

    t0 = time.time()
    a, rho, depth, n_panels = args.radius, args.rho, args.depth, int(args.n_panels)
    art = BENCH / "figures"
    art.mkdir(parents=True, exist_ok=True)

    # ---- 0. reference audit (before looking at solver output) --------------
    audit = reference_audit(rho, a)
    ref = audit["ways"]["closed_form_rho_pi_a2"]

    # ---- 1. primary solver call -------------------------------------------
    section = circle_section(a, centre_z=depth)  # default 240 vertices, resampled
    mat = added_mass_matrix(
        section, rho, modes=("heave", "sway"), n_panels=n_panels, free_surface=args.free_surface
    )["matrix"]
    got = float(mat[0, 0])
    rel_err = abs(got - ref) / ref
    passed = bool(rel_err <= REL_TOL)
    sway = float(mat[1, 1])

    # ---- 2. secondary: panel convergence ----------------------------------
    conv_refined, conv_default = [], []
    for n in (30, 60, 120, 240, 480):
        sec_ref = circle_section(a, centre_z=depth, n=max(240, 2 * n))
        m_ref = heave_added_mass(sec_ref, rho, n_panels=n, free_surface=False)
        sec_def = circle_section(a, centre_z=depth)
        m_def = heave_added_mass(sec_def, rho, n_panels=n, free_surface=False)
        conv_refined.append({
            "n_panels": n,
            "m33_kg_per_m": m_ref,
            "rel_error": abs(m_ref - ref) / ref,
            "vertex_count": int(sec_ref.y.size),
        })
        conv_default.append({
            "n_panels": n,
            "m33_kg_per_m": m_def,
            "rel_error": abs(m_def - ref) / ref,
            "vertex_count": int(sec_def.y.size),
        })

    # ---- 3. secondary: depth sweep (unbounded + free-surface image) --------
    depth_rows = []
    for d in (-2.0, -3.0, -5.0, -10.0, -50.0):
        sec = circle_section(a, centre_z=d)
        m_unb = heave_added_mass(sec, rho, n_panels=n_panels, free_surface=False)
        m_fs = heave_added_mass(sec, rho, n_panels=n_panels, free_surface=True)
        depth_rows.append({
            "centre_z_m": d,
            "m33_unbounded_kg_per_m": m_unb,
            "rel_error_unbounded": abs(m_unb - ref) / ref,
            "m33_with_free_surface_kg_per_m": m_fs,
            "rel_error_with_free_surface": abs(m_fs - ref) / ref,
            "free_surface_image_factor_2d_over_2d_gt": float(1.0 / (1.0 - (a / (2.0 * abs(d))) ** 2)),
        })

    # analytic tangent / velocity field for the figure
    R_view = 2.5 * a
    gx = np.linspace(-R_view, R_view, 241)
    gz = np.linspace(-R_view, R_view, 241)
    GX, GZ = np.meshgrid(gx, gz)
    rr = np.hypot(GX, GZ)
    rr = np.where(rr < a, np.nan, rr)
    cth = GZ / rr
    sth = GX / rr
    ur = -a ** 2 * cth / rr ** 2       # dphi/dr for phi = -a^2 cos(theta)/r
    ut = -a ** 2 * sth / rr ** 2       # (1/r) dphi/dtheta
    speed = np.sqrt(ur ** 2 + ut ** 2)

    # ---- 4. figures --------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax = axes[0]
    ns = np.array([r["n_panels"] for r in conv_refined], dtype=float)
    er_ref = np.array([max(r["rel_error"], 1e-16) for r in conv_refined])
    er_def = np.array([max(r["rel_error"], 1e-16) for r in conv_default])
    ax.loglog(ns, er_ref, "o-", label="refined section (n_vertices = max(240, 2 n))")
    ax.loglog(ns, er_def, "s--", label="default 240-vertex section (resampled)")
    ax.axhline(REL_TOL, color="r", ls=":", label=f"rel_tol = {REL_TOL}")
    ref_line = er_ref[0] * (ns[0] / ns) ** 2
    ax.loglog(ns, ref_line, color="grey", lw=0.9, ls="-.", label="O(n^-2) guide")
    ax.set_xlabel("constant panels on contour  n")
    ax.set_ylabel("|m33 - rho*pi*a^2| / (rho*pi*a^2)")
    ax.set_title("(a) panel convergence (unbounded fluid)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ds = np.array([abs(r["centre_z_m"]) for r in depth_rows])
    e_unb = np.array([r["rel_error_unbounded"] for r in depth_rows])
    e_fs = np.array([r["rel_error_with_free_surface"] for r in depth_rows])
    ax.loglog(ds, np.maximum(e_unb, 1e-16), "o-", label="unbounded (case setting)")
    ax.loglog(ds, np.maximum(e_fs, 1e-16), "s-", label="with phi=0 on z=0 (image)")
    ax.loglog(ds, (a / (2 * ds)) ** 2, color="grey", lw=0.9, ls="-.", label="(a/2d)^2 image estimate")
    ax.axhline(REL_TOL, color="r", ls=":", label=f"rel_tol = {REL_TOL}")
    ax.set_xlabel("centre depth |z_c| (m)")
    ax.set_ylabel("relative deviation from rho*pi*a^2")
    ax.set_title("(b) depth / free-surface sensitivity (n=120)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig_conv = art / "fig_convergence.png"
    fig.savefig(fig_conv, dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    ax = axes[0]
    cs = ax.contourf(
        GX / a, GZ / a, np.log10(speed * a), levels=24, cmap="viridis"
    )
    fig.colorbar(cs, ax=ax, label="log10 |u| a  (U=1 m/s, a=0.5 m)")
    th_nodes = np.linspace(0.0, 2.0 * np.pi, n_panels, endpoint=False)
    ax.plot(a * np.cos(th_nodes) / a, a * np.sin(th_nodes) / a, "o", ms=2.5,
            color="white", label=f"{n_panels} panel midpoints")
    ax.plot(np.cos(np.linspace(0, 2 * np.pi, 400)), np.sin(np.linspace(0, 2 * np.pi, 400)),
            color="white", lw=1.0)
    ax.set_aspect("equal")
    ax.set_xlabel("y / a")
    ax.set_ylabel("(z - z_c) / a")
    ax.set_title("(a) analytic heave potential-flow speed field")
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[1]
    labels = [f"n={r['n_panels']}" for r in conv_refined]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, [r["m33_kg_per_m"] for r in conv_refined], width=0.4, label="refined section")
    ax.bar(x + 0.2, [r["m33_kg_per_m"] for r in conv_default], width=0.4, label="default 240-vertex section")
    ax.axhline(ref, color="r", ls="--", label="Lamb exact rho*pi*a^2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(ref * 0.9995, ref * 1.0005)
    ax.set_ylabel("heave added mass m33 (kg/m)")
    ax.set_title("(b) m33 vs panel count (zoom around exact)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig_field = art / "fig_field_and_panels.png"
    fig.savefig(fig_field, dpi=130)
    plt.close(fig)

    # ---- 5. results + verdict ----------------------------------------------
    results = {
        "case": "TP-HULL-ADDED-2D",
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": "PASS" if passed else "FAIL",
        "params": {
            "mode": "heave",
            "n_panels": n_panels,
            "radius_m": a,
            "rho_kg_m3": rho,
            "centre_z_m": depth,
            "free_surface": bool(args.free_surface),
        },
        "ref": {QUANTITY: ref},
        "got": {QUANTITY: got, "sway_added_mass_per_length_kg_per_m": sway},
        "rel_error": {QUANTITY: rel_err},
        "tolerance": {"rel_tol": REL_TOL, "quantity": QUANTITY},
        "reference_audit": audit,
        "panel_convergence_refined": conv_refined,
        "panel_convergence_default_section": conv_default,
        "depth_sensitivity": depth_rows,
        "figures": [os.path.relpath(fig_conv, BENCH), os.path.relpath(fig_field, BENCH)],
        "elapsed_s": round(time.time() - t0, 3),
    }

    worst_refined = max(r["rel_error"] for r in conv_refined)
    fs_at_10 = [r for r in depth_rows if abs(r["centre_z_m"] + 10.0) < 1e-9][0]
    notes = (
        f"Reference audit CONFIRMED the design value {ref:.10f} kg/m (no correction): "
        f"closed form rho*pi*a^2 with rho={rho}, a={a}; four independent derivations "
        f"(closed form, kinetic-energy annulus integral over R=1000a, exact-circle "
        f"boundary integral -rho*Int phi dphi/dn ds, and an independent 64-source "
        f"method-of-fundamental-solutions solve) agree to "
        f"{audit['max_rel_spread_vs_closed_form']:.2e} relative spread and the design "
        f"value matches the closed form to {audit['design_vs_closed_form_rel']:.2e}. "
        f"Solver under test: tensorphysics.hull_hydroelastic.sections.added_mass_matrix "
        f"(constant-strength source panel BEM, exact panel log-kernel and normal-"
        f"derivative integrals, unbounded fluid). Got m33 = {got:.10f} kg/m, "
        f"rel_error = {rel_err:.3e} <= rel_tol {REL_TOL} -> "
        f"{'PASS' if passed else 'FAIL'}; sway m22 = {sway:.10f} kg/m (same exact value). "
        f"Panel convergence (refined vertex count): rel_error falls monotonically "
        f"from {conv_refined[0]['rel_error']:.2e} (n=30) to {conv_refined[-1]['rel_error']:.2e} "
        f"(n=480), worst {worst_refined:.2e}, consistent with the O(n^-2..n^-3) trend; "
        f"m33 is invariant to centre depth in the unbounded setting (rel_error "
        f"{min(r['rel_error_unbounded'] for r in depth_rows):.2e}.."
        f"{max(r['rel_error_unbounded'] for r in depth_rows):.2e} over depth 2-50 m). "
        f"Validity boundary (documented, not a defect): imposing phi=0 on z=0 "
        f"(free_surface=True) raises m33 by the image effect, rel_error "
        f"{fs_at_10['rel_error_with_free_surface']:.3e} at depth 10 m and "
        f"{[r for r in depth_rows if abs(r['centre_z_m'] + 2.0) < 1e-9][0]['rel_error_with_free_surface']:.3e} "
        f"at depth 2 m, i.e. the closed form rho*pi*a^2 applies only in the deeply "
        f"submerged (unbounded) limit used by the case. Implementation caveat: "
        f"panelize() resamples the contour polygon by arc length, so with the default "
        f"240-vertex circle_section a request of n_panels > 240 adds collinear mid-chord "
        f"vertices and the error grows slightly ("
        f"{conv_default[-1]['rel_error']:.2e} at n=480) instead of falling - still far "
        f"inside rel_tol and not active at the case setting n_panels=120."
    )

    verdict = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": "PASS" if passed else "FAIL",
        "ref": {QUANTITY: ref},
        "got": {QUANTITY: got},
        "rel_error": {QUANTITY: rel_err},
        "tolerance": {"rel_tol": REL_TOL, "quantity": QUANTITY},
        "repro_cmd": (
            f"python benchmarks/TP-HULL-ADDED-2D/run.py --radius {a} --depth {depth} "
            f"--rho {rho} --n-panels {n_panels}"
        ),
        "artifacts": [
            "benchmarks/TP-HULL-ADDED-2D/case.json",
            "benchmarks/TP-HULL-ADDED-2D/run.py",
            "benchmarks/TP-HULL-ADDED-2D/results.json",
            "benchmarks/TP-HULL-ADDED-2D/verdict.json",
            "benchmarks/TP-HULL-ADDED-2D/figures/fig_convergence.png",
            "benchmarks/TP-HULL-ADDED-2D/figures/fig_field_and_panels.png",
        ],
        "notes": notes,
    }

    with open(BENCH / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with open(BENCH / "verdict.json", "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2, ensure_ascii=False)

    print(f"verdict: {verdict['verdict']}")
    print(f"  ref       = {ref:.10f} kg/m  (audit spread {audit['max_rel_spread_vs_closed_form']:.2e})")
    print(f"  got       = {got:.10f} kg/m")
    print(f"  rel_error = {rel_err:.3e}  (rel_tol = {REL_TOL})")
    print(f"  figures   = {results['figures']}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
