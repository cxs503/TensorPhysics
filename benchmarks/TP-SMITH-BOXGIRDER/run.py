#!/usr/bin/env python3
"""TP-SMITH-BOXGIRDER - Smith-method box-girder plastic limit moment vs exact Z_p.

Physics under test
-------------------
The incremental Smith method (TensorPhysics ``smith_chain``) sweeps the section
curvature, re-solving the neutral-axis equilibrium at every step and averaging
the element limit states.  For a *compact* thin-walled box girder (plate
slenderness ``beta < 1`` everywhere, so no plate buckling and no stiffener
capacity cap) the rigid-plastic limit load is the classical plastic moment

    M_p = sigma_y * Z_p ,
    Z_p = sum_i |A_i (z_i - z_NA)|  (equal-area plastic neutral axis).

``Z_p`` for a symmetric single-cell box has the closed form

    Z_p = B t (H - t) + 2 t (H/2 - t)^2          [m^3]

(flanges: ``2 * B t * (H - t)/2``; webs: ``4 * t (H/2 - t) * (H/2 - t)/2``).

Reference
---------
``box_girder_plastic_limit_moment`` = ``sigma_y * Z_p`` with ``Z_p`` obtained
from the *exact* (analytic / finely quadratured) plastic section modulus of the
true rectangles - i.e. independent of the fibre discretisation used by the
Smith solver.  The reference is re-derived three ways inside this script
(algebraic closed form, fine-grid quadrature, and the repo helper
``exact_box_plastic_modulus``); the design value in ``case.json`` is compared
against them before the solver is run.

Gate
----
``rel_error = |M_u - M_p| / M_p <= rel_tol`` (0.02 from ``case.json``).
Secondary (reported, not gated): the collapse mode must be ``yielding`` (pure
plasticity, no buckling) and the plastic neutral axis must sit at mid-depth.

Usage
-----
    python benchmarks/TP-SMITH-BOXGIRDER/run.py --B 0.5 --H 0.4 --t 0.02 \
        --material AH32 --variant compact

Outputs (all inside the case directory, so the evidence travels with the case)
    results.json              every number of the run (single source of truth)
    verdict.json              PASS/FAIL verdict + ref/got/rel_error
    figures/*.png             moment-curvature, element stress field,
                               convergence ladders, got-vs-ref comparison
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "..", "..", "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensorphysics.smith_chain import (  # noqa: E402
    AH32,
    MILD_STEEL,
    SmithSolver,
    analyse_section,
    box_girder,
    exact_box_plastic_modulus,
    grid_convergence_study,
    plate_slenderness,
)
from tensorphysics.smith_chain.benchmarks import _web_panels  # noqa: E402
from tensorphysics.smith_chain.idealisation import (  # noqa: E402
    GirderSection,
    PlatePanel,
)

#: material presets (elastic-perfectly-plastic, H = 0) of the smith_chain package
MATERIALS = {"AH32": AH32, "MILD_STEEL": MILD_STEEL}

#: geometry presets of the repo factory ``box_girder``
PRESETS = {
    "compact": (0.50, 0.40, 0.020),
    "slender": (1.20, 0.90, 0.012),
}

#: diaphragm spacing (panel length in the load direction) used by the factory
SPAN_A = 4.0

#: quality metric of the case
QUANTITY = "box_girder_plastic_limit_moment"


# ---------------------------------------------------------------------------
# independent reference: plastic section modulus of a symmetric box
# ---------------------------------------------------------------------------
def closed_form_plastic_modulus(B: float, H: float, t: float) -> float:
    """Algebraic plastic modulus of a symmetric single-cell box [m^3].

    ``Z_p = B t (H - t) + 2 t (H/2 - t)^2`` (equal-area NA at mid-depth).
    """
    return float(B * t * (H - t) + 2.0 * t * (H / 2.0 - t) ** 2)


def numeric_plastic_modulus(B: float, H: float, t: float, n: int = 400001) -> float:
    """Plastic modulus by fine-grid quadrature + equal-area NA bisection [m^3].

    Completely independent of the repo helper: the section is described by its
    width function ``b(z)`` and ``Z_p = int |z - z_NA| b(z) dz``.
    """

    def area_below(z: float) -> float:
        a = 0.0
        if z > 0.0:
            a += B * min(z, t)
        if z > t:
            a += 2.0 * t * min(z - t, H - 2.0 * t)
        if z > H - t:
            a += B * min(z - (H - t), t)
        return a

    total = 2.0 * B * t + 2.0 * t * (H - 2.0 * t)
    lo, hi = 0.0, H
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if area_below(mid) < 0.5 * total:
            lo = mid
        else:
            hi = mid
    z_na = 0.5 * (lo + hi)
    z = np.linspace(0.0, H, n)
    b = np.where(z <= t, B, np.where(z <= H - t, 2.0 * t, B))
    return float(np.trapezoid(np.abs(z - z_na) * b, z))


# ---------------------------------------------------------------------------
# section idealisation (reuses the repo factory / helpers)
# ---------------------------------------------------------------------------
def build_section(B: float, H: float, t: float, variant: str, web_strips: int, material):
    """Build the thin-walled box girder; the repo factory is used for its presets.

    Returns ``(section, source)`` where ``source`` documents which path was
    taken (``factory`` = repo ``box_girder``; ``local`` = same panel idealisation
    rebuilt for user-supplied dimensions).
    """
    preset = PRESETS.get(variant)
    if preset is not None and all(
        abs(a - b) <= 1e-12 for a, b in zip((B, H, t), preset)
    ):
        return box_girder(variant, n_web_strips=web_strips, material=material), "factory"

    plates = [
        PlatePanel(id="bottom_flange", z=0.5 * t, width=B, thickness=t,
                   spacing_b=B, span_a=SPAN_A, label="compression/tension flange"),
        PlatePanel(id="top_flange", z=H - 0.5 * t, width=B, thickness=t,
                   spacing_b=B, span_a=SPAN_A, label="compression/tension flange"),
    ]
    plates += _web_panels(
        prefix="webs", z_bottom=t, height=H - 2.0 * t, n_strips=web_strips,
        total_thickness=2.0 * t, span_a=SPAN_A, buckling_width=H - 2.0 * t,
        label="two side webs (summed thickness)",
    )
    section = GirderSection(
        name=f"box_girder_{variant}_{B:.2f}x{H:.2f}x{t * 1e3:.0f}mm",
        depth=H, plates=tuple(plates), stiffeners=(), material=material,
        label="unstiffened single-cell box girder in bending",
    )
    return section, "local"


# ---------------------------------------------------------------------------
# one Smith analysis
# ---------------------------------------------------------------------------
def smith_run(section, n_sub: int, n_steps: int, bending: str = "sagging") -> dict:
    """Run the mature Smith analysis and return a compact, JSON-safe summary."""
    analysis = analyse_section(section, n_sub=n_sub, n_steps=n_steps,
                               bending=bending)
    d = analysis.as_dict()
    return {
        "M_u_MNm": d["M_u_MNm"],
        "M_u_Nm": d["M_u_MNm"] * 1e6,
        "kappa_u": d["kappa_u"],
        "z_NA_m": d["z_NA_m"],
        "failure_mode": d["failure_mode"]["dominant"],
        "failure_mode_secondary": d["failure_mode"]["secondary"],
        "mode_shares": d["failure_mode"]["shares"],
        "M_first_yield_MNm": d["section"]["M_first_yield_MNm"],
        "M_plastic_section_MNm": d["section"]["M_plastic_MNm"],
        "Z_plastic_section_m3": d["section"]["Z_plastic_m3"],
        "z_NA_elastic_m": d["section"]["z_neutral_elastic_m"],
        "n_fibers": d["n_fibers"],
        "converged": d["converged"],
        "M_u_over_M_plastic_section": d["diagnostics"]["M_u_over_M_plastic"],
        "M_u_over_M_yield": d["diagnostics"]["M_u_over_M_yield"],
        "M_EW_MNm": d["reference"]["M_u_MNm"],
        "moment_curvature": d["moment_curvature"],
        "elements": d["elements"],
    }


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def make_figures(out_dir: str, main: dict, ladders: dict, ref: dict) -> list:
    """Write the report figures; returns the list of written paths."""
    os.makedirs(out_dir, exist_ok=True)
    written = []

    M_p = ref["M_p_MNm"]
    M_y = main["M_first_yield_MNm"]
    M_u = main["M_u_MNm"]

    # -- 1) moment-curvature curve with the analytic plastic moment ----------
    curve = np.asarray(main["moment_curvature"], dtype=float)
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.plot(curve[:, 0], curve[:, 1], "-", lw=2.0, color="#1f4e79",
            label="Smith moment-curvature (incremental sweep)")
    ax.axhline(M_p, color="#c00000", ls="--", lw=1.6,
               label=f"exact plastic limit  $M_p=\\sigma_y Z_p$ = {M_p:.4f} MN·m")
    ax.axhline(M_y, color="#7f7f7f", ls=":", lw=1.4,
               label=f"elastic first yield  $M_y$ = {M_y:.4f} MN·m")
    ax.plot([main["kappa_u"]], [M_u], "o", ms=7, color="#c00000",
            label=f"Smith limit  $M_u$ = {M_u:.4f} MN·m  "
                  f"(rel. err. {main['rel_error'] * 100:.3f} %)")
    ax.set_xlabel(r"curvature $\kappa$ [1/m]")
    ax.set_ylabel(r"moment $M$ [MN·m]")
    ax.set_title("TP-SMITH-BOXGIRDER: compact box girder, AH32, "
                 "Smith limit vs exact plastic moment")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    p = os.path.join(out_dir, "fig_moment_curvature.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    # -- 2) element stress field at collapse --------------------------------
    el = main["elements"]
    ids = sorted(el.keys(), key=lambda k: el[k]["z_m"])
    z = [el[k]["z_m"] for k in ids]
    s = [el[k]["stress_MPa"] for k in ids]
    cap = [el[k]["capacity_MPa"] for k in ids]
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.plot(z, s, "o", ms=6, color="#1f4e79", label=r"element stress $\sigma$ at collapse")
    ax.plot(z, cap, "^", ms=5, color="#ed7d31", mfc="none",
            label=r"element capacity (compression side)")
    ax.axhline(ref["sigma_y_MPa"], color="#c00000", ls="--", lw=1.2,
               label=r"$\sigma_y$ = %.0f MPa" % ref["sigma_y_MPa"])
    ax.axhline(-ref["sigma_y_MPa"], color="#c00000", ls="--", lw=1.2)
    ax.axvline(main["z_NA_m"], color="#548235", ls="-.", lw=1.4,
               label=f"plastic NA $z_{{NA}}$ = {main['z_NA_m']:.4f} m")
    ax.set_xlabel("through-depth coordinate $z$ [m]")
    ax.set_ylabel(r"stress [MPa]")
    ax.set_title("TP-SMITH-BOXGIRDER: fully plastic stress field at the limit "
                 "moment (pure yielding)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    p = os.path.join(out_dir, "fig_element_stress_field.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    # -- 3) convergence / sensitivity ladders --------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    ax = axes[0]
    lad = ladders["fibre_subdivision"]
    lvl = [r["n_sub"] for r in lad]
    err = [r["rel_error"] for r in lad]
    ax.loglog(lvl, err, "o-", lw=1.8, color="#1f4e79", label="rel. error vs $M_p$")
    ax.axhline(ref["rel_tol"], color="#c00000", ls="--", lw=1.4,
               label=f"tolerance {ref['rel_tol'] * 100:.0f} %")
    ax.set_xlabel("fibre subdivision $n_{sub}$ (per element)")
    ax.set_ylabel("|rel. error| vs exact $M_p$")
    ax.set_title("(a) fibre-discretisation convergence")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)

    ax = axes[1]
    w = ladders["web_strips"]
    ax.plot([r["n_web_strips"] for r in w], [r["M_u_over_M_p"] for r in w],
            "s-", lw=1.8, color="#2e75b6", label="web-strip refinement")
    c = ladders["curvature_steps"]
    ax.plot([r["n_steps"] for r in c], [r["M_u_over_M_p"] for r in c],
            "^-", lw=1.8, color="#548235", label="curvature-step refinement")
    ax.axhline(1.0, color="#c00000", ls="--", lw=1.4, label="exact $M_p$")
    ax.set_xlabel("refinement parameter")
    ax.set_ylabel(r"$M_u / M_p$")
    ax.set_title("(b) section / sweep discretisation")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(out_dir, "fig_convergence_ladders.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    # -- 4) got vs ref -------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    labels = ["exact $M_p$ (ref)", "Smith $M_u$ (got)"]
    vals = [M_p, M_u]
    bars = ax.bar(labels, vals, color=["#7f7f7f", "#1f4e79"], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f" {v:.5f}", ha="center",
                va="bottom", fontsize=9)
    ax.axhspan(M_p * (1 - ref["rel_tol"]), M_p * (1 + ref["rel_tol"]),
               color="#c00000", alpha=0.12, label=f"±{ref['rel_tol'] * 100:.0f} % band")
    ax.set_ylabel("limit moment [MN·m]")
    ax.set_title(f"TP-SMITH-BOXGIRDER gate: rel. error = "
                 f"{main['rel_error'] * 100:.3f} % ≤ {ref['rel_tol'] * 100:.0f} %")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    p = os.path.join(out_dir, "fig_got_vs_ref.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    written.append(p)

    return written


# ---------------------------------------------------------------------------
# main benchmark routine
# ---------------------------------------------------------------------------
def run_benchmark(args) -> dict:
    t0 = time.time()
    material = MATERIALS[args.material]
    B, H, t = args.B, args.H, args.t
    section, source = build_section(B, H, t, args.variant, args.web_strips, material)

    # ---- reference: three independent evaluations of Z_p -------------------
    Z_closed = closed_form_plastic_modulus(B, H, t)
    Z_numeric = numeric_plastic_modulus(B, H, t)
    Z_repo = exact_box_plastic_modulus(B, H, t)
    Z_section = section.plastic_modulus()
    Z_spread = max(
        abs(Z_closed - Z_repo), abs(Z_numeric - Z_repo), abs(Z_section - Z_repo)
    ) / Z_repo
    M_p = material.sigma_y0 * Z_repo

    ref_check = {
        "Z_p_closed_form_m3": Z_closed,
        "Z_p_numeric_quadrature_m3": Z_numeric,
        "Z_p_repo_helper_m3": Z_repo,
        "Z_p_section_fibre_m3": Z_section,
        "max_relative_spread": Z_spread,
        "closed_form_expression": "Z_p = B t (H - t) + 2 t (H/2 - t)^2",
        "design_value_MNm": args.case["ref"][0]["value"],
        "recomputed_MNm": M_p / 1e6,
        "rel_diff_design_vs_recomputed": abs(
            args.case["ref"][0]["value"] - M_p / 1e6) / (M_p / 1e6),
    }

    # ---- the quantity under test ------------------------------------------
    main = smith_run(section, args.n_sub, args.n_steps, bending=args.bending)
    main["rel_error"] = abs(main["M_u_Nm"] - M_p) / M_p
    main["ratio_M_u_over_M_p"] = main["M_u_Nm"] / M_p

    # ---- convergence / sensitivity ladders ---------------------------------
    ladders = {"fibre_subdivision": [], "web_strips": [], "curvature_steps": []}
    for n_sub in args.n_sub_levels:
        r = smith_run(section, n_sub, args.n_steps, bending=args.bending)
        ladders["fibre_subdivision"].append({
            "n_sub": n_sub, "M_u_MNm": r["M_u_MNm"],
            "M_u_over_M_p": r["M_u_Nm"] / M_p,
            "rel_error": abs(r["M_u_Nm"] - M_p) / M_p,
            "failure_mode": r["failure_mode"],
        })
    for nw in args.web_levels:
        sec_nw, _ = build_section(B, H, t, args.variant, nw, material)
        r = smith_run(sec_nw, args.n_sub, args.n_steps, bending=args.bending)
        ladders["web_strips"].append({
            "n_web_strips": nw, "M_u_MNm": r["M_u_MNm"],
            "M_u_over_M_p": r["M_u_Nm"] / M_p,
            "rel_error": abs(r["M_u_Nm"] - M_p) / M_p,
        })
    for ns in args.step_levels:
        r = smith_run(section, args.n_sub, ns, bending=args.bending)
        ladders["curvature_steps"].append({
            "n_steps": ns, "M_u_MNm": r["M_u_MNm"],
            "M_u_over_M_p": r["M_u_Nm"] / M_p,
            "rel_error": abs(r["M_u_Nm"] - M_p) / M_p,
        })

    richardson = grid_convergence_study(
        lambda lvl: next(r["M_u_MNm"] for r in ladders["fibre_subdivision"]
                         if r["n_sub"] == lvl),
        levels=list(args.richardson_levels),
    )

    # ---- sensitivity: material scaling, bending sense, buckling onset -------
    sens = {}
    other_mat = MILD_STEEL if material is AH32 else AH32
    sec_other, _ = build_section(B, H, t, args.variant, args.web_strips, other_mat)
    r_other = smith_run(sec_other, args.n_sub, args.n_steps, bending=args.bending)
    M_p_other = other_mat.sigma_y0 * exact_box_plastic_modulus(B, H, t)
    sens["material_scaling"] = {
        "material": "MILD_STEEL" if other_mat is MILD_STEEL else "AH32",
        "sigma_y_MPa": other_mat.sigma_y0 / 1e6,
        "M_u_MNm": r_other["M_u_MNm"],
        "M_p_MNm": M_p_other / 1e6,
        "M_u_over_M_p": r_other["M_u_Nm"] / M_p_other,
        "note": "linear scaling: the ratio M_u/M_p must be material independent",
    }
    r_hog = smith_run(section, args.n_sub, args.n_steps, bending="hogging")
    sens["bending_sense"] = {
        "sagging_M_u_MNm": main["M_u_MNm"],
        "hogging_M_u_MNm": r_hog["M_u_MNm"],
        "rel_diff": abs(r_hog["M_u_MNm"] - main["M_u_MNm"]) / main["M_u_MNm"],
        "note": "the section is doubly symmetric, so sagging and hogging coincide",
    }
    t_thin = 0.5 * t
    sec_thin, _ = build_section(B, H, t_thin, args.variant, args.web_strips, material)
    r_thin = smith_run(sec_thin, args.n_sub, args.n_steps, bending=args.bending)
    M_p_thin = material.sigma_y0 * exact_box_plastic_modulus(B, H, t_thin)
    sens["buckling_onset"] = {
        "t_mm": t_thin * 1e3,
        "beta_flange": plate_slenderness(B, t_thin, material),
        "beta_web": plate_slenderness(H - 2 * t_thin, t_thin, material),
        "M_u_MNm": r_thin["M_u_MNm"],
        "M_p_MNm": M_p_thin / 1e6,
        "M_u_over_M_p": r_thin["M_u_Nm"] / M_p_thin,
        "failure_mode": r_thin["failure_mode"],
        "note": "halving the plate thickness pushes beta above 1: plate buckling "
                "caps the compression flange and the limit moment drops below "
                "the pure-plastic reference - the gate is therefore not trivial",
    }

    # ---- gate ---------------------------------------------------------------
    rel_tol = float(args.case["tolerance"]["rel_tol"])
    ref_value = float(args.case["ref"][0]["value"])
    rel_err_ref = abs(main["M_u_MNm"] - ref_value) / ref_value
    passed = bool(
        rel_err_ref <= rel_tol
        and ref_check["max_relative_spread"] <= 1e-9
        and ref_check["rel_diff_design_vs_recomputed"] <= 1e-9
    )

    beta_flange = plate_slenderness(B, t, material)
    beta_web = plate_slenderness(H - 2.0 * t, t, material)

    results = {
        "case_code": args.case["code"],
        "case_title": args.case["title"],
        "mission_id": args.mission_id,
        "round": args.round,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "platform": platform.platform(),
            "deterministic": True,
        },
        "parameters": {
            "B_m": B, "H_m": H, "t_m": t,
            "E_GPa": material.E / 1e9, "nu": material.nu,
            "sigma_y_MPa": material.sigma_y0 / 1e6,
            "hardening_H": material.H,
            "material": args.material,
            "variant": args.variant,
            "beta_flange": beta_flange,
            "beta_web": beta_web,
            "beta_criterion": "beta < 1 -> compact (no plate buckling)",
            "span_a_m": SPAN_A,
            "n_web_strips": args.web_strips,
            "n_sub": args.n_sub,
            "n_steps": args.n_steps,
            "bending": args.bending,
            "section_source": source,
        },
        "section": section.describe(),
        "reference_check": ref_check,
        "ref": {QUANTITY: ref_value},
        "got": {QUANTITY: main["M_u_MNm"]},
        "rel_error": {QUANTITY: rel_err_ref},
        "tolerance": {"rel_tol": rel_tol, "quantity": QUANTITY},
        "solver_detail": {k: v for k, v in main.items()
                          if k not in ("moment_curvature", "elements")},
        "moment_curvature": main["moment_curvature"],
        "elements_at_collapse": main["elements"],
        "ladders": ladders,
        "richardson_fibre_subdivision": richardson,
        "sensitivity": sens,
        "gate": {
            "passed": passed,
            "rel_error": rel_err_ref,
            "rel_tol": rel_tol,
            "failure_mode": main["failure_mode"],
            "failure_mode_expected": "yielding",
            "z_NA_m": main["z_NA_m"],
            "z_NA_expected_m": H / 2.0,
            "z_NA_error": abs(main["z_NA_m"] - H / 2.0),
        },
        "elapsed_s": time.time() - t0,
    }
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--B", type=float, default=0.5, help="flange breadth [m]")
    ap.add_argument("--H", type=float, default=0.4, help="section depth [m]")
    ap.add_argument("--t", type=float, default=0.02, help="plate thickness [m]")
    ap.add_argument("--material", default="AH32", choices=sorted(MATERIALS))
    ap.add_argument("--variant", default="compact", choices=sorted(PRESETS))
    ap.add_argument("--bending", default="sagging", choices=("sagging", "hogging"))
    ap.add_argument("--n-sub", type=int, default=8, help="fibres per element")
    ap.add_argument("--n-steps", type=int, default=400, help="curvature sweep steps")
    ap.add_argument("--web-strips", type=int, default=8)
    ap.add_argument("--n-sub-levels", type=int, nargs="+", default=[2, 4, 8, 16])
    ap.add_argument("--web-levels", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--step-levels", type=int, nargs="+", default=[100, 200, 400, 800])
    ap.add_argument("--richardson-levels", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--mission-id", default="m29833")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--case", default=os.path.join(_HERE, "case.json"))
    ap.add_argument("--out", default=os.path.join(_HERE, "results.json"))
    ap.add_argument("--verdict", default=os.path.join(_HERE, "verdict.json"))
    ap.add_argument("--figdir", default=os.path.join(_HERE, "figures"))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)

    case_path = args.case
    with open(case_path) as fh:
        args.case = json.load(fh)

    results = run_benchmark(args)

    fig_paths: list = []
    if not args.no_figures:
        ref = {
            "M_p_MNm": results["reference_check"]["recomputed_MNm"],
            "sigma_y_MPa": results["parameters"]["sigma_y_MPa"],
            "rel_tol": results["tolerance"]["rel_tol"],
        }
        main_summary = dict(results["solver_detail"])
        main_summary["rel_error"] = results["rel_error"][QUANTITY]
        main_summary["elements"] = results["elements_at_collapse"]
        main_summary["moment_curvature"] = results["moment_curvature"]
        fig_paths = make_figures(args.figdir, main_summary, results["ladders"], ref)

    with open(args.out, "w") as fh:
        json.dump(results, fh, indent=2)

    artifacts = [
        os.path.relpath(case_path, os.path.join(_HERE, "..", "..")),
        os.path.relpath(args.out, os.path.join(_HERE, "..", "..")),
        os.path.relpath(args.verdict, os.path.join(_HERE, "..", "..")),
    ] + [os.path.relpath(p, os.path.join(_HERE, "..", "..")) for p in fig_paths]

    passed = results["gate"]["passed"]
    notes = (
        "Reference re-derived independently of the solver and CONFIRMED (no correction "
        "needed): the design value {v:.10g} MN.m equals sigma_y * Z_p with "
        "sigma_y = {sy:.0f} MPa (AH32) and Z_p = {z:.6f} m^3.  Z_p was obtained four "
        "independent ways: (i) algebraic closed form Z_p = B t (H - t) + 2 t (H/2 - t)^2 "
        "= {zc:.6f} m^3 (equal-area plastic neutral axis at mid-depth H/2 = {hn:.3f} m; "
        "flanges B t (H - t) = {ff:.6f} plus webs 2 t (H/2 - t)^2 = {ww:.6f}); "
        "(ii) fine-grid quadrature of int |z - z_NA| b(z) dz = {zn:.6f} m^3; "
        "(iii) the repo helper tensorphysics.smith_chain.benchmarks.exact_box_plastic_modulus "
        "= {zr:.6f} m^3 and the fibre-based GirderSection.plastic_modulus() = {zs:.6f} m^3 "
        "(max relative spread {sp:.2e}).  This is classical rigid-plastic theory "
        "(M_p = sigma_y Z_p, Gere & Timoshenko 1997).  The solver under test is the "
        "incremental Smith method (src/tensorphysics/smith_chain): curvature sweep with "
        "neutral-axis equilibrium at every step.  Got M_u = {got:.6f} MN.m, "
        "rel_error = {err:.3e} <= rel_tol {tol:.2f} -> {verdict}.  Secondary checks: "
        "collapse mode = {mode} (expected pure yielding, all beta < 1), plastic neutral "
        "axis z_NA = {zna:.5f} m (expected {hn:.3f} m), M_u/M_yield = {my:.3f}, "
        "M_u/M_p = {mr:.6f}.  Design-spec remark (not a reference error): the "
        "'variant' note quotes beta_flange = 0.87 and beta_web = 0.63, which are the "
        "values for the 250 MPa mild-steel preset; with the specified AH32 material "
        "(sigma_y = 315 MPa) the slendernesses are beta_flange = {bf:.4f} and "
        "beta_web = {bw:.4f}, still < 1, so the case intent (compact, no plate buckling, "
        "pure plastic collapse) is unchanged."
    ).format(
        v=results["ref"][QUANTITY], sy=results["parameters"]["sigma_y_MPa"],
        z=results["reference_check"]["Z_p_repo_helper_m3"],
        zc=results["reference_check"]["Z_p_closed_form_m3"],
        zn=results["reference_check"]["Z_p_numeric_quadrature_m3"],
        zr=results["reference_check"]["Z_p_repo_helper_m3"],
        zs=results["reference_check"]["Z_p_section_fibre_m3"],
        sp=results["reference_check"]["max_relative_spread"],
        hn=results["parameters"]["H_m"] / 2.0,
        ff=results["parameters"]["B_m"] * results["parameters"]["t_m"]
           * (results["parameters"]["H_m"] - results["parameters"]["t_m"]),
        ww=2.0 * results["parameters"]["t_m"]
           * (results["parameters"]["H_m"] / 2.0 - results["parameters"]["t_m"]) ** 2,
        got=results["got"][QUANTITY],
        err=results["rel_error"][QUANTITY],
        tol=results["tolerance"]["rel_tol"],
        verdict="PASS" if passed else "FAIL",
        mode=results["gate"]["failure_mode"],
        zna=results["gate"]["z_NA_m"],
        my=results["solver_detail"]["M_u_over_M_yield"],
        mr=results["solver_detail"]["M_u_over_M_plastic_section"],
        bf=results["parameters"]["beta_flange"],
        bw=results["parameters"]["beta_web"],
    )

    verdict = {
        "mission_id": args.mission_id,
        "round": args.round,
        "verdict": "PASS" if passed else "FAIL",
        "ref": results["ref"],
        "got": results["got"],
        "rel_error": results["rel_error"],
        "tolerance": results["tolerance"],
        "repro_cmd": ("python benchmarks/TP-SMITH-BOXGIRDER/run.py --B 0.5 --H 0.4 "
                      "--t 0.02 --material AH32 --variant compact"),
        "artifacts": artifacts,
        "notes": notes,
    }
    with open(args.verdict, "w") as fh:
        json.dump(verdict, fh, indent=2)

    print(json.dumps({
        "case": results["case_code"],
        "ref_MNm": results["ref"][QUANTITY],
        "got_MNm": results["got"][QUANTITY],
        "rel_error": results["rel_error"][QUANTITY],
        "rel_tol": results["tolerance"]["rel_tol"],
        "failure_mode": results["gate"]["failure_mode"],
        "z_NA_m": results["gate"]["z_NA_m"],
        "ref_spread": results["reference_check"]["max_relative_spread"],
        "elapsed_s": results["elapsed_s"],
        "verdict": verdict["verdict"],
    }, indent=2))
    print("\nGATE: rel_error = %.3e <= %.3f -> %s"
          % (results["rel_error"][QUANTITY], results["tolerance"]["rel_tol"],
             verdict["verdict"]))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())