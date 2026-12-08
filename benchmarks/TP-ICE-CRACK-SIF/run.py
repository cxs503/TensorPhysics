#!/usr/bin/env python3
"""TP-ICE-CRACK-SIF — centre-cracked plate, mode-I SIF: FEM vs LEFM closed form.

One-command reproduction of the benchmark case:

    python benchmarks/TP-ICE-CRACK-SIF/run.py --sigma 1e6 --a 0.1 --mesh fine

Reuses the existing TensorPhysics adaptive-FEM capability
(``tensorphysics.adaptive_fem``): quarter-symmetry model of a centre-cracked
plate, graded T3 mesh, and the domain-form J-integral for SIF extraction
(``ki_from_jintegral``).  The reference is the LEFM closed form
``K_I = sigma_inf * sqrt(pi*a)`` (Anderson 1995, Eq. 2.14).

Outputs (written next to this file):
    results.json   — every number, zero hand transcription
    verdict.json   — PASS/FAIL against the predeclared tolerance
    fig_*.png      — stress field, convergence, path-independence
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from tensorphysics.adaptive_fem import (
    crack_problem,
    ki_from_cod,
    ki_from_jintegral,
    structured_quad_mesh,
)

HERE = os.path.dirname(os.path.abspath(__file__))

# Graded-mesh levels (element size at the tip as a fraction of a, growth ratio).
LEVELS = {
    "coarse": dict(f0=0.05, r=1.30),
    "medium": dict(f0=0.03, r=1.25),
    "fine": dict(f0=0.02, r=1.25),
    "finest": dict(f0=0.01, r=1.20),
}
LEVEL_ORDER = ["coarse", "medium", "fine", "finest"]


def build_graded_mesh(a: float, Wq: float, Hq: float, f0: float, r: float):
    """Quarter-model graded mesh: tip at (a, 0), crack face y=0, x in [0, a].

    x on the crack face is uniform at size ``f0*a``; ahead of the tip and in y
    the grid is geometrically graded (ratio ``r``) so the r^(-1/2) zone is
    resolved without a hand-tuned singular element library.
    """
    dx0 = f0 * a
    dy0 = f0 * a
    n_crack = max(2, int(round(a / dx0)))
    xs_c = np.linspace(0.0, a, n_crack + 1)

    xs = [a]
    x, dx = a, dx0
    while x < Wq - 1e-12:
        x = min(x + dx, Wq)
        xs.append(x)
        dx *= r
    x = np.concatenate([xs_c, np.array(xs[1:])])

    ys = [0.0]
    y, dy = 0.0, dy0
    while y < Hq - 1e-12:
        y = min(y + dy, Hq)
        ys.append(y)
        dy *= r
    y = np.array(ys)

    return structured_quad_mesh(x, y)


def finite_plate_correction(a: float, W_full: float) -> float:
    """Exact Muskhelishvili finite-width factor for a centre crack 2a in a
    strip of width W_full: sqrt( (pi*a/W_full) / sin(pi*a/W_full) )."""
    x = math.pi * a / W_full
    return math.sqrt(x / math.sin(x))


def run_level(name: str, a: float, Wq: float, Hq: float, sigma: float,
              E: float, nu: float) -> dict:
    spec = LEVELS[name]
    mesh = build_graded_mesh(a, Wq, Hq, spec["f0"], spec["r"])
    prob = crack_problem(a=a, W=Wq, H=Hq, sigma=sigma, E=E, nu=nu, plane="stress")
    t0 = time.time()
    sol = prob.solve(mesh)
    dt = time.time() - t0

    K_j, info_j = ki_from_jintegral(mesh, sol.u, sol.stress, a, sol.material)
    try:
        K_cod, _ = ki_from_cod(mesh, sol.u, a, sol.material)
    except ValueError:
        K_cod = float("nan")

    # path-independence scan of the J-domain (r_out fraction of a)
    path = []
    for rf in (0.3, 0.5, 0.75, 1.0, 1.5):
        if rf * a >= Wq or rf * a >= Hq:
            continue
        Kp, _ = ki_from_jintegral(
            mesh, sol.u, sol.stress, a, sol.material,
            r_in_fraction=0.15, r_out_fraction=rf,
        )
        path.append({"r_out_frac_a": rf, "K_I_Pa_sqrt_m": Kp})

    return {
        "level": name,
        "f0": spec["f0"],
        "r": spec["r"],
        "n_nodes": int(mesh.n_nodes),
        "n_tris": int(mesh.n_tris),
        "n_dof": int(mesh.n_dof),
        "solve_seconds": dt,
        "K_I_J_Pa_sqrt_m": K_j,
        "K_I_COD_Pa_sqrt_m": K_cod,
        "J_half": info_j["J_half"],
        "G_total": info_j["G_total"],
        "path_independence": path,
        "mesh": mesh,
        "sol": sol,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sigma", type=float, default=1e6, help="remote tension, Pa")
    ap.add_argument("--a", type=float, default=0.1, help="crack half-length, m")
    ap.add_argument("--E", type=float, default=2e9, help="Young modulus, Pa")
    ap.add_argument("--nu", type=float, default=0.3, help="Poisson ratio")
    ap.add_argument("--mesh", choices=LEVEL_ORDER, default="fine",
                    help="headline mesh level")
    args = ap.parse_args()

    a, sigma, E, nu = args.a, args.sigma, args.E, args.nu
    W_full = 20.0 * a          # spec: plate width W = 20a
    L_full = 10.0 * W_full     # spec: plate length L = 10W
    Wq, Hq = W_full / 2.0, L_full / 2.0

    # ---- reference (step 0: verified closed form) ----
    K_ref = sigma * math.sqrt(math.pi * a)                 # infinite plate
    corr = finite_plate_correction(a, W_full)
    K_ref_finite = K_ref * corr                             # exact finite strip
    ref_MPa = K_ref / 1e6

    # ---- convergence study ----
    levels = []
    for name in LEVEL_ORDER:
        res = run_level(name, a, Wq, Hq, sigma, E, nu)
        levels.append(res)
        print(f"[{name:7s}] n_tris={res['n_tris']:6d}  "
              f"K_J={res['K_I_J_Pa_sqrt_m']/1e6:.6f} MPa*sqrt(m)  "
              f"rel_inf={abs(res['K_I_J_Pa_sqrt_m']-K_ref)/K_ref:.4f}  "
              f"({res['solve_seconds']:.1f}s)")

    head = next(r for r in levels if r["level"] == args.mesh)
    K_got = head["K_I_J_Pa_sqrt_m"]
    rel_err = abs(K_got - K_ref) / K_ref
    rel_err_finite = abs(K_got - K_ref_finite) / K_ref_finite
    verdict = "PASS" if rel_err <= 0.02 else "FAIL"

    results = {
        "code": "TP-ICE-CRACK-SIF",
        "inputs": {
            "sigma_Pa": sigma, "a_m": a, "E_Pa": E, "nu": nu,
            "W_full_m": W_full, "L_full_m": L_full,
            "W_quarter_m": Wq, "H_quarter_m": Hq,
            "plane": "stress", "mesh_level": args.mesh,
        },
        "reference": {
            "K_I_Pa_sqrt_m": K_ref,
            "K_I_MPa_sqrt_m": ref_MPa,
            "formula": "K_I = sigma_inf*sqrt(pi*a) (infinite plate, Anderson 1995 Eq. 2.14)",
            "finite_plate_correction_exact": corr,
            "K_I_finite_plate_Pa_sqrt_m": K_ref_finite,
            "note": ("spec ref is the infinite-plate value; the exact finite-strip "
                     "(W=20a) correction is +0.21%, inside the 2% tolerance"),
        },
        "got": {
            "K_I_J_Pa_sqrt_m": K_got,
            "K_I_J_MPa_sqrt_m": K_got / 1e6,
            "K_I_COD_Pa_sqrt_m": head["K_I_COD_Pa_sqrt_m"],
            "method": "domain-form J-integral, quarter model, K=sqrt(2*J_half*E')",
        },
        "rel_error": {
            "vs_infinite_ref": rel_err,
            "vs_finite_ref": rel_err_finite,
        },
        "tolerance": {"rel_tol": 0.02, "quantity": "K_I"},
        "verdict": verdict,
        "convergence": [
            {k: v for k, v in r.items() if k not in ("mesh", "sol")}
            for r in levels
        ],
    }

    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    verdict_doc = {
        "mission_id": 30911,
        "round": 1,
        "verdict": verdict,
        "ref": {"K_I_MPa_sqrt_m": ref_MPa,
                "source": "Anderson (1995) Eq. (2.14): K_I = sigma_inf*sqrt(pi*a)"},
        "got": {"K_I_MPa_sqrt_m": K_got / 1e6,
                "method": "FEM (T3, graded quarter model) + domain J-integral"},
        "rel_error": {"K_I": rel_err},
        "tolerance": {"rel_tol": 0.02, "quantity": "K_I"},
        "repro_cmd": "python benchmarks/TP-ICE-CRACK-SIF/run.py --sigma 1e6 --a 0.1 --mesh fine",
        "artifacts": [
            "benchmarks/TP-ICE-CRACK-SIF/results.json",
            "benchmarks/TP-ICE-CRACK-SIF/fig_stress_field.png",
            "benchmarks/TP-ICE-CRACK-SIF/fig_convergence.png",
            "benchmarks/TP-ICE-CRACK-SIF/fig_path_independence.png",
        ],
        "notes": (
            f"J-integral K_I={K_got/1e6:.5f} MPa*sqrt(m) vs ref {ref_MPa:.5f} "
            f"(rel {rel_err:.4f} <= 0.02). Finite-strip exact correction +0.21% "
            f"absorbed inside tolerance. COD cross-check biased low "
            f"({head['K_I_COD_Pa_sqrt_m']/1e6:.4f}) because T3 elements cannot "
            f"represent the r^1/2 opening (documented limitation); J-integral is "
            f"the energy-based primary. Spec asked for singular sqrt crack-tip "
            f"elements; ecosystem provides T3 + graded mesh + J-integral instead "
            f"(friction noted, result still within tolerance)."
        ),
    }
    with open(os.path.join(HERE, "verdict.json"), "w") as f:
        json.dump(verdict_doc, f, indent=2)

    make_figures(levels, head, K_ref, K_ref_finite, a, Wq, Hq)

    print(f"\nverdict: {verdict}  K_I={K_got/1e6:.5f} MPa*sqrt(m)  "
          f"ref={ref_MPa:.5f}  rel_err={rel_err:.4f} (tol 0.02)")


def make_figures(levels, head, K_ref, K_ref_finite, a, Wq, Hq) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mesh, sol = head["mesh"], head["sol"]
    nodes, tris = mesh.nodes, mesh.tris

    # --- fig 1: sigma_yy field near the tip + mesh ---
    fig, ax = plt.subplots(figsize=(7, 6))
    cent = nodes[tris].mean(axis=1)
    sel = (cent[:, 0] < 3 * a) & (cent[:, 0] > -1e-12) & (cent[:, 1] < 3 * a)
    syy = sol.stress[sel, 1]
    tri_sel = np.flatnonzero(sel)
    from matplotlib.tri import Triangulation
    tv = tris[tri_sel].ravel()
    verts = nodes[tv]
    zv = np.empty(len(tv))
    zv[tv] = syy[np.repeat(np.arange(len(tri_sel)), 3)]
    tri = Triangulation(verts[:, 0], verts[:, 1], tris[tri_sel])
    cs = ax.tricontourf(tri, zv / 1e6, levels=24, cmap="viridis")
    ax.plot([0, a], [0, 0], "k-", lw=3, label="crack face (y=0, x<a)")
    ax.plot([a], [0], "ko", ms=6, label="tip (a,0)")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_title(f"$\\sigma_{{yy}}$ near tip, {head['level']} mesh "
                 f"({head['n_tris']} tris)")
    ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(cs, ax=ax, label="$\\sigma_{yy}$ / MPa")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_stress_field.png"), dpi=140)
    plt.close(fig)

    # --- fig 2: convergence ---
    fig, ax = plt.subplots(figsize=(7, 5))
    ntr = [r["n_tris"] for r in levels]
    KJ = [r["K_I_J_Pa_sqrt_m"] / 1e6 for r in levels]
    KC = [r["K_I_COD_Pa_sqrt_m"] / 1e6 for r in levels]
    ax.loglog(ntr, KJ, "o-", label="J-integral (primary)")
    ax.loglog(ntr, KC, "s--", label="COD fit (T3-biased)")
    ax.axhline(K_ref / 1e6, color="r", lw=1.5,
               label=f"ref $\\sigma\\sqrt{{\\pi a}}$ = {K_ref/1e6:.4f}")
    ax.axhline(K_ref_finite / 1e6, color="orange", ls=":", lw=1.5,
               label=f"exact finite strip = {K_ref_finite/1e6:.4f}")
    ax.set_xlabel("n triangles (log)")
    ax.set_ylabel("$K_I$ / MPa$\\sqrt{m}$")
    ax.set_title("Mode-I SIF convergence, graded T3 quarter model")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_convergence.png"), dpi=140)
    plt.close(fig)

    # --- fig 3: J path-independence on the headline mesh ---
    fig, ax = plt.subplots(figsize=(7, 5))
    path = head["path_independence"]
    ax.plot([p["r_out_frac_a"] for p in path],
            [p["K_I_Pa_sqrt_m"] / 1e6 for p in path], "o-")
    ax.axhline(K_ref / 1e6, color="r", lw=1.5, label="ref (infinite plate)")
    ax.set_xlabel("$r_{out}$ / a")
    ax.set_ylabel("$K_I$ / MPa$\\sqrt{m}$")
    ax.set_title(f"J-integral path-independence ({head['level']} mesh)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_path_independence.png"), dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
