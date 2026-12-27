#!/usr/bin/env python3
"""Figures for TP-PLATE-CLAMPED-SQUARE, generated from results.json only.

Every number plotted is read from ``results.json`` / ``ref_audit.json``
(no hand-copied values)::

    python benchmarks/TP-PLATE-CLAMPED-SQUARE/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent
FIG_DIR = BENCH_DIR / "figures"


def main() -> int:
    res = json.loads((BENCH_DIR / "results.json").read_text())
    audit = json.loads((BENCH_DIR / "ref_audit.json").read_text())
    FIG_DIR.mkdir(exist_ok=True)

    a = res["params"]["a_m"]
    w_fem = np.array(res["w_fem_gate"])
    w_ritz = np.array(res["w_ritz_gate"])
    n = w_fem.shape[0]
    x = np.linspace(0.0, a, n)
    gate = res["gate_mesh"]
    ref = res["reference"]

    # ---------------------------------------------------------------- fig 1
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    cf = ax.contourf(x, x, w_fem * 1e6, levels=24, cmap="viridis")
    ax.contour(x, x, w_fem * 1e6, levels=8, colors="w", linewidths=0.5, alpha=0.6)
    fig.colorbar(cf, ax=ax, label="w [um]")
    ax.plot([a / 2], [a / 2], "r+", ms=12, mew=2)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"FEM deflection field, clamped square plate\n"
                 f"{gate['nx']}x{gate['ny']} BFS elements, "
                 f"w_max = {gate['w_c_m'] * 1e6:.4f} um")
    ax.set_aspect("equal")

    ax = axes[1]
    c = n // 2
    ax.plot(x, w_fem[c, :] * 1e6, "o-", ms=3, lw=1.6, label="FEM (gate mesh) along y = a/2")
    ax.plot(x, w_ritz[c, :] * 1e6, "--", lw=1.6, label="independent Ritz (beam eigenfunctions)")
    ax.axhline(ref["w_max_closed_form_m"] * 1e6, color="k", ls=":", lw=1.2,
               label=f"closed form alpha = {ref['alpha_ref']} -> {ref['w_max_closed_form_m'] * 1e6:.4f} um")
    ax.axhline(ref["w_max_independent_converged_m"] * 1e6, color="crimson", ls="-.", lw=1.2,
               label=f"converged alpha = {ref['alpha_independent_converged']:.7f} -> "
                     f"{ref['w_max_independent_converged_m'] * 1e6:.4f} um")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("w [um]")
    ax.set_title("Centre-line profile vs independent reference")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower center")
    fig.savefig(FIG_DIR / "fig1_deflection_field.png", dpi=78, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- fig 2
    meshes = res["meshes"]
    nx = np.array([m["nx"] for m in meshes], dtype=float)
    alpha = np.array([m["alpha"] for m in meshes])
    fd = audit["route2_finite_difference"]
    ritz = audit["route3_ritz_beam_eigenfunctions"]

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0))
    ax = axes[0]
    ax.loglog(nx, alpha, "o-", lw=1.6, label="FEM (BFS, clamped)")
    ax.axhline(ref["alpha_ref"], color="k", ls=":", lw=1.2, label="Timoshenko alpha = 0.00126")
    ax.axhline(fd["alpha_richardson"], color="crimson", ls="-.", lw=1.2,
               label=f"FD Richardson = {fd['alpha_richardson']:.7f}")
    ax.axhline(ritz["alpha"], color="darkgreen", ls="--", lw=1.2,
               label=f"Ritz 16 modes = {ritz['alpha']:.7f}")
    ax.set_xlabel("elements per side")
    ax.set_ylabel("alpha = w_c D / (q a^4)")
    ax.set_title("Convergence of the centre-deflection coefficient")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7.5)

    ax = axes[1]
    labels = list(res["rel_error"].keys())
    vals = [100.0 * res["rel_error"][k] for k in labels]
    short = ["w_max vs verified\nclosed form", "w_max vs\ndesign sheet",
             "D (element\npatch test)", "w_max vs independent\nconverged"]
    colors = ["tab:blue", "tab:cyan", "tab:gray", "tab:green"]
    bars = ax.bar(range(len(vals)), vals, color=colors[:len(vals)])
    ax.axhline(100.0 * res["tolerance"]["rel_tol"], color="r", ls="--", lw=1.4,
               label=f"tolerance {100.0 * res['tolerance']['rel_tol']:.0f} %")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 10.0)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(short[:len(vals)], fontsize=7.5)
    ax.set_ylabel("relative error [%]")
    ax.set_title(f"Gate mesh {gate['nx']}x{gate['ny']} -> {res['verdict']}")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.3, f"{v:.4g}", ha="center", fontsize=7)
    ax.grid(alpha=0.3, axis="y", which="both")
    ax.legend(fontsize=8)

    ax = axes[2]
    nus = [r["nu"] for r in res["nu_sensitivity"]]
    als = [r["alpha"] for r in res["nu_sensitivity"]]
    ax.plot(nus, als, "s-", color="tab:purple", lw=1.6)
    ax.axhline(ref["alpha_ref"], color="k", ls=":", lw=1.2, label="Timoshenko 0.00126")
    ax.set_xlabel("Poisson ratio nu")
    ax.set_ylabel("alpha")
    ax.set_ylim(0.00120, 0.00130)
    ax.set_title("Sensitivity: clamped-plate alpha is nu-free\n"
                 "(nu enters only through D)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(FIG_DIR / "fig2_convergence_and_errors.png", dpi=78, bbox_inches="tight")
    plt.close(fig)

    for f in sorted(FIG_DIR.glob("*.png")):
        print(f"{f.name}: {f.stat().st_size / 1024:.1f} kB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
