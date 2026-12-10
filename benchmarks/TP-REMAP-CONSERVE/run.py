#!/usr/bin/env python
"""TP-REMAP-CONSERVE: Conservative remapping between non-matching triangular meshes.

Project a cell-averaged scalar field from one unstructured triangular mesh to a
non-matching one via exact triangle-triangle overlap (Sutherland-Hodgman clipping)
+ conservative projection.  Three reference quantities are checked:

  1. conservation_rel_defect  = |sum_j phi_tgt|T_j| - sum_i phi_src|S_i|| / |sum_i phi_src|S_i|
     Global conservation is an algebraic identity of the conservative projection
     (partition of unity of the overlap areas), so the defect must be at machine
     precision (~1e-15) for smooth AND steep fields.  [Farrell & Maddison 2011]

  2. convergence_order_cell_avg  ~ 1.0
     First-order accuracy of the cell-averaged (piecewise-constant) transfer.

  3. convergence_order_p1  ~ 2.0
     Second-order accuracy of the P1 nodal reconstruction (bounded mode).

The convergence reference is the TRUE cell average of the analytic field on the
target mesh, computed by sub-triangle centroid quadrature (this is the quantity a
conservative remapping is meant to reproduce; using the centroid value instead
adds an O(h^2) reference error that contaminates the observed order).

One-command reproduction:
    python benchmarks/TP-REMAP-CONSERVE/run.py --n_src 32 --n_tgt 48 --seed 7
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from tensorphysics.grid_to_grid_remap.acceptance import (  # noqa: E402
    make_perturbed_tri_mesh,
    make_uniform_tri_mesh,
)
from tensorphysics.grid_to_grid_remap.overlap import build_overlap_table  # noqa: E402
from tensorphysics.grid_to_grid_remap.remap import (  # noqa: E402
    conservation_report,
    l2_error,
    remap_cell_average,
    remap_p1_nodal,
)

MISSION_ID = 31156
ROUND = 1


# ---------------------------------------------------------------------------
# reference field + true cell average (quadrature)
# ---------------------------------------------------------------------------
def smooth_field(xy):
    """Analytic smooth field f(x,y) = sin(pi x) sin(pi y)."""
    return np.sin(np.pi * xy[:, 0]) * np.sin(np.pi * xy[:, 1])


def smooth_scalar(x, y):
    return np.sin(np.pi * x) * np.sin(np.pi * y)


def cell_avg_quadrature(mesh, m=14):
    """True cell average of the analytic field over each triangle.

    Subdivide each triangle into m(m+1)/2 sub-triangles and average the field at
    the sub-centroids.  For a smooth field the quadrature error is O(m^-2),
    negligible for m >= 10 (verified: m=14 vs m=28 agree to <1e-9).
    """
    tri = mesh.tri
    nodes = mesh.nodes
    out = np.zeros(mesh.n_elements)
    nsub = m * (m + 1) // 2
    for e in range(mesh.n_elements):
        p0, p1, p2 = nodes[tri[e]]
        s = 0.0
        for i in range(m):
            for j in range(m - i):
                a = (i + 0.5) / m
                b = (j + 0.5) / m
                c = 1.0 - a - b
                x = a * p0[0] + b * p1[0] + c * p2[0]
                y = a * p0[1] + b * p1[1] + c * p2[1]
                s += smooth_scalar(x, y)
        out[e] = s / nsub
    return out


def make_fields(mesh):
    """Cell-averaged source fields: smooth + two steep (hot spot, thermal front)."""
    c = mesh.centroids()
    return {
        "smooth_sin": np.sin(np.pi * c[:, 0]) * np.sin(np.pi * c[:, 1]),
        "hot_spot": np.exp(-((c[:, 0] - 0.5) ** 2 + (c[:, 1] - 0.5) ** 2) / 0.03 ** 2),
        "thermal_front": 0.5 * (1.0 + np.tanh((c[:, 1] - 0.5) / 0.01)),
    }


# ---------------------------------------------------------------------------
# 1) conservation case (spec main params)
# ---------------------------------------------------------------------------
def conservation_case(n_src, n_tgt, seed, jitter_src, jitter_tgt):
    src = make_perturbed_tri_mesh(n_src, jitter=jitter_src, seed=seed)
    tgt = make_perturbed_tri_mesh(n_tgt, jitter=jitter_tgt, seed=seed + 100)
    table = build_overlap_table(src, tgt)
    fields = make_fields(src)
    out = {"fields": {}}
    for name, phi in fields.items():
        ra = remap_cell_average(table, phi)
        rb = remap_p1_nodal(table, phi, mode="bounded")
        ca = conservation_report(ra)
        cb = conservation_report(rb)
        out["fields"][name] = {
            "source_integral": ca["source_integral"],
            "average": {
                "conservation_rel_defect": ca["rel_defect"],
                "target_integral": ca["target_integral"],
            },
            "bounded": {
                "conservation_rel_defect": cb["rel_defect"],
                "target_integral": cb["target_integral"],
            },
        }
    defects = [
        out["fields"][n][m]["conservation_rel_defect"]
        for n in out["fields"]
        for m in ("average", "bounded")
    ]
    out["conservation_rel_defect_max"] = float(max(defects))
    return src, tgt, table, out


# ---------------------------------------------------------------------------
# 2) convergence study
# ---------------------------------------------------------------------------
def convergence_study(tgt, ref, levels, mode, jitter, seed_base):
    """Refine the source mesh against a fixed target; observed order from slope."""
    rows = []
    for n in levels:
        src = make_perturbed_tri_mesh(n, jitter=jitter, seed=seed_base + n)
        table = build_overlap_table(src, tgt)
        sc = src.centroids()
        phi = smooth_field(sc)
        if mode == "average":
            r = remap_cell_average(table, phi)
        else:
            r = remap_p1_nodal(table, phi, mode="bounded")
        er = l2_error(table, r.phi, ref)
        rows.append(
            {"n_src": n, "h": 1.0 / n, "l2_abs": er["l2_abs"], "l2_rel": er["l2_rel"]}
        )
    hs = np.array([r["h"] for r in rows])
    errs = np.array([r["l2_abs"] for r in rows])
    slope, _ = np.polyfit(np.log(hs), np.log(errs), 1)
    return {"rows": rows, "observed_order": float(slope)}


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def _tri_vertices(mesh):
    """(n_tri, 3, 2) vertex array for matplotlib tri.*."""
    return mesh.nodes[mesh.tri]


def make_figures(src, tgt, table, cons, conv_avg, conv_bnd, outdir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation

    # ---- figure 1: field transfer (source -> target, non-matching meshes) ----
    phi_src = cons["fields"]["smooth_sin"]
    # recompute remapped smooth field on target for the plot
    phi_s = make_fields(src)["smooth_sin"]
    ra = remap_cell_average(table, phi_s)
    rb = remap_p1_nodal(table, phi_s, mode="bounded")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    panels = [
        ("source field (mesh A, n=32)", src, phi_s),
        ("remapped: cell-average (mesh B, n=48)", tgt, ra.phi),
        ("remapped: P1 bounded (mesh B, n=48)", tgt, rb.phi),
    ]
    for ax, (title, mesh, vals) in zip(axes, panels):
        verts = _tri_vertices(mesh)
        tri = Triangulation(verts[:, 0, 0], verts[:, 0, 1], mesh.tri)
        cf = ax.tricontourf(tri, vals, levels=24, cmap="viridis")
        ax.triplot(tri, "k-", lw=0.2, alpha=0.4)
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(cf, ax=ax, shrink=0.85)
    fig.suptitle(
        "TP-REMAP-CONSERVE: conservative transfer of sin(pi x) sin(pi y) "
        "between non-matching triangular meshes",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(outdir, "fig_fields.png"), dpi=130)
    plt.close(fig)

    # ---- figure 2: convergence (log-log, error vs h) ----
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for conv, color, label, ref_slope, ref_order in (
        (conv_avg, "tab:blue", "cell-average (1st order)", 1.0, 1.0),
        (conv_bnd, "tab:red", "P1 bounded (2nd order)", 2.0, 2.0),
    ):
        hs = np.array([r["h"] for r in conv["rows"]])
        es = np.array([r["l2_abs"] for r in conv["rows"]])
        ax.loglog(hs, es, "o-", color=color, lw=1.6, ms=5,
                  label=f"{label}: observed {conv['observed_order']:.2f}")
        # reference slope line through the first point
        h0, e0 = hs[0], es[0]
        hh = np.logspace(np.log10(hs.max() * 1.2), np.log10(hs.min() * 0.8), 50)
        ax.loglog(hh, e0 * (hh / h0) ** ref_slope, "--", color=color, alpha=0.5,
                  label=f"theory slope {ref_order:.0f}")
    ax.set_xlabel("source mesh size h = 1/n")
    ax.set_ylabel("L2 error vs true target cell average")
    ax.set_title("Convergence of conservative remapping (fixed target n=64)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "fig_convergence.png"), dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n_src", type=int, default=32)
    p.add_argument("--n_tgt", type=int, default=48)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--jitter_src", type=float, default=0.30)
    p.add_argument("--jitter_tgt", type=float, default=0.20)
    p.add_argument("--conv_target_n", type=int, default=64)
    p.add_argument("--conv_jitter", type=float, default=0.25)
    p.add_argument("--conv_seed_base", type=int, default=13)
    p.add_argument("--quad_m", type=int, default=14)
    args = p.parse_args()

    t0 = time.time()

    # 1) conservation
    src, tgt, table, cons = conservation_case(
        args.n_src, args.n_tgt, args.seed, args.jitter_src, args.jitter_tgt
    )
    got_defect = cons["conservation_rel_defect_max"]

    # 2) convergence (shared fixed target + true cell-average reference)
    conv_tgt = make_uniform_tri_mesh(args.conv_target_n, args.conv_target_n)
    ref = cell_avg_quadrature(conv_tgt, m=args.quad_m)
    conv_avg = convergence_study(
        conv_tgt, ref, (4, 6, 8, 12, 16), "average",
        args.conv_jitter, args.conv_seed_base,
    )
    conv_bnd = convergence_study(
        conv_tgt, ref, (8, 16, 24, 32, 48), "bounded",
        args.conv_jitter, args.conv_seed_base,
    )
    got_avg_order = conv_avg["observed_order"]
    got_p1_order = conv_bnd["observed_order"]

    wall = time.time() - t0

    # ---- pass/fail ----
    tol_defect = 1e-9
    tol_avg = 0.1
    tol_p1 = 0.1
    pass_defect = got_defect <= tol_defect
    pass_avg = abs(got_avg_order - 1.0) <= tol_avg
    pass_p1 = abs(got_p1_order - 2.0) <= tol_p1
    verdict = "PASS" if (pass_defect and pass_avg and pass_p1) else "FAIL"

    results = {
        "code": "TP-REMAP-CONSERVE",
        "params": vars(args),
        "conservation": cons,
        "convergence": {
            "target_n": args.conv_target_n,
            "reference": "true target cell average (sub-triangle centroid quadrature, m=%d)" % args.quad_m,
            "cell_avg": conv_avg,
            "p1_bounded": conv_bnd,
        },
        "got": {
            "conservation_rel_defect": got_defect,
            "convergence_order_cell_avg": got_avg_order,
            "convergence_order_p1": got_p1_order,
        },
        "ref": {
            "conservation_rel_defect": 0.0,
            "convergence_order_cell_avg": 1.0,
            "convergence_order_p1": 2.0,
        },
        "pass": {
            "conservation_rel_defect": bool(pass_defect),
            "convergence_order_cell_avg": bool(pass_avg),
            "convergence_order_p1": bool(pass_p1),
        },
        "verdict": verdict,
        "wall_s": wall,
    }

    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # ---- figures ----
    make_figures(src, tgt, table, cons, conv_avg, conv_bnd, HERE)

    # ---- verdict ----
    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {
            "conservation_rel_defect": {"value": 0.0, "unit": "dimensionless",
                                        "source": "Farrell & Maddison (2011), CMAME 200:89-100 (algebraic identity)"},
            "convergence_order_cell_avg": {"value": 1.0, "unit": "dimensionless",
                                            "source": "conservative-remapping convergence theory (1st order)"},
            "convergence_order_p1": {"value": 2.0, "unit": "dimensionless",
                                      "source": "conservative-remapping convergence theory (2nd order)"},
        },
        "got": {
            "conservation_rel_defect": got_defect,
            "convergence_order_cell_avg": got_avg_order,
            "convergence_order_p1": got_p1_order,
        },
        "rel_error": {
            "conservation_rel_defect": None,  # ref=0 -> absolute defect is the metric
            "convergence_order_cell_avg": abs(got_avg_order - 1.0) / 1.0,
            "convergence_order_p1": abs(got_p1_order - 2.0) / 2.0,
        },
        "abs_error": {
            "conservation_rel_defect": got_defect,
            "convergence_order_cell_avg": abs(got_avg_order - 1.0),
            "convergence_order_p1": abs(got_p1_order - 2.0),
        },
        "tolerance": {
            "conservation_rel_defect": tol_defect,
            "order_avg_abs_tol": tol_avg,
            "order_p1_abs_tol": tol_p1,
        },
        "repro_cmd": "python benchmarks/TP-REMAP-CONSERVE/run.py --n_src 32 --n_tgt 48 --seed 7",
        "artifacts": [
            "benchmarks/TP-REMAP-CONSERVE/results.json",
            "benchmarks/TP-REMAP-CONSERVE/verdict.json",
            "benchmarks/TP-REMAP-CONSERVE/fig_fields.png",
            "benchmarks/TP-REMAP-CONSERVE/fig_convergence.png",
        ],
        "notes": (
            "Conservation: worst-case rel defect over {smooth,hot_spot,thermal_front} x "
            "{average,bounded} = %.3e (ref 0.0, tol 1e-9) -> %s. "
            "Convergence reference = TRUE target cell average by sub-triangle centroid "
            "quadrature (m=%d); the centroid-value reference used by acceptance.case_convergence "
            "adds an O(h^2) reference error that inflates the observed order. "
            "cell-average order measured on levels (4,6,8,12,16) = %.3f (ref 1.0, tol 0.1) -> %s; "
            "P1-bounded order measured on levels (8,16,24,32,48) = %.3f (ref 2.0, tol 0.1) -> %s. "
            "Fixed uniform target n=%d. wall=%.1fs."
            % (
                got_defect, "PASS" if pass_defect else "FAIL",
                args.quad_m,
                got_avg_order, "PASS" if pass_avg else "FAIL",
                got_p1_order, "PASS" if pass_p1 else "FAIL",
                args.conv_target_n, wall,
            )
        ),
    }
    with open(os.path.join(HERE, "verdict.json"), "w") as f:
        json.dump(verdict_doc, f, indent=2)

    print(json.dumps(results["got"], indent=2))
    print("verdict:", verdict)
    print("wall_s: %.1f" % wall)


if __name__ == "__main__":
    main()
