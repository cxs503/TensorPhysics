#!/usr/bin/env python
"""Independent audit checks for TP-REMAP-CONSERVE (mission m31183, R1 re-audit).

Independence:
  - Own Sutherland-Hodgman clipping + shoelace area (written from scratch,
    different code path from src/tensorphysics/grid_to_grid_remap/overlap.py).
  - Exact analytic cell average of f(x,y)=sin(pi x) sin(pi y) over a triangle
    via Green's theorem (closed form, zero quadrature error).
  - Conservation recomputed directly from returned phi arrays (not via
    conservation_report).

Checks:
  A. partition of unity:  sum_j M[i,j] == |S_i|   (per source cell)
  B. coverage:            sum_i M[i,j] <= |T_j|;  total overlap == domain area
  C. independent overlap: M[i,j] vs own clipping, random sample
  D. conservation defect: recomputed from raw phi arrays, all fields x modes
  E. reference accuracy:  run.py quadrature ref (m=14) vs exact analytic ref
  F. independent order:   L2 vs exact analytic ref, slope fit, both modes
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from tensorphysics.grid_to_grid_remap.acceptance import (  # noqa: E402
    make_perturbed_tri_mesh,
    make_uniform_tri_mesh,
)
from tensorphysics.grid_to_grid_remap.overlap import build_overlap_table  # noqa: E402
from tensorphysics.grid_to_grid_remap.remap import (  # noqa: E402
    remap_cell_average,
    remap_p1_nodal,
)

RNG = np.random.default_rng(20261210)


# ---------------------------------------------------------------------------
# independent clipping (own implementation)
# ---------------------------------------------------------------------------
def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _seg_intersect(p1, p2, p3, p4):
    d1 = (p2[0] - p1[0], p2[1] - p1[1])
    d2 = (p4[0] - p3[0], p4[1] - p3[1])
    denom = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(denom) < 1e-300:
        return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / denom
    if -1e-12 <= t <= 1 + 1e-12:
        return (p1[0] + t * d1[0], p1[1] + t * d1[1])
    return None


def _in_tri(p, tri):
    c0 = _cross(tri[0], tri[1], p)
    c1 = _cross(tri[1], tri[2], p)
    c2 = _cross(tri[2], tri[0], p)
    neg = (c0 < -1e-15) or (c1 < -1e-15) or (c2 < -1e-15)
    pos = (c0 > 1e-15) or (c1 > 1e-15) or (c2 > 1e-15)
    return not (neg and pos)


def tri_tri_overlap_area(t1, t2):
    """Area of intersection of two triangles (own Sutherland-Hodgman)."""
    poly = [tuple(map(float, v)) for v in t1]
    for k in range(3):
        a, b = t2[k], t2[(k + 1) % 3]
        out = []
        for i in range(len(poly)):
            cur, prev = poly[i], poly[(i - 1) % len(poly)]
            cin = _cross(a, b, cur) >= -1e-15
            pin = _cross(a, b, prev) >= -1e-15
            if cin:
                if not pin:
                    q = _seg_intersect(prev, cur, a, b)
                    if q is not None:
                        out.append(q)
                out.append(cur)
            elif pin:
                q = _seg_intersect(prev, cur, a, b)
                if q is not None:
                    out.append(q)
        poly = out
        if len(poly) < 3:
            return 0.0
    s = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


# ---------------------------------------------------------------------------
# exact analytic cell average of sin(pi x) sin(pi y) over a triangle
# ---------------------------------------------------------------------------
def _int_sin(u, v):
    """int_0^1 sin(u + v t) dt, with v -> 0 limit."""
    if abs(v) < 1e-14:
        return np.sin(u)
    return (np.cos(u) - np.cos(u + v)) / v


def exact_cell_avg_tri(p0, p1, p2):
    """Exact average of sin(pi x) sin(pi y) over triangle (p0,p1,p2).

    Green with Q = -cos(pi x) sin(pi y)/pi (dQ/dx = f):
        int_T f dA = oint Q dy = sum_edges -dy/pi * int_0^1 cos(pi x(t)) sin(pi y(t)) dt
    cos a sin b = 1/2 [sin(a+b) + sin(b-a)].
    Verified: reproduces 4/pi^2 on tri (0,0),(1,0),(0,1); agrees with nested
    Gauss-Legendre p=16/24 to <4e-14 on 300 random triangles.
    """
    pts = [p0, p1, p2]
    total = 0.0
    area2 = 0.0  # 2 * signed area
    for k in range(3):
        a = pts[k]
        b = pts[(k + 1) % 3]
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        area2 += a[0] * dy - a[1] * dx
        A0, A1 = a[0], a[1]
        I = 0.5 * (
            _int_sin(np.pi * (A0 + A1), np.pi * (dx + dy))
            + _int_sin(np.pi * (A1 - A0), np.pi * (dy - dx))
        )
        total += -dy / np.pi * I
    signed_area = 0.5 * area2
    return total / signed_area


def gl_tri_avg(p0, p1, p2, p=16):
    """Nested Gauss-Legendre on reference triangle (independent cross-check)."""
    x, w = np.polynomial.legendre.leggauss(p)
    s = 0.5 * (x + 1)
    ws = 0.5 * w
    u = 0.5 * (x + 1)
    wu = 0.5 * w
    P0, P1, P2 = np.asarray(p0, float), np.asarray(p1, float), np.asarray(p2, float)
    jac = abs((P1[0] - P0[0]) * (P2[1] - P0[1]) - (P2[0] - P0[0]) * (P1[1] - P0[1]))
    area = 0.5 * jac
    total = 0.0
    for sj, wj in zip(s, ws):
        t = (1.0 - sj) * u
        X = P0[0] + sj * (P1[0] - P0[0]) + t * (P2[0] - P0[0])
        Y = P0[1] + sj * (P1[1] - P0[1]) + t * (P2[1] - P0[1])
        F = np.sin(np.pi * X) * np.sin(np.pi * Y)
        total += wj * (1.0 - sj) * np.sum(wu * F)
    return jac * total / area


def exact_cell_avg(mesh):
    tri = mesh.tri
    nodes = mesh.nodes
    out = np.empty(mesh.n_elements)
    for e in range(mesh.n_elements):
        out[e] = exact_cell_avg_tri(nodes[tri[e, 0]], nodes[tri[e, 1]], nodes[tri[e, 2]])
    return out


def quad_cell_avg(mesh, m):
    """Replicate run.py's sub-triangle centroid quadrature (for check E)."""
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
                s += np.sin(np.pi * x) * np.sin(np.pi * y)
        out[e] = s / nsub
    return out


def l2_abs(table, phi, ref):
    diff = phi - ref
    return float(np.sqrt(np.sum(diff ** 2 * table.tgt_areas)))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    report = {}

    # ---- conservation case (same params as repro_cmd) ----
    n_src, n_tgt, seed = 32, 48, 7
    src = make_perturbed_tri_mesh(n_src, jitter=0.30, seed=seed)
    tgt = make_perturbed_tri_mesh(n_tgt, jitter=0.20, seed=seed + 100)
    table = build_overlap_table(src, tgt)
    M = table.M

    # A. partition of unity per source cell
    col_sum_src = np.asarray(M.sum(axis=0)).ravel()  # per source cell
    src_areas = table.src_areas
    pu_rel = np.abs(col_sum_src - src_areas) / src_areas
    report["A_partition_of_unity"] = {
        "max_rel": float(pu_rel.max()),
        "mean_rel": float(pu_rel.mean()),
        "pass": bool(pu_rel.max() < 1e-12),
    }

    # B. coverage per target cell + total overlap
    row_sum_tgt = np.asarray(M.sum(axis=1)).ravel()  # per target cell
    tgt_areas = table.tgt_areas
    over = (row_sum_tgt - tgt_areas).max()
    report["B_coverage"] = {
        "max_excess_over_target_area": float(over),
        "total_overlap": float(M.sum()),
        "domain_area": 1.0,
        "min_coverage_frac": float((row_sum_tgt / tgt_areas).min()),
        "pass": bool(over < 1e-12 and abs(float(M.sum()) - 1.0) < 1e-12),
    }

    # C. independent overlap areas on random sample
    Mcoo = M.tocoo()
    pairs = list(zip(Mcoo.row, Mcoo.col, Mcoo.data))
    idx = RNG.choice(len(pairs), size=300, replace=False)
    max_rel = 0.0
    max_abs = 0.0
    for k in idx:
        i, j, v = pairs[k]  # i = target row, j = source col
        mine = tri_tri_overlap_area(src.nodes[src.tri[j]], tgt.nodes[tgt.tri[i]])
        scale = max(abs(v), 1e-12)
        max_rel = max(max_rel, abs(mine - v) / scale)
        max_abs = max(max_abs, abs(mine - v))
    report["C_independent_overlap"] = {
        "n_sampled": 300,
        "max_rel_diff": float(max_rel),
        "max_abs_diff": float(max_abs),
        "pass": bool(max_rel < 1e-9),
    }

    # D. conservation from raw phi arrays (independent of conservation_report)
    c = src.centroids()
    fields = {
        "smooth_sin": np.sin(np.pi * c[:, 0]) * np.sin(np.pi * c[:, 1]),
        "hot_spot": np.exp(-((c[:, 0] - 0.5) ** 2 + (c[:, 1] - 0.5) ** 2) / 0.03 ** 2),
        "thermal_front": 0.5 * (1.0 + np.tanh((c[:, 1] - 0.5) / 0.01)),
    }
    defects = {}
    worst = 0.0
    for name, phi in fields.items():
        ra = remap_cell_average(table, phi)
        rb = remap_p1_nodal(table, phi, mode="bounded")
        src_int = float(phi @ src_areas)
        for tag, res in (("average", ra), ("bounded", rb)):
            tgt_int = float(np.sum(res.phi * tgt_areas * (table.coverage > 1e-12)))
            d = abs(tgt_int - src_int) / abs(src_int)
            defects[f"{name}/{tag}"] = float(d)
            worst = max(worst, d)
    report["D_conservation_raw"] = {
        "per_field_mode": defects,
        "worst_rel_defect": float(worst),
        "pass": bool(worst <= 1e-9),
    }

    # ---- convergence: exact analytic reference ----
    conv_tgt = make_uniform_tri_mesh(64, 64)
    ref_exact = exact_cell_avg(conv_tgt)
    # cross-validate exact reference against nested Gauss-Legendre on a sample
    _tri = conv_tgt.tri
    _nodes = conv_tgt.nodes
    _samp = RNG.choice(conv_tgt.n_elements, 200, replace=False)
    _worst = 0.0
    for e in _samp:
        _worst = max(_worst, abs(exact_cell_avg_tri(_nodes[_tri[e, 0]], _nodes[_tri[e, 1]], _nodes[_tri[e, 2]])
                                 - gl_tri_avg(_nodes[_tri[e, 0]], _nodes[_tri[e, 1]], _nodes[_tri[e, 2]], 16)))
    report["E0_exact_ref_crosscheck"] = {"n_sampled": 200, "max_abs_green_vs_gl16": float(_worst),
                                         "pass": bool(_worst < 1e-12)}
    ref_quad14 = quad_cell_avg(conv_tgt, 14)
    ref_quad28 = quad_cell_avg(conv_tgt, 28)
    report["E_reference_accuracy"] = {
        "quad14_vs_exact_max_abs": float(np.abs(ref_quad14 - ref_exact).max()),
        "quad28_vs_exact_max_abs": float(np.abs(ref_quad28 - ref_exact).max()),
        "quad14_vs_quad28_max_abs": float(np.abs(ref_quad14 - ref_quad28).max()),
    }

    # F. independent observed orders vs exact reference
    def study(levels, mode, jitter, seed_base):
        rows = []
        for n in levels:
            s = make_perturbed_tri_mesh(n, jitter=jitter, seed=seed_base + n)
            t = build_overlap_table(s, conv_tgt)
            sc = s.centroids()
            phi = np.sin(np.pi * sc[:, 0]) * np.sin(np.pi * sc[:, 1])
            if mode == "average":
                r = remap_cell_average(t, phi)
            else:
                r = remap_p1_nodal(t, phi, mode="bounded")
            rows.append({"n": n, "h": 1.0 / n, "l2_exact": l2_abs(t, r.phi, ref_exact),
                         "l2_quad14": l2_abs(t, r.phi, ref_quad14)})
        hs = np.array([r["h"] for r in rows])
        ord_exact = float(np.polyfit(np.log(hs), np.log(np.array([r["l2_exact"] for r in rows])), 1)[0])
        ord_quad = float(np.polyfit(np.log(hs), np.log(np.array([r["l2_quad14"] for r in rows])), 1)[0])
        return rows, ord_exact, ord_quad

    rows_avg, ord_avg_exact, ord_avg_quad = study((4, 6, 8, 12, 16), "average", 0.25, 13)
    rows_p1, ord_p1_exact, ord_p1_quad = study((8, 16, 24, 32, 48), "bounded", 0.25, 13)
    report["F_independent_order"] = {
        "cell_avg": {
            "rows": rows_avg,
            "order_vs_exact_ref": ord_avg_exact,
            "order_vs_quad14_ref": ord_avg_quad,
            "reported": 1.0510247515373017,
            "ref": 1.0,
            "tol": 0.1,
            "pass": bool(abs(ord_avg_exact - 1.0) <= 0.1),
        },
        "p1_bounded": {
            "rows": rows_p1,
            "order_vs_exact_ref": ord_p1_exact,
            "order_vs_quad14_ref": ord_p1_quad,
            "reported": 2.031261997386354,
            "ref": 2.0,
            "tol": 0.1,
            "pass": bool(abs(ord_p1_exact - 2.0) <= 0.1),
        },
    }

    out = os.path.join(HERE, "independent_check.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
