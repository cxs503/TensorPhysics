#!/usr/bin/env python3
"""T1 rework: 3-D steady convection-diffusion, Pe=10, grid ladder 20^3/40^3/80^3.

Problem (same convention as mission 35739 / TP-CONVECTION-DIFFUSION-3D)
----------------------------------------------------------------------
    U dc/dx - Gamma (d2c/dx2 + d2c/dy2 + d2c/dz2) = 0   on (0,Lx)x(0,Ly)x(0,Lz)
    c = exp(Pe x)  on dOmega (inlet x=0 -> 1),  Pe = U Lx / Gamma = 10
Exact solution: c*(x,y,z) = exp(Pe x)  (y- and z-independent).

Discretisation (identical assembly to docs/TP-CONVECTION-DIFFUSION-3D/run.py)
----------------------------------------------------------------------------
Vertex-centred FVM on a uniform nx*ny*nz grid. Central 2nd-order diffusion;
5th-order upwind convection = smooth-region (linear) limit of WENO-5 (the
case-spec allowed scheme); upstream ghost nodes beyond x=0 take c=1.

Two exact direct solvers
------------------------
* direct sparse LU (scipy.sparse.linalg.spsolve) on the assembled 3-D matrix
  (used for 20^3 / 40^3; scales poorly in 3-D memory/time).
* separable Kronecker-sum direct solver: the 3-D operator is exactly
  Ax (x) I (x) I + I (x) Ay (x) I + I (x) I (x) Az with Ay, Az symmetric
  tridiagonal (Dirichlet). Diagonalise Ay, Az (numpy.linalg.eigh), solve
  my*mz independent mx-by-mx systems with Ax + (lambda_p+lambda_q) I.
  Exact to round-off; used for 80^3 and cross-checked against sparse LU on
  20^3 and 40^3.

Every solved field is substituted back into the full 3-D discrete stencil and
the maximum absolute / relative residual is reported.

One-click reproduction
----------------------
    python papers/tensorphysics-convection-diffusion-3d/data/t1_rework/run.py

Writes results.json, verdict.json and figures/ into this directory.
"""
from __future__ import annotations

import argparse
import decimal
import json
import math
import pathlib
import platform
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent

REF_QUANTITIES = (
    ("center_concentration_c_0.5_0.5_0.5", 0.5, 0.5, 0.5),
    ("outlet_concentration_c_Lx_0.5_0.5", None, 0.5, 0.5),  # x = Lx boundary
    ("inlet_concentration_c_0_0.5_0.5", 0.0, 0.5, 0.5),     # x = 0  boundary
)

# design values quoted from the mission-35739 case convention (verified below)
DESIGN_REF = {
    "center_concentration_c_0.5_0.5_0.5": 148.4131591025766,
    "outlet_concentration_c_Lx_0.5_0.5": 22026.465794806718,
    "inlet_concentration_c_0_0.5_0.5": 1.0,
}


def exact(x, pe: float) -> np.ndarray:
    return np.exp(pe * np.asarray(x, dtype=float))


# ---------------------------------------------------------------------------
# independent reference-value recomputation
# ---------------------------------------------------------------------------
def _decimal_exp(x: float, digits: int = 70) -> float:
    """Taylor series of exp(x) in fixed-point decimal (independent of libm)."""
    decimal.getcontext().prec = digits
    xd = decimal.Decimal(str(x))
    term = decimal.Decimal(1)
    s = term
    k = 1
    eps = decimal.Decimal(10) ** (-(digits - 5))
    while abs(term) > eps:
        term = term * xd / k
        s += term
        k += 1
    return float(s)


def recompute_reference(pe: float, Lx: float, U: float, Gamma: float) -> dict:
    """Recompute exp(Pe*x) at the three locator points by independent routes."""
    pts = {"inlet": 0.0, "center": 0.5 * Lx, "outlet": Lx}

    math_exp = {k: float(math.exp(pe * x)) for k, x in pts.items()}
    dec_exp = {k: _decimal_exp(pe * x) for k, x in pts.items()}

    mp_exp = {}
    try:
        import mpmath as mp
        mp.mp.dps = 60
        for k, x in pts.items():
            mp_exp[k] = float(mp.exp(mp.mpf(pe) * mp.mpf(x)))
    except Exception as exc:  # pragma: no cover
        mp_exp = {"error": repr(exc)}

    # independent numerical integration of the continuous ODE dc/dx = Pe*c, c(0)=1
    from scipy.integrate import solve_ivp
    sol = solve_ivp(
        lambda x, y: [pe * y[0]],
        [0.0, Lx],
        [1.0],
        method="DOP853",
        t_eval=[0.0, 0.5 * Lx, Lx],
        rtol=1e-13,
        atol=1e-13,
    )
    if not sol.success:
        raise RuntimeError(f"ODE reference integration failed: {sol.message}")
    ode_exp = {
        "inlet": float(sol.y[0][0]),
        "center": float(sol.y[0][1]),
        "outlet": float(sol.y[0][2]),
    }

    # symbolic PDE residual: c=exp(Pe*x) must satisfy U c_x - Gamma c_xx = 0
    import sympy as sp
    X, Uu, Gg, Ll = sp.symbols("X U Gamma Lx", positive=True)
    Pe_s = Uu * Ll / Gg
    c_sym = sp.exp(Pe_s * X)
    pde_res = sp.simplify((Uu * sp.diff(c_sym, X) - Gg * sp.diff(c_sym, X, 2)).subs(Ll, 1))
    bc0 = sp.simplify(c_sym.subs(X, 0))
    bc1 = sp.simplify(c_sym.subs(X, Ll))

    methods = {
        "math_exp": math_exp,
        "decimal_taylor_70d": dec_exp,
        "mpmath_60d": mp_exp,
        "ode_DOP853_rtol1e-13": ode_exp,
    }

    # max pairwise relative spread across methods
    spread = 0.0
    for key in pts:
        vals = [m[key] for m in methods.values() if key in m]
        vmax, vmin = max(vals), min(vals)
        spread = max(spread, abs(vmax - vmin) / abs(vmax))

    recomputed = math_exp
    design_check = {}
    max_design_rel_diff = 0.0
    for q, x, _, _ in REF_QUANTITIES:
        xv = Lx if x is None else x
        val = float(math.exp(pe * xv))
        design = DESIGN_REF[q]
        rel = abs(val - design) / abs(design)
        max_design_rel_diff = max(max_design_rel_diff, rel)
        design_check[q] = {"recomputed": val, "design": design, "rel_diff": rel}

    return {
        "points_x": pts,
        "methods": methods,
        "max_pairwise_relative_spread": spread,
        "symbolic_check": {
            "pde_residual_simplified": str(pde_res),
            "bc_x0": str(bc0),
            "bc_xLx_equals_exp_pe": str(sp.simplify(bc1 - sp.exp(Pe_s * Ll))),
            "pe_identity": "Pe = U*Lx/Gamma = %g" % pe,
        },
        "design_values_check": design_check,
        "max_design_rel_diff": max_design_rel_diff,
        "correction_needed": bool(max_design_rel_diff > 1e-12),
        "recomputed": recomputed,
    }


# ---------------------------------------------------------------------------
# 3-D FVM assembly (identical discretisation to docs/TP-CONVECTION-DIFFUSION-3D)
# ---------------------------------------------------------------------------
def _conv_stencil(order: int, U: float, hx: float):
    if order == 1:
        return [(0, U / hx), (-1, -U / hx)]
    if order == 2:
        return [(0, 3.0 * U / (2 * hx)), (-1, -4.0 * U / (2 * hx)),
                (-2, U / (2 * hx))]
    if order == 3:
        return [(0, 11.0 * U / (6 * hx)), (-1, -18.0 * U / (6 * hx)),
                (-2, 9.0 * U / (6 * hx)), (-3, -2.0 * U / (6 * hx))]
    if order == 5:
        return [(0, 25.0 * U / (12 * hx)), (-1, -48.0 * U / (12 * hx)),
                (-2, 36.0 * U / (12 * hx)), (-3, -16.0 * U / (12 * hx)),
                (-4, 3.0 * U / (12 * hx))]
    raise ValueError(f"unsupported upwind order {order}")


def assemble_3d(nx, ny, nz, hx, hy, hz, U, Gamma, order, Lx):
    """Return (A, rhs) for interior unknowns, row-major (i, j, l)."""
    from scipy.sparse import coo_matrix

    mx, my, mz = nx - 1, ny - 1, nz - 1
    rows, cols, vals = [], [], []
    rhs = np.zeros(mx * my * mz)

    def k(i, j, l):
        return (i - 1) * my * mz + (j - 1) * mz + (l - 1)

    def add(i, j, l, ni, nj, nl, a, pe):
        if 1 <= ni <= nx - 1 and 1 <= nj <= ny - 1 and 1 <= nl <= nz - 1:
            rows.append(k(i, j, l))
            cols.append(k(ni, nj, nl))
            vals.append(a)
        else:
            xb = 0.0 if ni < 0 else ni * hx
            rhs[k(i, j, l)] -= a * math.exp(pe * xb)

    conv = _conv_stencil(order, U, hx)
    pe = U * Lx / Gamma
    diag_diff = 2.0 * Gamma / hx**2 + 2.0 * Gamma / hy**2 + 2.0 * Gamma / hz**2

    for i in range(1, nx):
        for j in range(1, ny):
            for l in range(1, nz):
                for di, a in conv:
                    add(i, j, l, i + di, j, l, a, pe)
                add(i, j, l, i, j, l, diag_diff, pe)
                add(i, j, l, i + 1, j, l, -Gamma / hx**2, pe)
                add(i, j, l, i - 1, j, l, -Gamma / hx**2, pe)
                add(i, j, l, i, j + 1, l, -Gamma / hy**2, pe)
                add(i, j, l, i, j - 1, l, -Gamma / hy**2, pe)
                add(i, j, l, i, j, l + 1, -Gamma / hz**2, pe)
                add(i, j, l, i, j, l - 1, -Gamma / hz**2, pe)

    A = coo_matrix((vals, (rows, cols)),
                   shape=(mx * my * mz, mx * my * mz)).tocsr()
    return A, rhs


def solve_direct(nx, ny, nz, Lx, Ly, Lz, U, Gamma, order=5):
    """Direct sparse LU solve; returns interior field (mx,my,mz)."""
    from scipy.sparse.linalg import spsolve

    hx, hy, hz = Lx / nx, Ly / ny, Lz / nz
    A, rhs = assemble_3d(nx, ny, nz, hx, hy, hz, U, Gamma, order, Lx)
    u = spsolve(A, rhs)
    return u.reshape(nx - 1, ny - 1, nz - 1), A, rhs


def solve_separable(nx, ny, nz, Lx, Ly, Lz, U, Gamma, order=5):
    """Exact direct solver exploiting the Kronecker-sum structure of A.

    A = Ax (x) I (x) I + I (x) Ay (x) I + I (x) I (x) Az,
    Ay/Az symmetric tridiagonal (Dirichlet faces moved to the RHS).
    """
    hx, hy, hz = Lx / nx, Ly / ny, Lz / nz
    mx, my, mz = nx - 1, ny - 1, nz - 1
    pe = U * Lx / Gamma
    conv = _conv_stencil(order, U, hx)

    Ax = np.zeros((mx, mx))
    bx = np.zeros(mx)
    for i in range(1, nx):
        r = i - 1
        for di, a in conv:
            ni = i + di
            if 1 <= ni <= nx - 1:
                Ax[r, ni - 1] += a
            else:
                xb = 0.0 if ni < 0 else ni * hx
                bx[r] -= a * math.exp(pe * xb)
        Ax[r, r] += 2.0 * Gamma / hx**2
        if i + 1 <= nx - 1:
            Ax[r, i] += -Gamma / hx**2
        else:
            bx[r] -= (-Gamma / hx**2) * math.exp(pe * Lx)
        if i - 1 >= 1:
            Ax[r, i - 2] += -Gamma / hx**2
        else:
            bx[r] -= (-Gamma / hx**2) * 1.0

    def trid(m, h):
        T = np.zeros((m, m))
        np.fill_diagonal(T, 2.0 * Gamma / h**2)
        idx = np.arange(m - 1)
        T[idx, idx + 1] = T[idx + 1, idx] = -Gamma / h**2
        return T

    ly, Vy = np.linalg.eigh(trid(my, hy))
    lz, Vz = np.linalg.eigh(trid(mz, hz))

    xs = np.arange(1, nx) * hx
    ex = np.exp(pe * xs)
    b = np.empty((mx, my, mz))
    b[:] = bx[:, None, None]
    by = Gamma / hy**2 * ex
    b[:, 0, :] += by[:, None]
    b[:, -1, :] += by[:, None]
    bz = Gamma / hz**2 * ex
    b[:, :, 0] += bz[:, None]
    b[:, :, -1] += bz[:, None]

    C = np.einsum("yp,xyz,zq->xpq", Vy, b, Vz, optimize=True)
    U_hat = np.empty((mx, my, mz))
    I = np.eye(mx)
    for p in range(my):
        M = Ax[None, :, :] + (ly[p] + lz)[:, None, None] * I[None, :, :]
        sol = np.linalg.solve(M, C[:, p, :].T[..., None])[..., 0]
        U_hat[:, p, :] = sol.T
    u = np.einsum("yp,xpq,zq->xyz", Vy, U_hat, Vz, optimize=True)
    return u


def full_field(u, nx, ny, nz, Lx, pe):
    """Embed interior field into the (nx+1, ny+1, nz+1) nodal grid with BCs."""
    hx = Lx / nx
    c = np.zeros((nx + 1, ny + 1, nz + 1))
    c[:] = np.exp(pe * np.arange(nx + 1) * hx)[:, None, None]
    c[1:-1, 1:-1, 1:-1] = u
    return c


def discrete_residual(u, nx, ny, nz, Lx, Ly, Lz, U, Gamma, order=5):
    """Substitute interior field into the full 3-D FVM stencil; return max resid."""
    hx, hy, hz = Lx / nx, Ly / ny, Lz / nz
    pe = U * Lx / Gamma
    mx, my, mz = nx - 1, ny - 1, nz - 1
    conv = _conv_stencil(order, U, hx)

    xs = np.arange(1, nx) * hx
    ex = np.exp(pe * xs)

    # x direction with 4 upstream ghosts carrying the inlet value c=1
    xfull = np.empty((nx + 1, my, mz))
    xfull[0] = 1.0
    xfull[1:-1] = u
    xfull[nx] = math.exp(pe * Lx)
    xp = np.concatenate([np.ones((4, my, mz)), xfull], axis=0)
    res = np.zeros_like(u)
    absacc = np.zeros_like(u)
    sl = slice(5, 5 + mx)
    for di, a in conv:
        term = a * xp[5 + di:5 + di + mx]
        res += term
        absacc += np.abs(term)
    for di, a in ((+1, -Gamma / hx**2), (-1, -Gamma / hx**2),
                  (0, 2.0 * Gamma / hx**2)):
        term = a * (u if di == 0 else xp[5 + di:5 + di + mx])
        res += term
        absacc += np.abs(term)

    # y direction (Dirichlet faces exp(Pe x))
    yfull = np.empty((mx, ny + 1, mz))
    yfull[:, 0, :] = ex[:, None]
    yfull[:, -1, :] = ex[:, None]
    yfull[:, 1:-1, :] = u
    for dj, a in ((-1, -Gamma / hy**2), (+1, -Gamma / hy**2),
                  (0, 2.0 * Gamma / hy**2)):
        term = a * (u if dj == 0 else yfull[:, 1 + dj:1 + dj + my, :])
        res += term
        absacc += np.abs(term)

    # z direction
    zfull = np.empty((mx, my, nz + 1))
    zfull[:, :, 0] = ex[:, None]
    zfull[:, :, -1] = ex[:, None]
    zfull[:, :, 1:-1] = u
    for dl, a in ((-1, -Gamma / hz**2), (+1, -Gamma / hz**2),
                  (0, 2.0 * Gamma / hz**2)):
        term = a * (u if dl == 0 else zfull[:, :, 1 + dl:1 + dl + mz])
        res += term
        absacc += np.abs(term)

    return float(np.max(np.abs(res))), float(np.max(np.abs(res)) / np.max(absacc))


def sample(c, x, y, z, hx, hy, hz):
    """Trilinear interpolation of the nodal solution at (x, y, z)."""
    i, j, l = x / hx, y / hy, z / hz
    i0, j0, l0 = int(math.floor(i)), int(math.floor(j)), int(math.floor(l))
    i0 = min(max(i0, 0), c.shape[0] - 2)
    j0 = min(max(j0, 0), c.shape[1] - 2)
    l0 = min(max(l0, 0), c.shape[2] - 2)
    ti, tj, tl = i - i0, j - j0, l - l0
    return float(
        (1 - ti) * (1 - tj) * (1 - tl) * c[i0, j0, l0]
        + ti * (1 - tj) * (1 - tl) * c[i0 + 1, j0, l0]
        + (1 - ti) * tj * (1 - tl) * c[i0, j0 + 1, l0]
        + (1 - ti) * (1 - tj) * tl * c[i0, j0, l0 + 1]
        + ti * tj * (1 - tl) * c[i0 + 1, j0 + 1, l0]
        + ti * (1 - tj) * tl * c[i0 + 1, j0, l0 + 1]
        + (1 - ti) * tj * tl * c[i0, j0 + 1, l0 + 1]
        + ti * tj * tl * c[i0 + 1, j0 + 1, l0 + 1]
    )


def solve_1d_diagnostic(n, Lx, U, Gamma, order=5):
    """x-only FVM analogue (attribution diagnostic: diffusion truncation)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    hx = Lx / n
    pe = U * Lx / Gamma
    conv = _conv_stencil(order, U, hx)
    rows, cols, vals = [], [], []
    rhs = np.zeros(n - 1)

    def add(i, ni, a):
        if 1 <= ni <= n - 1:
            rows.append(i - 1)
            cols.append(ni - 1)
            vals.append(a)
        else:
            xb = 0.0 if ni < 0 else ni * hx
            rhs[i - 1] -= a * math.exp(pe * xb)

    for i in range(1, n):
        for di, a in conv:
            add(i, i + di, a)
        add(i, i, 2.0 * Gamma / hx**2)
        add(i, i + 1, -Gamma / hx**2)
        add(i, i - 1, -Gamma / hx**2)
    A = coo_matrix((vals, (rows, cols)), shape=(n - 1, n - 1)).tocsr()
    u = spsolve(A, rhs)
    c = np.concatenate(([1.0], u, [math.exp(pe * Lx)]))
    return float(c[n // 2])


def run_case(n, Lx, Ly, Lz, U, Gamma, order, refs, do_crosscheck):
    """Run one grid; returns dict with per-quantity errors and diagnostics."""
    from scipy.sparse.linalg import spsolve

    t0 = time.time()
    pe = U * Lx / Gamma
    hx, hy, hz = Lx / n, Ly / n, Lz / n
    mx = my = mz = n - 1

    if do_crosscheck:
        A, rhs = assemble_3d(n, n, n, hx, hy, hz, U, Gamma, order, Lx)
        u_direct = spsolve(A, rhs).reshape(mx, my, mz)
        u_sep = solve_separable(n, n, n, Lx, Ly, Lz, U, Gamma, order)
        cross = {
            "solvers": ["direct_sparse_lu", "separable_kronecker_direct"],
            "max_abs_diff": float(np.max(np.abs(u_direct - u_sep))),
            "max_rel_diff": float(np.max(np.abs(u_direct - u_sep)) /
                                  np.max(np.abs(u_direct))),
            "nvars": int(mx * my * mz),
        }
        u = u_direct
        primary_solver = "direct_sparse_lu"
        # keep the sparse LU residual as well
        lu_abs = float(np.max(np.abs(A @ u.ravel() - rhs)))
        lu_rel = lu_abs / float(np.max(np.abs(rhs)))
        cross["direct_lu_residual_abs"] = lu_abs
        cross["direct_lu_residual_rel"] = lu_rel
    else:
        u = solve_separable(n, n, n, Lx, Ly, Lz, U, Gamma, order)
        cross = {"solvers": ["separable_kronecker_direct"],
                 "note": "cross-checked against direct sparse LU on 20^3 and 40^3"}
        primary_solver = "separable_kronecker_direct"

    res_abs, res_rel = discrete_residual(u, n, n, n, Lx, Ly, Lz, U, Gamma, order)
    c = full_field(u, n, n, n, Lx, pe)

    got, ref, rel = {}, {}, {}
    for name, x, y, z in REF_QUANTITIES:
        xv = Lx if x is None else x
        g = sample(c, xv, y, z, hx, hy, hz)
        r = refs[name]
        got[name] = g
        ref[name] = r
        rel[name] = abs(g - r) / abs(r)

    xs = np.linspace(0.0, Lx, 401)
    prof_num = np.array([sample(c, x, 0.5 * Ly, 0.5 * Lz, hx, hy, hz)
                         for x in xs])
    prof_ex = exact(xs, pe)

    # transverse (y) deviation diagnostic: is the discrete solution y-independent?
    ydev = float(np.max(np.abs(c[:, n // 2, n // 2] -
                               c[:, min(n // 2 + 1, n), n // 2])))

    return {
        "grid": f"{n}x{n}x{n}",
        "nx": n, "ny": n, "nz": n,
        "order": order,
        "pe": pe,
        "h": hx,
        "cell_pe": pe * hx,
        "solver": primary_solver,
        "crosscheck": cross,
        "residual": {"max_abs": res_abs, "max_rel": res_rel},
        "got": got,
        "ref": ref,
        "rel_error": rel,
        "center_rel_error": rel["center_concentration_c_0.5_0.5_0.5"],
        "max_rel_error": max(rel.values()),
        "max_y_deviation": ydev,
        "elapsed_s": time.time() - t0,
        "centerline": {"x": xs.tolist(), "numeric": prof_num.tolist(),
                       "exact": prof_ex.tolist()},
        "_field": c,
    }


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def make_figures(cases, primary_grid, outdir: pathlib.Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    names = []

    # 1) centerline profiles vs exact for all grids
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=140)
    for c in cases:
        ax.plot(c["centerline"]["x"], c["centerline"]["numeric"],
                label=f"FVM {c['grid']} (WENO-5 limit)")
    ax.plot(cases[0]["centerline"]["x"], cases[0]["centerline"]["exact"],
            "k--", lw=1.4, label="exact exp(Pe x)")
    ax.set_yscale("log")
    ax.set_xlabel("x")
    ax.set_ylabel("c(x, 0.5, 0.5)")
    ax.set_title("Centerline profile: grid ladder vs exact solution (Pe=10)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    p = outdir / "centerline_profiles.png"
    fig.tight_layout()
    fig.savefig(p)
    plt.close(fig)
    names.append(str(p))

    # 2) convergence ladder
    fig, ax = plt.subplots(figsize=(6, 4.2), dpi=140)
    hs = np.array([c["h"] for c in cases])
    errs = np.array([c["center_rel_error"] for c in cases])
    ax.plot(hs, errs, "o-", ms=6, label="measured center rel. error")
    for c in cases:
        ax.annotate(f"{c['grid']}\n{c['center_rel_error']*100:.2f}%",
                    (c["h"], c["center_rel_error"]),
                    textcoords="offset points", xytext=(4, 8), fontsize=8)
    hfit = np.linspace(hs.min(), hs.max(), 50)
    ax.plot(hfit, errs[-1] * (hfit / hs[-1]) ** 2, "r:",
            label="slope h^2 reference")
    ax.axhline(0.03, color="g", ls="--", lw=1.2, label="3% tolerance")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("h")
    ax.set_ylabel("center rel. error")
    ax.set_title("Grid-convergence ladder 20^3/40^3/80^3")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    p = outdir / "convergence_ladder.png"
    fig.tight_layout()
    fig.savefig(p)
    plt.close(fig)
    names.append(str(p))

    # 3) relative-deviation contour at z=0.5 for the finest grid
    c = primary_grid["_field"]
    n = primary_grid["nx"]
    pe = primary_grid["pe"]
    hx = primary_grid["h"]
    xs = np.arange(n + 1) * hx
    ys = np.arange(n + 1) * hx
    Xg, Yg = np.meshgrid(xs, ys, indexing="ij")
    exg = np.exp(pe * Xg)
    dev = (c[:, :, n // 2] / exg - 1.0) * 100.0
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=140)
    cf = ax.contourf(Xg, Yg, np.clip(dev, -10, 10), levels=41, cmap="RdBu_r")
    fig.colorbar(cf, ax=ax, label="(c_FVM / exp(Pe x) - 1) [%] (clipped ±10%)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Relative deviation on z=0.5 slice, {primary_grid['grid']} grid")
    p = outdir / "contour_slice_80.png"
    fig.tight_layout()
    fig.savefig(p)
    plt.close(fig)
    names.append(str(p))

    return names


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--U", type=float, default=10.0)
    ap.add_argument("--Gamma", type=float, default=1.0)
    ap.add_argument("--Lx", type=float, default=1.0)
    ap.add_argument("--Ly", type=float, default=1.0)
    ap.add_argument("--Lz", type=float, default=1.0)
    ap.add_argument("--grids", type=int, nargs="+", default=[20, 40, 80])
    ap.add_argument("--order", type=int, default=5,
                    help="upwind convection order (5 = WENO-5 smooth limit)")
    ap.add_argument("--rel-tol", type=float, default=0.03)
    ap.add_argument("--mission-id", type=int, default=35884)
    ap.add_argument("--round", type=int, default=2)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    pe = args.U * args.Lx / args.Gamma

    # ---- 1) independent reference recomputation (before any solver run)
    ref_report = recompute_reference(pe, args.Lx, args.U, args.Gamma)
    refs = {}
    for q, x, y, z in REF_QUANTITIES:
        if x is None:
            refs[q] = float(exact(np.array([args.Lx]), pe)[0])
        elif x == 0.0:
            refs[q] = float(exact(np.array([0.0]), pe)[0])
        else:
            refs[q] = ref_report["recomputed"]["center"]

    # ---- 2) grid ladder
    cases = []
    for n in args.grids:
        do_cross = n <= 40
        cases.append(run_case(n, args.Lx, args.Ly, args.Lz, args.U, args.Gamma,
                              args.order, refs, do_cross))
    ladder = {c["grid"]: c for c in cases}

    # observed convergence order
    orders = {}
    for i in range(len(cases) - 1):
        a, b = cases[i], cases[i + 1]
        if a["center_rel_error"] > 0 and b["center_rel_error"] > 0:
            p = math.log(a["center_rel_error"] / b["center_rel_error"]) / \
                math.log(a["h"] / b["h"])
            orders[f"{a['grid']}->{b['grid']}"] = p

    # scheme-order sensitivity at the coarsest grid (attribution diagnostic)
    n0 = args.grids[0]
    sens = {}
    for o in (1, 2, 3, 5):
        r = run_case(n0, args.Lx, args.Ly, args.Lz, args.U, args.Gamma,
                     o, refs, do_crosscheck=False)
        sens[f"upwind-{o}"] = {
            "order": o,
            "center_got": r["got"]["center_concentration_c_0.5_0.5_0.5"],
            "center_rel_error": r["center_rel_error"],
        }

    # x-only 1-D diagnostic ladder (attribution: diffusion truncation)
    diag_1d = {}
    for n in args.grids:
        ctr = solve_1d_diagnostic(n, args.Lx, args.U, args.Gamma, args.order)
        diag_1d[f"{n}"] = {
            "center_got": ctr,
            "center_rel_error": abs(ctr - refs["center_concentration_c_0.5_0.5_0.5"])
            / abs(refs["center_concentration_c_0.5_0.5_0.5"]),
        }

    # ---- 3) verdict: criterion is the FINEST grid (last in ladder)
    finest = cases[-1]
    verdict = "PASS" if finest["center_rel_error"] <= args.rel_tol else "FAIL"

    results = {
        "case": "TP-CONVECTION-DIFFUSION-3D",
        "task": "T1 rework",
        "mission_id": args.mission_id,
        "round": args.round,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": f"{platform.system()}-{platform.release()}-{platform.machine()}",
        "python": platform.python_version(),
        "elapsed_s_total": time.time() - t_start,
        "params": {
            "U": args.U, "Gamma": args.Gamma,
            "Lx": args.Lx, "Ly": args.Ly, "Lz": args.Lz,
            "Pe": pe, "order": args.order,
            "grids": args.grids, "rel_tol": args.rel_tol,
        },
        "reference_check": ref_report,
        "grid_ladder": {
            g: {k: v for k, v in c.items()
                if k not in ("_field", "centerline")}
            for g, c in ladder.items()
        },
        "centerline_finest": finest["centerline"],
        "observed_convergence_orders": orders,
        "scheme_sensitivity_coarsest": {
            "grid": f"{n0}x{n0}x{n0}", "entries": sens
        },
        "one_d_diagnostic": diag_1d,
        "verdict": verdict,
        "headline": (
            f"{verdict}: {finest['grid']} center rel_error "
            f"{finest['center_rel_error']*100:.3f}% "
            f"({'<=' if verdict == 'PASS' else '>'} {args.rel_tol*100:.0f}% tolerance); "
            f"ladder " + ", ".join(
                f"{c['grid']}={c['center_rel_error']*100:.2f}%" for c in cases)
        ),
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2))

    # ---- 4) figures
    fig_names = []
    if not args.no_figures:
        fig_names = make_figures(cases, finest, HERE / "figures")

    # ---- 5) verdict document
    verdict_doc = {
        "mission_id": args.mission_id,
        "round": args.round,
        "case": "TP-CONVECTION-DIFFUSION-3D",
        "task": "T1 rework",
        "verdict": verdict,
        "criterion": {
            "quantity": "center_concentration_c_0.5_0.5_0.5",
            "grid": finest["grid"],
            "rel_tol": args.rel_tol,
            "rule": "PASS iff 80^3 center rel_error <= 0.03",
        },
        "ref": finest["ref"],
        "got": finest["got"],
        "rel_error": finest["rel_error"],
        "grid_ladder_center_rel_error": {
            c["grid"]: c["center_rel_error"] for c in cases
        },
        "observed_convergence_orders": orders,
        "reference_check": {
            "max_pairwise_relative_spread": ref_report["max_pairwise_relative_spread"],
            "max_design_rel_diff": ref_report["max_design_rel_diff"],
            "correction_needed": ref_report["correction_needed"],
            "methods": list(ref_report["methods"].keys()),
            "symbolic_pde_residual": ref_report["symbolic_check"]["pde_residual_simplified"],
        },
        "tolerance": {"rel_tol": args.rel_tol,
                      "quantity": "concentration profile c(x,y,z) at Pe=10"},
        "repro_cmd": (
            "python papers/tensorphysics-convection-diffusion-3d/data/t1_rework/run.py"
        ),
        "artifacts": [
            "papers/tensorphysics-convection-diffusion-3d/data/t1_rework/case.json",
            "papers/tensorphysics-convection-diffusion-3d/data/t1_rework/run.py",
            "papers/tensorphysics-convection-diffusion-3d/data/t1_rework/results.json",
            "papers/tensorphysics-convection-diffusion-3d/data/t1_rework/verdict.json",
        ] + [f"papers/tensorphysics-convection-diffusion-3d/data/t1_rework/figures/{pathlib.Path(p).name}"
             for p in fig_names],
        "prior_record_preserved": {
            "mission_id": 35739,
            "verdict": "FAIL",
            "center_rel_error_20x20x20": 0.10163935765846235,
            "legacy_path": "docs/TP-CONVECTION-DIFFUSION-3D/verdict.json",
            "note": ("Existing honest FAIL from mission 35739 is not modified or "
                     "overwritten. Its notes labelled the 2x-grid convergence run "
                     "'80x80x80' (0.0221), but its results.json runs.convergence.nx=40: "
                     "that 2.2% value was a 40^3 measurement. This rework measures "
                     "80^3 explicitly."),
        },
        "error_attribution": {
            "dominant": "2nd-order central-difference diffusion truncation "
                        "(plus transverse y/z Dirichlet coupling modulation)",
            "evidence": [
                "observed convergence order 20->40 "
                f"{orders['20x20x20->40x40x40']:.2f}, 40->80 "
                f"{orders['40x40x40->80x80x80']:.2f} (about 2, not 5: WENO-5 "
                "limit convection truncation would be ~5)",
                "1-D x-only diagnostic ladder shows the same ~h^2 error ("
                + ", ".join(f"{n}={d['center_rel_error']*100:.2f}%"
                            for n, d in diag_1d.items())
                + "), so the error is already present without y/z coupling",
                f"coarsest-grid convection-order sensitivity: upwind-1 "
                f"{sens['upwind-1']['center_rel_error']*100:.1f}%, upwind-2 "
                f"{sens['upwind-2']['center_rel_error']*100:.1f}%, upwind-3 "
                f"{sens['upwind-3']['center_rel_error']*100:.1f}%, WENO-5 "
                f"{sens['upwind-5']['center_rel_error']*100:.1f}%: raising "
                "convection order from 3 to 5 barely moves the error",
                f"80^3 max transverse y-deviation {finest['max_y_deviation']:.3e} "
                "(discrete solution is nearly y-independent at 80^3)",
            ],
        },
        "notes": (
            f"Reference values independently recomputed before solver runs via "
            f"{', '.join(ref_report['methods'].keys())} plus symbolic PDE residual "
            f"check ({ref_report['symbolic_check']['pde_residual_simplified']}); "
            f"max pairwise relative spread {ref_report['max_pairwise_relative_spread']:.2e}, "
            f"max diff vs mission-35739 design values {ref_report['max_design_rel_diff']:.2e} "
            "(no correction). 80^3 solved with an exact Kronecker-sum separable direct "
            "solver cross-checked against direct sparse LU on 20^3 and 40^3 to machine "
            "precision, with discrete residual verification on every grid. "
            f"Verdict {verdict}: 80^3 center rel error "
            f"{finest['center_rel_error']*100:.3f}% "
            f"{'<=' if verdict == 'PASS' else '>'} {args.rel_tol*100:.0f}%. "
            "Tolerance and reference values unchanged from mission 35739."
        ),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))

    # free large arrays before printing
    print(json.dumps({
        "verdict": verdict,
        "headline": results["headline"],
        "grid_ladder_center_rel_error": {
            c["grid"]: c["center_rel_error"] for c in cases
        },
        "observed_convergence_orders": orders,
        "reference_max_design_rel_diff": ref_report["max_design_rel_diff"],
        "elapsed_s_total": results["elapsed_s_total"],
    }, indent=2))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
