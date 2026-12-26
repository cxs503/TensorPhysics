#!/usr/bin/env python3
"""
Independent re-verification (R1, mission m35393) of TP-HIEMENZ-STAG-FLOW.
Independent of run.py (no shared code). Methods:
  M1: scipy solve_bvp, 200-node mesh, tol=1e-10, exponential initial guess
  M2: shooting + bisection on f'(eta_max)-1 with tight solve_ivp (rtol=1e-9)
      NOTE: for Hiemenz (beta=1) the shooting residual has NO sign change over
      a wide bracket: s0 < s0* runs away to +inf at finite eta. So M2 first
      does a coarse scan to locate the local sign change near s0*, then bisects.
  M3: Chebyshev spectral collocation (numpy only), D built from Lagrange
      derivative formula (verified to 1e-12 on test functions).
Plus eta_max convergence (6,7,8,10) with M1.
Reference: Hiemenz (1911) / Schlichting & Gersten 9th ed. Table 6.1: f''(0)=1.2325876568
Usage: python audit_independent.py phase1 | phase2
"""
import json
import sys
import numpy as np
from scipy.integrate import solve_bvp, solve_ivp

BETA = 1.0
REF = 1.2325876568
TOL = 0.01
PHASE = sys.argv[1] if len(sys.argv) > 1 else "phase1"

def fskan(eta, y):
    return np.vstack((y[1], y[2], -y[0]*y[2] - BETA*(1.0 - y[1]**2)))

def bc(ya, yb):
    return np.array([ya[0], ya[1], yb[1] - 1.0])

def m1_bvp(eta_max, n=200, tol=1e-10):
    eta = np.linspace(0, eta_max, n)
    yg = np.zeros((3, n))
    yg[1, :] = 1.0 - np.exp(-eta)
    res = solve_bvp(fskan, bc, eta, yg, tol=tol, max_nodes=2000)
    assert res.success, "M1 failed"
    return res.y[2, 0]

def resid(s0, eta_max=10.0, rtol=1e-9, atol=1e-11, max_step=0.1, guard=100.0):
    """f'(eta_max) - 1; returns +inf on runaway (|f'|>guard)."""
    def ode(e, y):
        if abs(y[1]) > guard:
            return np.array([y[1], y[2], 1e6])
        return np.array([y[1], y[2], -y[0]*y[2] - BETA*(1.0 - y[1]**2)])
    sol = solve_ivp(ode, [0, eta_max], [0.0, 0.0, s0], method='RK45',
                    rtol=rtol, atol=atol, max_step=max_step)
    if not sol.success or abs(sol.y[1, -1]) > guard:
        return np.inf
    return sol.y[1, -1] - 1.0

def cheb_diff(N):
    """Chebyshev-Lobatto differentiation matrix via Lagrange derivative formula."""
    k = np.arange(N + 1)
    x = np.cos(np.pi * k / N)
    D = np.zeros((N + 1, N + 1))
    idx = np.arange(N + 1)
    for j in range(N + 1):
        for i in range(N + 1):
            if i == j:
                D[i, j] = np.sum(1.0 / (x[j] - np.delete(x, j)))
            else:
                mask = np.ones(N + 1, bool); mask[j] = False; mask[i] = False
                m = idx[mask]
                D[i, j] = np.prod((x[i] - x[m]) / (x[j] - x[m])) / (x[j] - x[i])
    return x, D

def m3_chebyshev(eta_max, N=60):
    """Chebyshev collocation, Newton with exact Jacobian (numpy only)."""
    x, D = cheb_diff(N)
    eta = 0.5 * eta_max * (1.0 - x)          # x: 1 -> -1  =>  eta: 0 -> eta_max
    s = -2.0 / eta_max                        # dx/deta
    D1 = s * D
    n1 = N + 1
    # crude analytic start: f' = 1 - e^{-eta}
    fp = 1.0 - np.exp(-eta)
    f = eta - 1.0 + np.exp(-eta)
    fpp = np.exp(-eta)
    I = np.eye(n1)
    for it in range(60):
        F = np.zeros(3*n1)
        F[0:n1] = D1 @ f - fp
        F[n1:2*n1] = D1 @ fp - fpp
        F[2*n1:3*n1] = D1 @ fpp + f * fpp + BETA * (1.0 - fp**2)
        # BC rows
        F[0] = f[0]
        F[n1] = fp[0]
        F[2*n1] = fp[-1] - 1.0
        if np.max(np.abs(F)) < 1e-12:
            break
        J = np.zeros((3*n1, 3*n1))
        J[0:n1, 0:n1] = D1
        J[0:n1, n1:2*n1] = -I
        J[n1:2*n1, n1:2*n1] = D1
        J[n1:2*n1, 2*n1:3*n1] = -I
        J[2*n1:3*n1, 0:n1] = np.diag(fpp)
        J[2*n1:3*n1, n1:2*n1] = -2.0 * BETA * np.diag(fp)
        J[2*n1:3*n1, 2*n1:3*n1] = D1 + np.diag(f)
        J[0, :] = 0.0; J[0, 0] = 1.0
        J[n1, :] = 0.0; J[n1, n1] = 1.0
        J[2*n1, :] = 0.0; J[2*n1, 2*n1-1] = 1.0
        dy = np.linalg.solve(J, -F)
        f += dy[0:n1]; fp += dy[n1:2*n1]; fpp += dy[2*n1:]
    return fpp[0], it, float(np.max(np.abs(F)))

out = {"ref": REF, "beta": BETA, "tol": TOL, "phase": PHASE, "methods": {}}

if PHASE == "phase1":
    v1 = m1_bvp(10.0)
    out["methods"]["M1_solve_bvp_200nodes_tol1e-10"] = {
        "fpp0": v1, "rel_error": abs(v1 - REF)/REF}
    conv = {}
    for em in (6.0, 7.0, 8.0, 10.0):
        v = m1_bvp(em)
        conv[f"eta_max={em}"] = {"fpp0": v, "rel_error": abs(v - REF)/REF}
    out["eta_max_convergence"] = conv
    v3, it3, err3 = m3_chebyshev(10.0)
    out["methods"]["M3_chebyshev_collocation_N60"] = {
        "fpp0": v3, "rel_error": abs(v3 - REF)/REF,
        "fixed_point_iters": it3, "last_err": err3}
    # coarse scan for M2 bracket (loose tol, runaway guard)
    scan = {}
    for s0 in [1.20, 1.21, 1.22, 1.225, 1.23, 1.232, 1.2325, 1.233, 1.234, 1.235, 1.24, 1.25]:
        r = resid(s0, rtol=1e-6, atol=1e-9, max_step=0.2)
        scan[str(s0)] = None if np.isinf(r) else r
    out["M2_coarse_scan"] = scan
    # locate bracket: last finite negative, first finite positive
    keys = list(scan.keys())
    neg = [k for k in keys if scan[k] is not None and scan[k] < 0]
    pos = [k for k in keys if scan[k] is not None and scan[k] > 0]
    if neg and pos:
        out["M2_bracket"] = [float(neg[-1]), float(pos[0])]
    else:
        out["M2_bracket"] = None
    json.dump(out, open("audit_part1.json", "w"), indent=2)
    print(json.dumps(out, indent=2))

elif PHASE == "phase2":
    p1 = json.load(open("audit_part1.json"))
    br = p1["M2_bracket"]
    assert br, "no bracket from phase1"
    lo, hi = br
    rlo, rhi = resid(lo), resid(hi)
    assert rlo < 0 < rhi, f"bracket invalid: {rlo}, {rhi}"
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        rm = resid(mid)
        if rlo * rm <= 0:
            hi, rhi = mid, rm
        else:
            lo, rlo = mid, rm
        if hi - lo < 1e-13:
            break
    v2 = 0.5 * (lo + hi)
    out["methods"]["M2_shooting_bisect_rtol1e-9"] = {
        "fpp0": v2, "rel_error": abs(v2 - REF)/REF,
        "bracket": br, "final_interval": [lo, hi]}
    json.dump(out, open("audit_part2.json", "w"), indent=2)
    print(json.dumps(out, indent=2))
