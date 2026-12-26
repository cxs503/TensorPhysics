#!/usr/bin/env python3
"""Audit figures for m35393 (independent re-verification of TP-HIEMENZ-STAG-FLOW)."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp

BETA = 1.0
REF = 1.2325876568

def fskan(eta, y):
    return np.vstack((y[1], y[2], -y[0]*y[2] - BETA*(1.0 - y[1]**2)))

def bc(ya, yb):
    return np.array([ya[0], ya[1], yb[1] - 1.0])

def bvp(eta_max, n=200, tol=1e-10):
    eta = np.linspace(0, eta_max, n)
    yg = np.zeros((3, n)); yg[1, :] = 1.0 - np.exp(-eta)
    res = solve_bvp(fskan, bc, eta, yg, tol=tol, max_nodes=2000)
    assert res.success
    return res

p1 = json.load(open("audit_part1.json"))
p2 = json.load(open("audit_part2.json"))
m1 = p1["methods"]["M1_solve_bvp_200nodes_tol1e-10"]["fpp0"]
m2 = p2["methods"]["M2_shooting_bisect_rtol1e-9"]["fpp0"]
m3 = p1["methods"]["M3_chebyshev_collocation_N60"]["fpp0"]

res = bvp(10.0)
eta = res.x
f, fp, fpp = res.y[0], res.y[1], res.y[2]

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

# (a) profiles
ax = axes[0]
ax.plot(fp, eta, 'b-', lw=2, label=r"$f'(\eta)$ (audit BVP)")
ax.plot(fpp, eta, 'r--', lw=2, label=r"$f''(\eta)$ (audit BVP)")
ax.axhline(0, color='k', lw=0.5)
ax.axvline(0, color='k', lw=0.5)
ax.set_xlabel(r"$\eta$"); ax.set_ylabel("profile value")
ax.set_title(r"Falkner-Skan $\beta=1$ profiles (audit re-solve)")
ax.legend(loc='lower right'); ax.grid(alpha=0.3)

# (b) shooting residual structure (why run.py shooting route fails)
ax = axes[1]
scan = p1["M2_coarse_scan"]
xs = [float(k) for k in scan.keys()]
ys = [v if v is not None else np.nan for v in scan.values()]
ax.plot(xs, ys, 'ko-', ms=5, label=r"$f'(\eta_{max})-1$ (loose scan)")
ax.axhline(0, color='k', lw=0.8)
ax.axvline(REF, color='g', ls=':', lw=1.5, label=r"ref $f''(0)$")
ax.annotate("run.py bracket [1.0, 2.0]:\nboth ends r>0 -> bisection\nruns away to 2.0",
            xy=(1.6, 1.2), fontsize=8, ha='center',
            bbox=dict(boxstyle='round', fc='lightyellow', ec='gray'))
ax.set_xlabel(r"$s_0 = f''(0)$ (shooting parameter)")
ax.set_ylabel(r"$f'(10)-1$")
ax.set_title("Shooting residual: no sign change on [1,2]")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# (c) convergence + method comparison
ax = axes[2]
conv = p1["eta_max_convergence"]
ems = [float(k.split("=")[1]) for k in conv.keys()]
vals = [conv[k]["fpp0"] for k in conv.keys()]
ax.semilogy(ems, vals, 'bs-', ms=6, label=r"audit BVP, $\eta_{max}$ sweep")
ax.axhline(REF, color='g', ls='--', lw=1.5, label=f"ref {REF}")
ax.axhline(REF*(1+0.01), color='r', ls=':', lw=1, label=r"tol $\pm1\%$ (upper)")
ax.axhline(REF*(1-0.01), color='r', ls=':', lw=1, label=r"tol $\pm1\%$ (lower)")
ax.set_xlabel(r"$\eta_{max}$"); ax.set_ylabel(r"$f''(0)$")
ax.set_title(r"Convergence in $\eta_{max}$ (all $\ll$ 1% tol)")
ax.legend(fontsize=8); ax.grid(alpha=0.3, which='both')

plt.tight_layout()
plt.savefig("figures/audit_m35393.png", dpi=140)
print("saved figures/audit_m35393.png")
print(f"M1={m1:.12f} M2={m2:.12f} M3={m3:.12f} spread={max(m1,m2,m3)-min(m1,m2,m3):.3e}")
