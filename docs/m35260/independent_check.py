#!/usr/bin/env python3
"""INDEPENDENT verification (pure numpy, no repo code).

1) Direct numerical integration of composite-beam equilibrium for the case
   params: free strip => N=0, M=0 =>
       eps0 = N_T/EA,  kappa = M_T/EI
   with N_T = int E alpha dT dA, M_T = int E alpha dT (y-ybar) dA,
   ybar = int E y dA / int E dA  (elastic centroid),
   EI   = int E (y-ybar)^2 dA.
2) Validate the Timoshenko (1925) closed form against the same direct
   integration for random (m,n) -> verifies the formula cited in ref.
3) Compare against the benchmark's got values.
"""
import json
import numpy as np

def direct_kappa(h1, h2, E1, E2, a1, a2, dT, n=20000):
    """Direct numerical integration over the two-layer section (unit width)."""
    # layer 2 bottom [0,h2], layer 1 top [h2, h2+h1]
    # 2n+1 grid points spanning [0, h2+h1]; midpoint rule, exact for
    # piecewise-constant integrands except the single interface cell
    ys = np.concatenate([np.linspace(0, h2, n), np.linspace(h2, h2 + h1, n + 1)])
    ym = 0.5 * (ys[:-1] + ys[1:])
    w = np.diff(ys)                      # actual (non-uniform) cell widths
    Em = np.where(ym <= h2, E2, E1)
    am = np.where(ym <= h2, a2, a1)
    A = np.sum(Em * w)
    ybar = np.sum(Em * ym * w) / A
    EI = np.sum(Em * (ym - ybar) ** 2 * w)
    NT = np.sum(Em * am * dT * w)
    MT = np.sum(Em * am * dT * (ym - ybar) * w)
    return MT / EI, NT / A, ybar, EI

def timoshenko(h1, h2, E1, E2, a1, a2, dT):
    m, n, h = h1 / h2, E1 / E2, h1 + h2
    num = 6.0 * (a1 - a2) * dT * (1 + m) ** 2
    den = h * (3.0 * (1 + m) ** 2 + (1 + m * n) * (m ** 2 + 1.0 / (m * n)))
    return num / den

# --- case params (from case.json, identical to task spec) ---
h1, h2 = 1e-3, 1e-3
E1, E2 = 200e9, 200e9
a1, a2 = 12e-6, 6e-6
dT = 100.0

kappa_direct, eps0, ybar, EI = direct_kappa(h1, h2, E1, E2, a1, a2, dT)
kappa_tf = timoshenko(h1, h2, E1, E2, a1, a2, dT)
ref = 0.45
print("=== case m=n=1 ===")
print(f"direct integration kappa = {kappa_direct!r}")
print(f"timoshenko closed form   = {kappa_tf!r}")
print(f"ref (case.json)          = {ref}")
print(f"rel err direct vs ref    = {abs(kappa_direct-ref)/ref:.3e}")
print(f"rel err TF vs ref        = {abs(kappa_tf-ref)/ref:.3e}")
print(f"eps0 = {eps0:.6e}  ybar = {ybar:.6e}  EI = {EI:.6e}")

# --- formula validation on random (m,n) ---
rng = np.random.default_rng(42)
worst = 0.0
for i in range(200):
    m = 10 ** rng.uniform(-1.5, 1.5)
    n = 10 ** rng.uniform(-1.5, 1.5)
    h2r = 1e-3
    h1r = m * h2r
    E2r = 200e9
    E1r = n * E2r
    kd, *_ = direct_kappa(h1r, h2r, E1r, E2r, a1, a2, dT)
    kt = timoshenko(h1r, h2r, E1r, E2r, a1, a2, dT)
    worst = max(worst, abs(kd - kt) / abs(kd))
print(f"\n=== formula validation: 200 random (m,n) in [1e-1.5,1e1.5] ===")
print(f"max rel diff (closed form vs direct integration) = {worst:.3e}")

# --- compare with benchmark got values (from rerun) ---
got = {
    "timoshenko_closed_form": 0.44999999999999996,
    "layered_section": 0.44999999999999996,
    "composite_beam_fe_8elem": 0.4500000000001106,
    "q8_fem": 0.4444444434709322,
}
print("\n=== benchmark got vs my independent ref (direct integration) ===")
for k, v in got.items():
    print(f"{k:28s} got={v!r}  rel_err_vs_direct={abs(v-kappa_direct)/kappa_direct:.3e}")

# --- tip deflection check (spec: kappa L^2/2) ---
L = 0.10
print(f"\ntip deflection kappa*L^2/2 = {0.5*kappa_direct*L*L:.6e} m (spec says 2.25e-3)")
