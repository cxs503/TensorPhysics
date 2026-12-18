#!/usr/bin/env python3
"""INDEPENDENT verification for TP-WINTERSTEIN-HERMITE (audit m33159).

Deliberately does NOT use _compute_hermite_moments / Gauss-Hermite quadrature.
Two independent moment estimators:
  (A) exact symbolic Gaussian moments via sympy (E[u^k] closed form)
  (B) Monte Carlo with a fixed seed, 2e7 samples
Plus an independent round-trip check on a different grid.
"""
import json
import numpy as np

# ---- reported coefficients from results.json (the object under audit) ----
c3 = 0.07363012629748691
c4 = 0.023143414525134142
gamma3_target = 0.5
gamma4_target = 4.0

def h(u):
    return u + c3*(u**2 - 1.0) + c4*(u**3 - 3.0*u)

# ---------- (A) exact symbolic moments ----------
def exact_moments():
    import sympy as sp
    u = sp.symbols('u', real=True)
    # standard normal density
    dens = sp.exp(-u**2/2)/sp.sqrt(2*sp.pi)
    hh = h(u)
    m2 = sp.integrate(hh**2 * dens, (u, -sp.oo, sp.oo))
    m3 = sp.integrate(hh**3 * dens, (u, -sp.oo, sp.oo))
    m4 = sp.integrate(hh**4 * dens, (u, -sp.oo, sp.oo))
    m2, m3, m4 = [float(sp.N(x, 30)) for x in (m2, m3, m4)]
    skew = m3 / m2**1.5
    kurt = m4 / m2**2
    return m2, m3, m4, skew, kurt

# ---------- (B) Monte Carlo ----------
def mc_moments(n=20_000_000, seed=20261218):
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(n)
    x = h(u)
    m2 = float(np.mean(x**2))
    m3 = float(np.mean(x**3))
    m4 = float(np.mean(x**4))
    skew = m3 / m2**1.5
    kurt = m4 / m2**2
    return m2, m3, m4, skew, kurt

# ---------- independent round-trip (different grid, bisection-free Newton) ----------
def roundtrip():
    # solve h(u)=x for u via Newton from a different initial guess (u0 = sign(x)*|x|*0.5)
    def solve(x):
        x = np.asarray(x, float)
        u = np.sign(x)*np.abs(x)*0.5
        for _ in range(200):
            hh = u + c3*(u**2-1.0) + c4*(u**3-3.0*u)
            dh = 1.0 + 2.0*c3*u + c4*(3.0*u**2-3.0)
            du = (hh - x)/dh
            u = u - du
            if np.max(np.abs(du)) < 1e-15:
                break
        return u
    # use the library forward on a DIFFERENT grid (odd spacing, [-3.5, 3.5])
    u_grid = np.linspace(-3.5, 3.5, 1501)
    x_grid = h(u_grid)
    u_back = solve(x_grid)
    return float(np.max(np.abs(u_grid - u_back)))

out = {}
m2, m3, m4, skew, kurt = exact_moments()
out['exact'] = dict(m2=m2, m3=m3, m4=m4, skewness=skew, kurtosis=kurt)
m2b, m3b, m4b, skewb, kurtb = mc_moments()
out['montecarlo'] = dict(m2=m2b, m3=m3b, m4=m4b, skewness=skewb, kurtosis=kurtb)
out['roundtrip_max_error'] = roundtrip()

out['rel_error_vs_target'] = {
    'skewness': abs(out['exact']['skewness'] - gamma3_target)/gamma3_target,
    'kurtosis': abs(out['exact']['kurtosis'] - gamma4_target)/gamma4_target,
}
print(json.dumps(out, indent=2))
with open('audit_independent.json','w') as f:
    json.dump(out, f, indent=2)
