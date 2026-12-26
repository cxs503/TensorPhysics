"""Independent re-verification of TP-CYLSHELL-EXT-PRESS (reviewer m35424).

Fully independent of ring_fem.py / tensorphysics (no imports of either).

A) First-principles reference:
   p_cr = E/(4(1-nu^2)) (t/R)^3,  mode curve p_n = (n^2-1) D_eff/R^3,
   D_eff = E t^3/(12(1-nu^2)).  (Timoshenko & Gere 1961 Sec.11.4; von Mises 1914)

B) Independent discrete-ring buckling eigenvalue, 4-amplitude Fourier
   parameterisation (my own code, from scratch):
   - base = uniformly pre-compressed regular N-gon (side L(p) from dU/dL=0)
   - deformed node j:  u_r = a_c cos nθ + a_s sin nθ,  u_θ = b_c cos nθ + b_s sin nθ
     x_j = (r+u_r)cosθ - u_θ sinθ,  y_j = (r+u_r)sinθ + u_θ cosθ
   - U = 1/2(EA/h0)Σ(L_j-h0)^2 + 1/2(EI/h0)Σ(dphi_j-2π/N)^2  (corotational polygon)
   - A = 1/2 Σ (x_j y_{j+1} - y_j x_{j+1})  (exact polygon area)
   - 4x4 Hessian K of U and G of A by central finite differences in amplitudes
   - smallest positive eigenvalue of  K v = lam (-G) v  (numpy only)
   - fixed point p = lam(p) by bisection
"""
import json
import numpy as np

E, NU, T, R = 206e9, 0.3, 0.005, 0.5
N_MODES = [2, 3, 4, 5, 6, 7, 8]
MACHINE_REF = 56593.4065934066
TOL = 0.02

# ---------------------------------------------------------------- A) reference
def ref_closed_form(E, nu, t, R):
    return E / (4.0 * (1.0 - nu ** 2)) * (t / R) ** 3

def ref_mode_curve(E, nu, t, R, ns):
    D = E * t ** 3 / (12.0 * (1.0 - nu ** 2))
    return {n: (n ** 2 - 1) * D / R ** 3 for n in ns}

ref_pcr = ref_closed_form(E, NU, T, R)
ref_curve = ref_mode_curve(E, NU, T, R, N_MODES)

# ---------------------------------------------------------------- B) ring model
def _energy_xy(x, y, N, h0, EA, EI):
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    dx, dy = xn - x, yn - y
    L = np.hypot(dx, dy)
    U = 0.5 * (EA / h0) * np.sum((L - h0) ** 2)
    phi = np.arctan2(dy, dx)
    dphi = np.roll(phi, -1) - phi
    dphi = (dphi + np.pi) % (2.0 * np.pi) - np.pi
    U += 0.5 * (EI / h0) * np.sum((dphi - 2.0 * np.pi / N) ** 2)
    return U

def _area_xy(x, y):
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    return 0.5 * np.sum(x * yn - y * xn)

def _eq_side(p, N, h0, EA):
    if p == 0.0:
        return h0
    return EA / (EA / h0 + 0.5 * p / np.tan(np.pi / N))

def _deformed(N, n, r, q):
    """node coords for amplitude vector q=(a_c,a_s,b_c,b_s) on base radius r."""
    th = 2.0 * np.pi * np.arange(N) / N
    a_c, a_s, b_c, b_s = q
    ur = a_c * np.cos(n * th) + a_s * np.sin(n * th)
    ut = b_c * np.cos(n * th) + b_s * np.sin(n * th)
    ct, st = np.cos(th), np.sin(th)
    x = (r + ur) * ct - ut * st
    y = (r + ur) * st + ut * ct
    return x, y

def _hess4(N, n, r, h0, EA, EI, eps):
    """4x4 Hessian of U and A in amplitude space (central finite differences)."""
    def U(q):
        x, y = _deformed(N, n, r, q)
        return _energy_xy(x, y, N, h0, EA, EI)
    def A(q):
        x, y = _deformed(N, n, r, q)
        return _area_xy(x, y)
    q0 = np.zeros(4)
    U0, A0 = U(q0), A(q0)
    K = np.zeros((4, 4)); G = np.zeros((4, 4))
    for i in range(4):
        ei = np.zeros(4); ei[i] = eps
        K[i, i] = (U(q0 + ei) - 2 * U0 + U(q0 - ei)) / eps ** 2
        G[i, i] = (A(q0 + ei) - 2 * A0 + A(q0 - ei)) / eps ** 2
        for j in range(i + 1, 4):
            ej = np.zeros(4); ej[j] = eps
            K[i, j] = K[j, i] = ((U(q0 + ei + ej) - U(q0 + ei - ej)
                                  - U(q0 - ei + ej) + U(q0 - ei - ej)) / (4 * eps ** 2))
            G[i, j] = G[j, i] = ((A(q0 + ei + ej) - A(q0 + ei - ej)
                                  - A(q0 - ei + ej) + A(q0 - ei - ej)) / (4 * eps ** 2))
    return K, G

def _smallest_pos_eig(K, G):
    """smallest positive lam of K v = lam (-G) v, numpy only (M = -G)."""
    M = -G
    try:
        MinvK = np.linalg.solve(M, K)
    except np.linalg.LinAlgError:
        MinvK = np.linalg.pinv(M) @ K
    w = np.linalg.eigvals(MinvK)
    w = w[np.abs(w.imag) < 1e-6 * np.maximum(1.0, np.abs(w))]
    w = w.real
    w = w[w > 0.0]
    return float(np.min(w)) if w.size else -np.inf

def mode_pcrit_at_p(p, n, N, E, nu, t, R):
    h0 = 2.0 * np.pi * R / N
    Ep = E / (1.0 - nu ** 2)
    EA, EI = Ep * t, Ep * t ** 3 / 12.0
    L = _eq_side(p, N, h0, EA)
    r = L / (2.0 * np.sin(np.pi / N))
    eps = 1e-4 * R
    K, G = _hess4(N, n, r, h0, EA, EI, eps)
    return _smallest_pos_eig(K, G)

def mode_critical_pressure(n, N, E, nu, t, R, n_bisect=30):
    def f(p):
        return mode_pcrit_at_p(p, n, N, E, nu, t, R) - p
    lo = 0.0
    hi = mode_pcrit_at_p(0.0, n, N, E, nu, t, R)
    for _ in range(40):
        if f(hi) < 0.0:
            break
        hi *= 2.0
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

# ---------------------------------------------------------------- run
def main():
    out = {}
    out["ref_first_principles"] = {
        "p_cr": ref_pcr,
        "machine_table": MACHINE_REF,
        "rel_diff": abs(ref_pcr - MACHINE_REF) / ref_pcr,
        "mode_curve": {str(k): v for k, v in ref_curve.items()},
    }
    got = {}
    for n in N_MODES:
        got[str(n)] = mode_critical_pressure(n, 192, E, NU, T, R)
    n_crit = min(got, key=lambda k: got[k])
    p_cr = got[n_crit]
    out["indep_got"] = {
        "p_cr": p_cr, "n_crit": int(n_crit), "mode_curve": got,
        "rel_error_vs_ref": abs(p_cr - ref_pcr) / ref_pcr,
        "rel_error_vs_machine": abs(p_cr - MACHINE_REF) / MACHINE_REF,
    }
    conv = {}
    for Nk in (24, 48, 96, 192):
        pk = mode_critical_pressure(2, Nk, E, NU, T, R)
        conv[str(Nk)] = {"p_cr": pk, "rel_err": pk / ref_pcr - 1.0}
    out["indep_convergence_n2"] = conv
    with open("indep_results.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    print("VERDICT_CHECK: rel_error=%.6e tol=%.2f -> %s" % (
        out["indep_got"]["rel_error_vs_ref"], TOL,
        "PASS" if out["indep_got"]["rel_error_vs_ref"] <= TOL else "FAIL"))

if __name__ == "__main__":
    main()
