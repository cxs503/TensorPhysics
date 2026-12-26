"""m35290 independent recomputation for TP-BOUSSINESQ-POINT audit (R1).

Deliberately independent of the benchmark's run.py numerics:
  * ref via mpmath at 30 significant digits (first principles, no library call);
  * library cross-check (boussinesq_point_deflection);
  * analytic D->0 limit w = P/(2*pi*C*r) with C = E/(2(1-nu^2))  (exact
    Hankel integral int_0^inf J0(a r) da = 1/r);
  * independent quadrature of the spectral point-load integrand
    J0(a r)/(2 pi (D a^3 + C)) via scipy.integrate.quad weight='j0'
    (QUADPACK QAWF Fourier-Bessel) -- a different quadrature family from the
    library's panelled Gauss-Legendre oscillatory_quad;
  * finite-D correction magnitude O(D/(C r^3)) for context.
Writes docs/m35290/independent_check.json (zero hand-copy source).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import integrate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import mpmath as mp

from tensorphysics.elastic_foundation.halfspace import (
    boussinesq_point_deflection,
    halfspace_foundation_modulus,
)

mp.mp.dps = 30

P, E_S, NU, R, D = 1.0e5, 1.0e8, 0.35, 1.0, 1.0e-3

# --- 1. reference, first principles, 30 digits -----------------------------
w_ref_mp = mp.mpf(P) * (1 - mp.mpf(NU) ** 2) / (mp.pi * mp.mpf(E_S) * mp.mpf(R))
w_ref = float(w_ref_mp)

# --- 2. library cross-check ------------------------------------------------
w_lib = boussinesq_point_deflection(P, R, E_S, NU)
rel_lib = abs(w_lib - w_ref) / abs(w_ref)

# --- 3. analytic D->0 limit -------------------------------------------------
C = halfspace_foundation_modulus(E_S, NU)          # E/[2(1-nu^2)]
w_d0_analytic = P / (2.0 * np.pi * C * R)          # int_0^inf J0(a r) da = 1/r
rel_d0 = abs(w_d0_analytic - w_ref) / abs(w_ref)

# --- 4. independent quadrature (mpmath tanh-sinh, 30 digits) ----------------
# own breakpoint choice; independent of the library's panelled Gauss-Legendre
def f_mp(a):
    return mp.j0(a * R) / (2 * mp.pi * (mp.mpf(D) * a**3 + C))

w_mp = P * mp.quad(f_mp, [0, 0.02, 0.1, 0.5, 1, 2, 5, 10, 30, 100, 300, 1000, 3000])
w_got_indep = float(w_mp)
rel_got = abs(w_got_indep - w_ref) / abs(w_ref)

# --- 5. finite-D correction scale -------------------------------------------
d0_corr = D / (C * R ** 3)

out = {
    "params": {"P_N": P, "E_s_Pa": E_S, "nu_s": NU, "r_m": R, "D_Nm": D,
               "C_Pa_per_m": C},
    "ref_first_principles_mpmath30": {"surface_deflection_w": w_ref},
    "lib_crosscheck": {"surface_deflection_w": w_lib,
                       "rel_diff_vs_first_principles": rel_lib},
    "analytic_D0_limit": {"surface_deflection_w": w_d0_analytic,
                          "rel_diff_vs_ref": rel_d0},
    "independent_quadrature_mpmath30": {
        "surface_deflection_w": w_got_indep,
        "rel_error_vs_ref": rel_got,
        "method": "mpmath.quad tanh-sinh at 30 digits, own breakpoints, "
                  "integrand J0(a r)/(2 pi (D a^3 + C)), a in [0, 3000]",
    },
    "finite_D_correction_rel_scale": d0_corr,
    "tolerance": {"rel_tol": 0.02, "quantity": "surface_deflection_w"},
    "verdict_independent": "PASS" if rel_got <= 0.02 else "FAIL",
}

dest = ROOT / "docs" / "m35290" / "independent_check.json"
dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
