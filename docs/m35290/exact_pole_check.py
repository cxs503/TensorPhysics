"""m35290 audit: EXACT closed form of the spectral point-load integral.

No quadrature at all.  With k = (C/D)^(1/3), the cubic D a^3 + C = D(a^3+k^3)
has simple roots a_n in {-k, k e^{i pi/3}, k e^{-i pi/3}}; hence

  1/(a^3+k^3) = sum_n 1/(3 a_n^2 (a - a_n))

and with the classical inverse-Hankel integral (Gradshteyn-Ryzhik 6.693 /
Watson):  int_0^inf J0(a r)/(a+z) da = (pi/2) [H0(z r) - Y0(z r)]
(H0 = Struve), analytically continued to complex z off the negative real axis:

  w(r) = P/(2 pi D) * sum_n [pi/2 (H0(-a_n r) - Y0(-a_n r))] / (3 a_n^2)

Checks: (i) D->0 limit must equal P/(2 pi C r) = Boussinesq closed form;
(ii) must match the library solver's got (verdict.json) to quadrature accuracy.
Writes docs/m35290/exact_pole_check.json.
"""
import json
import sys
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tensorphysics.elastic_foundation.halfspace import halfspace_foundation_modulus

mp.mp.dps = 30

P, E_S, NU, R, D = 1.0e5, 1.0e8, 0.35, 1.0, 1.0e-3
C = halfspace_foundation_modulus(E_S, NU)
k = (mp.mpf(C) / mp.mpf(D)) ** (1 / 3)

roots = [-k, k * mp.e ** (1j * mp.pi / 3), k * mp.e ** (-1j * mp.pi / 3)]


def w_exact(r):
    r = mp.mpf(r)
    s = mp.mpc(0)
    for a_n in roots:
        z = -a_n  # a - a_n = a + z
        s += (mp.pi / 2) * (mp.struveh(0, z * r) - mp.bessely(0, z * r)) / (3 * a_n ** 2)
    return P / (2 * mp.pi * mp.mpf(D)) * s


w_ex = w_exact(R)
w_ref = mp.mpf(P) * (1 - mp.mpf(NU) ** 2) / (mp.pi * mp.mpf(E_S) * mp.mpf(R))
w_d0 = mp.mpf(P) / (2 * mp.pi * mp.mpf(C) * mp.mpf(R))

# verdict got from the m35253 run (original snapshot)
with open(ROOT / "docs/m35290/verdict_m35253_original.json") as fh:
    got = json.load(fh)["got"]["surface_deflection_w"]

out = {
    "method": "exact residue expansion: w = P/(2 pi D) * sum_n (pi/2)(H0(-a_n r)"
              " - Y0(-a_n r))/(3 a_n^2), roots of a^3 + k^3, k=(C/D)^(1/3);"
              " mpmath 30 digits, no quadrature",
    "k_inv_l_hs": float(k),
    "w_exact_pole_expansion": float(mp.re(w_ex)),
    "w_exact_pole_expansion_imag": float(mp.im(w_ex)),
    "w_ref_first_principles": float(w_ref),
    "w_analytic_D0_limit": float(w_d0),
    "w_lib_solver_got_m35253": got,
    "rel_err_exact_vs_ref": float(abs(mp.re(w_ex) - w_ref) / abs(w_ref)),
    "rel_err_exact_vs_D0limit": float(abs(mp.re(w_ex) - w_d0) / abs(w_d0)),
    "rel_err_exact_vs_lib_got": float(abs(mp.mpc(w_ex) - mp.mpf(got)) / abs(mp.mpf(got))),
    "tolerance": {"rel_tol": 0.02, "quantity": "surface_deflection_w"},
    "verdict_independent": "PASS" if float(abs(mp.re(w_ex) - w_ref) / abs(w_ref)) <= 0.02 else "FAIL",
}
dest = ROOT / "docs/m35290/exact_pole_check.json"
dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
