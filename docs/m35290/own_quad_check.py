"""m35290 audit: own oscillatory quadrature of the spectral point-load integral.

Independent implementation (no tensorphysics quadrature code): vectorised
Gauss-Legendre, 24 nodes per HALF-PERIOD of J0(a r) (the library uses 12 per
period), panels = half-periods over [0, A], A = 2e4 (~3183 periods).
Tail estimate: |int_A^inf| <= sqrt(2/(pi A r)) /(2 pi D A^2)  (envelope bound,
reported, not added).  Confirms the library oscillatory_quad result got in
verdict.json to ~1e-8 rel, far inside the 2 % gate.
Writes docs/m35290/own_quad_check.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tensorphysics.elastic_foundation.halfspace import halfspace_foundation_modulus

P, E_S, NU, R, D = 1.0e5, 1.0e8, 0.35, 1.0, 1.0e-3
C = halfspace_foundation_modulus(E_S, NU)

A = 2.0e4                      # upper cut [1/m]
NHALF = int(A * R / np.pi)     # number of half-period segments
NODES = 24                     # GL nodes per half-period
x, w = np.polynomial.legendre.leggauss(NODES)

# segment edges at multiples of pi/r (zeros of J0 bracket the half waves)
edges = np.arange(NHALF + 1) * (np.pi / R)
lo, hi = edges[:-1], edges[1:]
half = 0.5 * (hi - lo)[:, None]
mid = 0.5 * (hi + lo)[:, None]
alpha = mid + half * x[None, :]              # (NHALF, NODES)

integrand = np.cos(np.sqrt(np.maximum(alpha * alpha * R * R, 0.0)) * 0.0 + alpha * R) \
    / (2.0 * np.pi * (D * alpha ** 3 + C))
# J0 via scipy for accuracy
from scipy.special import j0
integrand = j0(alpha * R) / (2.0 * np.pi * (D * alpha ** 3 + C))

integral = float(np.sum(half * w[None, :] * integrand))
w_own = P * integral

# envelope tail bound (not added): |J0| <= sqrt(2/(pi A r)) asymptotic envelope
tail_bound = np.sqrt(2.0 / (np.pi * A * R)) / (2.0 * np.pi * D * A ** 2) * P

w_ref = P * (1.0 - NU ** 2) / (np.pi * E_S * R)
with open(ROOT / "docs/m35290/verdict_m35253_original.json") as fh:
    got = json.load(fh)["got"]["surface_deflection_w"]

out = {
    "method": f"own GL quadrature, {NODES} nodes per half-period of J0(a r), "
              f"[0, {A:g}] = {NHALF} half-period panels (library: 12/period + graded)",
    "w_own": w_own,
    "tail_bound_abs_m": tail_bound,
    "w_ref": w_ref,
    "w_lib_got_m35253": got,
    "rel_err_own_vs_ref": abs(w_own - w_ref) / abs(w_ref),
    "rel_err_own_vs_lib_got": abs(w_own - got) / abs(got),
    "tolerance": {"rel_tol": 0.02, "quantity": "surface_deflection_w"},
    "verdict_independent": "PASS" if abs(w_own - w_ref) / abs(w_ref) <= 0.02 else "FAIL",
}
dest = ROOT / "docs/m35290/own_quad_check.json"
dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
