#!/usr/bin/env python3
"""m31456 independent re-verification of TP-HULLGIRDER-LONGWAVE (audit R1).

Independence notes
------------------
* The reference value is re-derived HERE from first principles (static
  balance of a uniform free-free barge in a long cosine wave), NOT taken
  from run.py or case.json:

      zeta(x) = zeta_a cos(kx),  long-wave limit kL -> 0
      rigid-body heave  eta = (1/L) Int zeta dx  = zeta_a (1 - k^2 L^2/24)
      pitch theta = 0 by symmetry
      q(x) = rho g B (zeta(x) - eta) = rho g B zeta_a k^2 (L^2/24 - x^2/2)
      M(0) = Int_{-L/2}^{0} (-s) q(s) ds  (free-free, self-balanced load)
           = rho g B zeta_a k^2 L^4 / 384   (exact polynomial integral)

  The exact polynomial integral is evaluated symbolically by hand and
  cross-checked with an independent Simpson quadrature (own implementation,
  200001 points) and a 32-point Gauss-Legendre rule (own node/weight
  generation via numpy polynomial roots).

* The "got" value is produced by the operator under test
  (tensorphysics.hullgirder.girder.shear_and_moment, support="free") called
  directly from THIS script on the analytic load profile - run.py is not
  imported and its results are not read.

* The case's stored reference (case.json) and the rerun's results.json are
  compared against the first-principles value.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np

sys.path.insert(0, "/root/tp-agent/work/m31456/src")
from tensorphysics.hullgirder.girder import shear_and_moment  # noqa: E402
from tensorphysics.hullgirder.model import RHO_WATER, GRAVITY  # noqa: E402
from tensorphysics.hullgirder.wave import (  # noqa: E402
    long_wave_closed_form_moment,
    wave_moment_rao,
)
from tensorphysics.hullgirder.model import ShipGirder  # noqa: E402

# ----------------------------- case parameters ------------------------------
L, B, WL, AMP = 200.0, 30.0, 400.0, 1.0
RHO, G = RHO_WATER, GRAVITY
K = 2.0 * math.pi / WL
REL_TOL = 0.01

out = {"parameters": {"L": L, "B": B, "wavelength": WL, "amplitude": AMP,
                      "rho": RHO, "g": G, "k": K, "kL": K * L}}

# ------------------- (1) first-principles reference -------------------------
C = RHO * G * B * AMP * K ** 2  # load scale [N/m per m^2]

# exact polynomial integral: M(0) = C * Int_{-L/2}^{0} (s^2/2 - L^2/24) s ds
#   = C * [ s^4/8 - L^2 s^2/48 ]_{-L/2}^{0}
#   = C * ( -L^4/128 + L^4/192 ) * (-1)  ->  C L^4 / 384
M_exact_poly = C * L ** 4 / 384.0


def q_analytic(x: np.ndarray) -> np.ndarray:
    return C * (L ** 2 / 24.0 - np.asarray(x) ** 2 / 2.0)


def simpson_m0(n: int) -> float:
    """Own Simpson quadrature of M(0) = Int_{-L/2}^{0} (-s) q(s) ds."""
    assert n % 2 == 1
    x = np.linspace(-0.5 * L, 0.0, n)
    f = (-x) * q_analytic(x)
    h = x[1] - x[0]
    s = f[0] + f[-1] + 4.0 * f[1:-1:2].sum() + 2.0 * f[2:-2:2].sum()
    return float(s * h / 3.0)


def gauss_legendre_m0(m: int) -> float:
    """Own Gauss-Legendre (nodes/weights from numpy poly roots)."""
    t, w = np.polynomial.legendre.leggauss(m)
    x = -0.5 * L + 0.5 * L * (t + 1.0) / 2.0  # map [-1,1] -> [-L/2, 0]
    f = (-x) * q_analytic(x)
    return float(0.25 * L * (w * f).sum())


M_simpson = simpson_m0(200001)
M_gauss = gauss_legendre_m0(32)

# ------------------- (2) got: operator under test, called directly ----------
x401 = np.linspace(-0.5 * L, 0.5 * L, 401)
v, m = shear_and_moment(x401, q_analytic(x401), support="free")
M_got = float(abs(m[m.size // 2]))

# own trapezoid of the same cumulative moment (independent of repo operator)
# to cross-check the operator: M(0) via trapezoid of V on [-L/2, 0]
V_own = np.concatenate(([0.0], np.cumsum(0.5 * (q_analytic(x401)[1:] + q_analytic(x401)[:-1]) * np.diff(x401))))
M_own_trap = float(abs(np.trapezoid(V_own[:201], x401[:201])))

# ------------------- (3) convergence ladder, own trapezoid ------------------
ladder = []
for n in (101, 201, 401, 801, 1601):
    xx = np.linspace(-0.5 * L, 0.5 * L, n)
    qq = q_analytic(xx)
    # own cumulative trapezoid (no rigid-body removal; load is self-balanced
    # to O(dx^2), so the difference vs the repo operator is negligible)
    vv = np.concatenate(([0.0], np.cumsum(0.5 * (qq[1:] + qq[:-1]) * np.diff(xx))))
    mm = np.concatenate(([0.0], np.cumsum(0.5 * (vv[1:] + vv[:-1]) * np.diff(xx))))
    mid = float(abs(mm[mm.size // 2]))
    ladder.append({"n_nodes": n, "M_mid": mid,
                   "rel_error": abs(mid - M_exact_poly) / M_exact_poly})

# ------------------- (4) compare with stored values -------------------------
case = json.load(open("/root/tp-agent/work/m31456/benchmarks/TP-HULLGIRDER-LONGWAVE/case.json"))
results = json.load(open("/root/tp-agent/work/m31456/benchmarks/TP-HULLGIRDER-LONGWAVE/results.json"))
ref_case = float(case["ref"][0]["value"])
ref_rerun = float(results["primary_check"]["M_closed_Nm"])
got_rerun = float(results["primary_check"]["M_numeric_Nm"])
rel_rerun = float(results["primary_check"]["rel_error"])

out["reference"] = {
    "first_principles_exact_poly": M_exact_poly,
    "simpson_200001": M_simpson,
    "gauss_legendre_32": M_gauss,
    "repo_helper_long_wave_closed_form_moment":
        long_wave_closed_form_moment(L, B, WL, AMP),
    "case_json_stored": ref_case,
    "rerun_results_stored": ref_rerun,
    "max_spread_rel": max(abs(abs(v) - M_exact_poly) for v in
                          [M_simpson, M_gauss, ref_case, ref_rerun,
                           long_wave_closed_form_moment(L, B, WL, AMP)]) / M_exact_poly,
}
out["got"] = {
    "repo_operator_401": M_got,
    "own_trapezoid_401": M_own_trap,
    "rerun_results_stored": got_rerun,
}
out["rel_error"] = {
    "mine_got_vs_ref": abs(M_got - M_exact_poly) / M_exact_poly,
    "rerun_stored": rel_rerun,
    "rel_tol": REL_TOL,
    "pass": abs(M_got - M_exact_poly) / M_exact_poly <= REL_TOL,
}
out["convergence_own_trap"] = ladder

# ------------------- (5) strip solver long-wave limit, one point ------------
barge = ShipGirder(length=L, breadth=B, draught=12.0, block_coefficient=1.0,
                   waterplane_exponent=0.0, n_nodes=401)
omega = float(np.sqrt(2.0 * np.pi * G / (50.0 * L)))
ms = wave_moment_rao(barge, omega, amplitude=AMP, smith=False)
M_strip = float(abs(ms[ms.size // 2]))
M_closed_50L = long_wave_closed_form_moment(L, B, 50.0 * L, AMP)
out["strip_solver_check"] = {
    "wavelength_over_L": 50.0,
    "M_strip": M_strip,
    "M_closed": M_closed_50L,
    "rel_error": abs(M_strip - M_closed_50L) / M_closed_50L,
}

print(json.dumps(out, indent=2))
with open("/root/tp-agent/work/m31456/docs/m31456/independent_check.json", "w") as f:
    json.dump(out, f, indent=2)
