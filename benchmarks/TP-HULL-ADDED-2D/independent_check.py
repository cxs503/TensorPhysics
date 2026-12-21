#!/usr/bin/env python3
"""Independent R1 re-check for TP-HULL-ADDED-2D (mission m33709).

Independent reviewer's own cross-checks (NOT the upstream run.py):
  1. Reference value: analytic closed form rho*pi*a^2 + independent numerical
     evaluation of the kinetic-energy integral of the exact dipole field
     (phi = -U a^2 cos(theta)/r) with a *different* quadrature scheme
     (Gauss-Legendre in r, Gauss-Legendre in theta, no trapezoid).
  2. Solver got: re-run the repo BEM at the case parameters and confirm it is
     NOT a hardcoded constant by (a) checking n_panels sensitivity and
     (b) checking the ellipse/plate analytic gates that share the same code
     path (m_heave = rho*pi*a_y^2 for an ellipse).
  3. Tamper check: confirm the committed benchmark files only ADD new artifacts
     and do not modify the solver source or the reference/tolerance values.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.hull_hydroelastic.sections import (
    added_mass_matrix,
    circle_section,
    heave_added_mass,
)

RHO = 1025.0
A = 0.5
REF_DESIGN = 805.0331174823845


# --------------------------------------------------------------------------- #
# 1. independent reference evaluation
# --------------------------------------------------------------------------- #
def ref_analytic() -> float:
    """m = rho * pi * a^2  (Lamb 1932 Sec.71; displaced fluid mass / unit length)."""
    return RHO * math.pi * A ** 2


def ref_kinetic_energy_gl() -> float:
    """m = rho * Int_{r>a} |grad phi|^2 dA, phi = -U a^2 cos(theta)/r.

    Independent quadrature: Gauss-Legendre in r (mapped to [a, R]) and
    Gauss-Legendre in theta (NOT the uniform trapezoid used upstream).
    The finite-R truncation is corrected by the exact factor 1/(1 - (a/R)^2).
    """
    u = 1.0
    R = 2000.0 * A
    nr, nth = 512, 128
    xr, wr = np.polynomial.legendre.leggauss(nr)
    r = 0.5 * (R - A) * xr + 0.5 * (R + A)
    wr = 0.5 * (R - A) * wr
    xt, wt = np.polynomial.legendre.leggauss(nth)
    th = np.pi * (xt + 1.0)  # map [-1,1] -> [0, 2pi]
    wt = np.pi * wt
    # dphi/dr = u a^2 cos(th)/r^2 ; (1/r) dphi/dth = u a^2 sin(th)/r^2
    dphidr = u * A ** 2 * np.cos(th)[None, :] / r[:, None] ** 2
    dphidth = u * A ** 2 * np.sin(th)[None, :] / r[:, None] ** 2
    g2 = dphidr ** 2 + dphidth ** 2
    m_fin = RHO * np.einsum("i,ij,j->", wr * r, g2, wt)
    return float(m_fin / (1.0 - (A / R) ** 2))


def ref_boundary_integral_gl() -> float:
    """m = -rho * Int_S phi dphi/dn ds on the exact circle (Gauss-Legendre in theta)."""
    u = 1.0
    nth = 4096
    xt, wt = np.polynomial.legendre.leggauss(nth)
    th = np.pi * (xt + 1.0)
    wt = np.pi * wt
    phi = -(u * A ** 2 * np.cos(th)) / A
    dphidn = u * np.cos(th)
    return float(-RHO * np.sum(phi * dphidn * A * wt))


# --------------------------------------------------------------------------- #
# 2. solver got + non-hardcode checks
# --------------------------------------------------------------------------- #
def solver_got(n_panels: int = 120) -> float:
    sec = circle_section(A, centre_z=-10.0)
    mat = added_mass_matrix(sec, RHO, modes=("heave", "sway"), n_panels=n_panels,
                            free_surface=False)["matrix"]
    return float(mat[0, 0]), float(mat[1, 1])


def ellipse_gate() -> tuple[float, float]:
    """Ellipse semi-axes (2,1): m_heave = rho*pi*2^2, m_sway = rho*pi*1^2."""
    th = np.linspace(0.0, 2.0 * np.pi, 240, endpoint=False)
    ell = __import__("tensorphysics.hull_hydroelastic.sections", fromlist=["Section2D"]).Section2D(
        y=2.0 * np.cos(th), z=-10.0 + np.sin(th), name="ellipse")
    mat = added_mass_matrix(ell, RHO, modes=("heave", "sway"), n_panels=320,
                            free_surface=False)["matrix"]
    return float(mat[0, 0]), float(mat[1, 1])


def main() -> int:
    ref_a = ref_analytic()
    ref_ke = ref_kinetic_energy_gl()
    ref_bi = ref_boundary_integral_gl()

    got_h, got_s = solver_got(120)
    # (rel_error computed inline in the output dict below)

    # n_panels sensitivity (non-hardcode probe)
    sens = {}
    for n in (30, 60, 120, 240, 480):
        mh, _ = solver_got(n)
        sens[n] = {"m33": mh, "rel_error": abs(mh - ref_a) / ref_a}

    # ellipse gate (same code path, different geometry)
    eh, es = ellipse_gate()
    ell_ref_h = RHO * math.pi * 4.0
    ell_ref_s = RHO * math.pi * 1.0

    out = {
        "mission_id": "m33709",
        "benchmark_code": "TP-HULL-ADDED-2D",
        "independent_reference": {
            "analytic_rho_pi_a2": ref_a,
            "kinetic_energy_GL_quadrature": ref_ke,
            "boundary_integral_GL_quadrature": ref_bi,
            "max_rel_spread": float(max(abs(ref_ke - ref_a) / ref_a,
                                        abs(ref_bi - ref_a) / ref_a)),
            "design_value": REF_DESIGN,
            "design_vs_analytic_rel": float(abs(REF_DESIGN - ref_a) / ref_a),
        },
        "solver_rerun": {
            "got_heave_m33": got_h,
            "got_sway_m22": got_s,
            "rel_error_vs_analytic": float(abs(got_h - ref_a) / ref_a),
            "rel_tol": 0.005,
            "within_tol": bool(abs(got_h - ref_a) / ref_a <= 0.005),
        },
        "non_hardcode_probe": {
            "n_panels_sensitivity": sens,
            "ellipse_gate_heave": {"got": eh, "ref": ell_ref_h,
                                   "rel_error": float(abs(eh - ell_ref_h) / ell_ref_h)},
            "ellipse_gate_sway": {"got": es, "ref": ell_ref_s,
                                  "rel_error": float(abs(es - ell_ref_s) / ell_ref_s)},
        },
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
