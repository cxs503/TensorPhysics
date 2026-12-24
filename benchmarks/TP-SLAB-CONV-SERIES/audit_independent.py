#!/usr/bin/env python
"""Independent re-verification for TP-SLAB-CONV-SERIES (mission 33695).

Deliberately does NOT import run.py's exact_theta / eigen_roots.  Uses a
different root-finder (Newton-Raphson with analytic derivative of
f(z)=z*tan(z)-Bi) and a different number of roots, to cross-check the
reference values and the FEM 'got' values independently.

Reference (Carslaw & Jaeger 1959 sec 3.4; Incropera & DeWitt sec 5.4):
    theta(X, Fo) = sum_n 4 sin(zeta_n)/(2 zeta_n + sin 2 zeta_n)
                   exp(-zeta_n^2 Fo) cos(zeta_n X),  zeta_n tan(zeta_n)=Bi
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

from tensorphysics.thermo_mechanical.heat import heat1d_transient  # noqa: E402


def _f(z, Bi):
    return z * np.tan(z) - Bi


def _fp(z):
    """d/dz [z tan z] = tan z + z sec^2 z."""
    return np.tan(z) + z / np.cos(z) ** 2


def newton_roots(Bi, n_roots, tol=1e-15):
    """Newton-Raphson roots of z tan z = Bi in (0,pi/2),(pi,3pi/2),...

    Independent of run.py's brentq-based eigen_roots.
    """
    roots = []
    for k in range(n_roots):
        # bracket for the k-th root: (k*pi, (k+0.5)*pi)
        a = k * np.pi + 1e-12
        b = (k + 0.5) * np.pi - 1e-12
        if k == 0:
            a = 1e-12
        fa, fb = _f(a, Bi), _f(b, Bi)
        if fa * fb > 0:
            break  # no root in this bracket (should not happen for Bi=1)
        # Newton from the bracket midpoint
        z = 0.5 * (a + b)
        for _ in range(200):
            fz = _f(z, Bi)
            if abs(fz) < tol:
                break
            dz = fz / _fp(z)
            z -= dz
            if not (a < z < b):
                z = 0.5 * (a + b)  # re-center if Newton left the bracket
        roots.append(z)
    return np.asarray(roots, dtype=float)


def series_theta(X, Fo, Bi, roots):
    """Eigenfunction series, vectorised over roots."""
    s = 4.0 * np.sin(roots) / (2.0 * roots + np.sin(2.0 * roots))
    return float(np.sum(s * np.exp(-roots ** 2 * Fo) * np.cos(roots * X)))


def main():
    Bi = 1.0
    Fo = 0.2
    design = {
        "theta_insulated_face": 0.9506417785054655,   # case.json design value
        "theta_convection_face": 0.6433907844774378,  # case.json design value
    }

    # --- independent reference computation (Newton, 400 / 1000 / 2000 roots)
    ref = {}
    for n in (400, 1000, 2000):
        r = newton_roots(Bi, n)
        ref[f"n{n}"] = {
            "theta_ins": series_theta(0.0, Fo, Bi, r),
            "theta_conv": series_theta(1.0, Fo, Bi, r),
            "n_roots_found": r.size,
        }

    # --- FEM rerun (same params as repro_cmd), independent of run.py's main
    L, k, rho, c, h, T_inf, T0 = 0.1, 50.0, 7800.0, 500.0, 500.0, 0.0, 20.0
    alpha = k / (rho * c)
    t_end = Fo * L ** 2 / alpha
    n_nodes, n_steps = 41, 200
    x = np.linspace(0.0, L, n_nodes)
    times = np.linspace(0.0, t_end, n_steps + 1)
    res = heat1d_transient(x, k, rho, c, times, T0=T0,
                           bc_left={"type": "flux", "value": 0.0},
                           bc_right={"type": "convection", "h": h, "T_inf": T_inf},
                           theta=1.0)
    T_end = res["T"][-1]
    got_ins = (T_end[0] - T_inf) / (T0 - T_inf)
    got_conv = (T_end[-1] - T_inf) / (T0 - T_inf)

    # --- compare against committed results.json (the thing being audited)
    committed = json.load(open(os.path.join(HERE, "results.json")))
    c_ins = committed["got"]["theta_insulated_face"]["value"]
    c_conv = committed["got"]["theta_convection_face"]["value"]

    # --- rel errors vs design reference
    rel_ins = abs(got_ins - design["theta_insulated_face"]) / design["theta_insulated_face"]
    rel_conv = abs(got_conv - design["theta_convection_face"]) / design["theta_convection_face"]

    out = {
        "mission_id": 33695,
        "independent_ref": ref,
        "design_ref": design,
        "ref_match_design": {
            "n400_ins": abs(ref["n400"]["theta_ins"] - design["theta_insulated_face"]),
            "n400_conv": abs(ref["n400"]["theta_conv"] - design["theta_convection_face"]),
            "n2000_ins": abs(ref["n2000"]["theta_ins"] - design["theta_insulated_face"]),
            "n2000_conv": abs(ref["n2000"]["theta_conv"] - design["theta_convection_face"]),
        },
        "series_convergence": {
            "ins_n400_to_n2000": abs(ref["n400"]["theta_ins"] - ref["n2000"]["theta_ins"]),
            "conv_n400_to_n2000": abs(ref["n400"]["theta_conv"] - ref["n2000"]["theta_conv"]),
        },
        "fem_got": {"theta_ins": got_ins, "theta_conv": got_conv},
        "committed_got": {"theta_ins": c_ins, "theta_conv": c_conv},
        "got_match_committed": {
            "ins": abs(got_ins - c_ins),
            "conv": abs(got_conv - c_conv),
        },
        "rel_error_vs_design": {"theta_ins": rel_ins, "theta_conv": rel_conv},
        "tolerance": {"rel_tol": 0.005},
        "verdict": "PASS" if max(rel_ins, rel_conv) <= 0.005 else "FAIL",
        "physics_sanity": {
            "alpha_m2s": alpha,
            "t_end_s": t_end,
            "Bi": h * L / k,
            "dt_s": t_end / n_steps,
            "dx_m": L / (n_nodes - 1),
        },
    }
    print(json.dumps(out, indent=2))
    with open(os.path.join(HERE, "audit_independent.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
