#!/usr/bin/env python3
"""INDEPENDENT recomputation for audit m29011 (reviewer of m28994).

This script deliberately does NOT import tensorphysics. It re-derives the
model output from the *documented* closure equations and the module constants,
using only the Python standard library, so the reviewer's "got" is computed on
an independent code path from the benchmark's run.py.

Documented model (src/tensorphysics/ice/adfreeze.py docstring):

    tau_adfreeze = tau_ref(dT) * eta_freeze(t, dT) * phi_rough(Ra) * phi_salt(T, S)

    tau_ref(dT) = min(tau_sat * dT / (dT + d_half), tau_ice_cap)
    eta_freeze  = 1 - exp(-h / h_gap),  h = sqrt(2*k*dT*t / (rho_i*L_f))
    phi_rough   = 1 + k_r*(1 - exp(-Ra/Ra_ref))
    phi_salt    = (1 - v_b)**n   (v_b = 0 for freshwater S=0)

Case params (case.json): T in {-2,-5,-10,-20} C, t=1e5 s, S=0 g/kg, Ra=0 um.
For S=0 and Ra=0 the roughness and salinity factors are exactly 1, so
got = tau_ref(dT) * eta_freeze(t, dT).
"""
import json
import math

# --- module constants (copied verbatim from adfreeze.py) ---
TAU_SAT_MPA = 5.8301
D_HALF_K = 76.1562
TAU_ICE_CAP_MPA = 2.0
K_ICE = 2.2
RHO_ICE = 917.0
LATENT_HEAT_FUSION = 3.34e5
H_GAP_M = 5.0e-3  # DEFAULT_GAP_SCALE_M

# --- case params ---
TEMPS = [-2.0, -5.0, -10.0, -20.0]
T_CONTACT = 1.0e5
SALINITY = 0.0
ROUGHNESS = 0.0

REF = {  # from case.json / references.py FREDERKING_ADFREEZE
    -2.0: 0.15, -5.0: 0.35, -10.0: 0.70, -20.0: 1.20,
}
TOL = 0.15


def tau_ref(dt):
    return min(TAU_SAT_MPA * dt / (dt + D_HALF_K), TAU_ICE_CAP_MPA)


def eta_freeze(dt, t):
    h = math.sqrt(2.0 * K_ICE * dt * t / (RHO_ICE * LATENT_HEAT_FUSION))
    return 1.0 - math.exp(-h / H_GAP_M)


rows = []
for tc in TEMPS:
    dt = -tc  # freshwater undercooling
    got = tau_ref(dt) * eta_freeze(dt, T_CONTACT)
    ref = REF[tc]
    rel = abs(got - ref) / abs(ref)
    rows.append({
        "T_C": tc, "ref_MPa": ref, "got_MPa": got,
        "rel_error": rel, "within_tol": rel <= TOL,
        "eta_freeze": eta_freeze(dt, T_CONTACT),
        "tau_ref_MPa": tau_ref(dt),
    })

out = {
    "independent": True,
    "imports_tensorphysics": False,
    "rows": rows,
    "max_rel_error": max(r["rel_error"] for r in rows),
    "verdict": "PASS" if all(r["within_tol"] for r in rows) else "FAIL",
}
print(json.dumps(out, indent=2))
with open(__file__.replace(".py", "_result.json"), "w") as f:
    json.dump(out, f, indent=2)
