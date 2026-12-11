#!/usr/bin/env python3
"""
Independent review (m31451) cross-check for TP-MOVINGLOAD-FRYBA.

Re-implements the Fryba (1972) modal series for a simply-supported
Euler-Bernoulli beam under a moving point load FROM SCRATCH (no import of
tensorphysics.moving_load.analytic), so the "reference" DAF and the static
anchor are verified by an independent code path.

Physics:
  * SS beam:  phi_n(x) = sin(n pi x / L),  M_n = rhoA L / 2,
              w_n = (n pi / L)^2 * sqrt(EI / rhoA),  W_n = n pi V / L.
  * Point load P enters at x=0, t=0, travels at V to x=L (residence L/V).
  * Modal ODE:  M_n q''_n + K_n q_n = P sin(W_n t)   (undamped, at rest).
  * Closed form (Fryba 1972, W_n != w_n):
        q_n(t) = P / [M_n (w_n^2 - W_n^2)] * [ sin(W_n t) - (W_n/w_n) sin(w_n t) ]
  * Resonance limit (W_n -> w_n, L'Hopital):
        q_n(t) = P / (2 M_n w_n) * [ sin(w_n t)/w_n - t cos(w_n t) ]
  * Free vibration after load exit (t > L/V): q_n = q_n(tc) cos(w_n tau)
        + (qd_n(tc)/w_n) sin(w_n tau).
  * Midspan: u(t) = sum_n q_n(t) * sin(n pi / 2)   (odd n only).
  * DAF = max|u(t)| / (P L^3 / 48 EI)   over t in [0, L/V].

Outputs a JSON with the independent got values and rel_error vs the
case-sheet reference.
"""

import json
import math

L = 150.0
EI = 3.78e12
rhoA = 151536.0
P = 5.0e6
N_MODES = 100
N_T = 20000  # fine time grid for the peak search


def omega(n: int) -> float:
    return (n * math.pi / L) ** 2 * math.sqrt(EI / rhoA)


def modal_mass(n: int) -> float:
    return 0.5 * rhoA * L


def static_midspan(P: float) -> float:
    """Exact closed form P L^3 / (48 EI) -- independent of any solver."""
    return P * L ** 3 / (48.0 * EI)


def main() -> None:
    v_cr = omega(1) * L / math.pi
    t_c = L / v_cr  # residence / crossing time

    # --- static anchor (independent closed form) ---------------------------
    u_static = static_midspan(P)

    # --- modal series from scratch ------------------------------------------
    # Precompute per-mode constants.
    w = [omega(n) for n in range(1, N_MODES + 1)]
    W = [n * math.pi * v_cr / L for n in range(1, N_MODES + 1)]
    M = [modal_mass(n) for n in range(1, N_MODES + 1)]
    phi_mid = [math.sin(n * math.pi / 2.0) for n in range(1, N_MODES + 1)]

    def q_n(n_idx: int, t: float) -> float:
        """q_n(t) for t in [0, t_c] (during) or [t_c, ...] (free vibration)."""
        n = n_idx + 1
        wn, Wn, Mn = w[n_idx], W[n_idx], M[n_idx]
        d = wn ** 2 - Wn ** 2
        resonant = abs(d) <= 1e-8 * wn ** 2
        if t <= t_c:
            if resonant:  # W_n == w_n (first mode at V_cr)
                return (P / (2.0 * Mn * wn)) * (
                    math.sin(wn * t) / wn - t * math.cos(wn * t)
                )
            return (P / (Mn * d)) * (
                math.sin(Wn * t) - (Wn / wn) * math.sin(wn * t)
            )
        # free vibration after the load has left the span
        if resonant:
            qc = (P / (2.0 * Mn * wn)) * (
                math.sin(wn * t_c) / wn - t_c * math.cos(wn * t_c)
            )
            qdc = (P / (2.0 * Mn)) * (
                math.cos(wn * t_c) - math.cos(wn * t_c) + wn * t_c * math.sin(wn * t_c)
            )
        else:
            qc = (P / (Mn * d)) * (
                math.sin(Wn * t_c) - (Wn / wn) * math.sin(wn * t_c)
            )
            qdc = (P / (Mn * d)) * (
                Wn * math.cos(Wn * t_c) - Wn * math.cos(wn * t_c)
            )
        tau = t - t_c
        return qc * math.cos(wn * tau) + (qdc / wn) * math.sin(wn * tau)

    # --- peak search on a fine grid ------------------------------------------
    u_max = 0.0
    t_peak = 0.0
    for i in range(N_T + 1):
        t = t_c * i / N_T
        u = sum(q_n(ni, t) * phi_mid[ni] for ni in range(N_MODES))
        if abs(u) > u_max:
            u_max = abs(u)
            t_peak = t

    daf = u_max / u_static

    # --- report ---------------------------------------------------------------
    ref = {
        "static_midspan_m": 0.09300595238095238,
        "daf_analytic": 1.5480736519747562,
        "u_analytic_m": 0.14398006435777122,
    }
    got = {
        "static_midspan_m": u_static,
        "daf": daf,
        "u_peak_m": u_max,
        "t_peak_s": t_peak,
        "v_cr_m_s": v_cr,
        "t_crossing_s": t_c,
    }
    rel = {
        "static": abs(u_static - ref["static_midspan_m"]) / abs(ref["static_midspan_m"]),
        "daf": abs(daf - ref["daf_analytic"]) / abs(ref["daf_analytic"]),
        "u_peak": abs(u_max - ref["u_analytic_m"]) / abs(ref["u_analytic_m"]),
    }

    out = {
        "independent_check": "from-scratch Fryba modal series (no repo analytic import)",
        "params": {"L": L, "EI": EI, "rhoA": rhoA, "P": P, "n_modes": N_MODES, "n_t": N_T},
        "ref": ref,
        "got": got,
        "rel_error": rel,
        "all_within_1pct": all(v <= 0.01 for v in rel.values()),
    }
    print(json.dumps(out, indent=2))
    with open("indep_check_result.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
