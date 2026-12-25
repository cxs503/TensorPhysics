#!/usr/bin/env python3
"""Independent reference verification for TP-SHAFT-TORSION-NEWMARK (m35179 R3).

Cross-checks the design-sheet reference (theta_max = 1.0e-3 rad) against
independent derivations:

  A. Static tip angle (closed form):  theta_static = T0*L/(G*J)
  B. First natural frequency (closed form):  omega_1 = pi*c/(2L), c=sqrt(G/rho)
  C. Exact modal superposition (vectorized, free end), n_modes -> convergence
  D. Independent ODE integration of the first K modal equations
     (scipy.integrate.solve_ivp, RK45) -- a second numerical path that does
     NOT share the vectorized modal-summation code.  D is compared against
     C with the SAME K (validates the modal-ODE formulation); C's
     K=2000->10000 convergence then validates the truncation.

All numbers are printed as JSON for zero-hand-copy injection.
"""
import json
import numpy as np
from scipy.integrate import solve_ivp

G = 8e10
J = 0.006136
L = 5.0
T0 = 1000.0
rho = 7850.0
omega = 62.83185307179586
t_end = 1.0

c = np.sqrt(G / rho)
omega_1 = np.pi * c / (2.0 * L)
theta_static = T0 * L / (G * J)


def modal_exact(n_modes, n_t=100001):
    """Exact modal superposition at the free end (z=L)."""
    t = np.linspace(0.0, t_end, n_t)
    ns = np.arange(1, n_modes + 1)
    omega_n = (2 * ns - 1) * np.pi * c / (2.0 * L)
    phi_n_L = np.where(ns % 2 == 1, 1.0, -1.0)
    M_n = rho * J * L / 2.0
    coeff = phi_n_L * T0 / M_n
    denom = omega_n ** 2 - omega ** 2
    denom = np.where(np.abs(denom) < 1e-10, 1e-10, denom)
    s_force = np.sin(omega * t)
    out = np.zeros_like(t)
    for i in range(0, n_modes, 200):
        sl = slice(i, min(i + 200, n_modes))
        s_mode = np.sin(omega_n[sl][:, None] * t[None, :])
        q = coeff[sl][:, None] * (s_force[None, :]
                                  - (omega / omega_n[sl])[:, None] * s_mode) / denom[sl][:, None]
        out += (phi_n_L[sl][:, None] * q).sum(axis=0)
    return t, out


def ode_integrate(K, n_t=20001):
    """Independent RK45 integration of the first K modal ODEs."""
    ns = np.arange(1, K + 1)
    omega_n = (2 * ns - 1) * np.pi * c / (2.0 * L)
    phi_n_L = np.where(ns % 2 == 1, 1.0, -1.0)
    M_n = rho * J * L / 2.0
    f_amp = phi_n_L * T0 / M_n

    def rhs(t, y):
        q = y[:K]
        qp = y[K:]
        return np.concatenate([qp, -omega_n ** 2 * q + f_amp * np.sin(omega * t)])

    y0 = np.zeros(2 * K)
    sol = solve_ivp(rhs, (0.0, t_end), y0, method='RK45',
                    rtol=1e-9, atol=1e-11, dense_output=True)
    t = np.linspace(0.0, t_end, n_t)
    y = sol.sol(t)
    return t, (phi_n_L[:, None] * y[:K]).sum(axis=0)


# --- C: convergence of the exact modal sum ---
t_c, theta_c = modal_exact(2000)
t_c5, theta_c5 = modal_exact(5000)
t_c10, theta_c10 = modal_exact(10000)

# --- D: independent ODE path, same K as C for a fair comparison ---
K_ode = 50
t_d, theta_d = ode_integrate(K_ode)
t_cK, theta_cK = modal_exact(K_ode, n_t=20001)

out = {
    "params": {"G": G, "J": J, "L": L, "T0": T0, "rho": rho, "omega": omega},
    "A_static_tip_angle_rad": theta_static,
    "B_omega1_rad_s": float(omega_1),
    "B_f1_Hz": float(omega_1 / (2 * np.pi)),
    "B_omega_over_omega1": float(omega / omega_1),
    "design_ref_rad": 1.0e-3,
    "design_ref_over_static": 1.0e-3 / theta_static,
    "C_modal_2000_theta_max_rad": float(np.max(np.abs(theta_c))),
    "C_modal_2000_t_at_max": float(t_c[int(np.argmax(np.abs(theta_c)))]),
    "C_modal_5000_theta_max_rad": float(np.max(np.abs(theta_c5))),
    "C_modal_10000_theta_max_rad": float(np.max(np.abs(theta_c10))),
    "C_convergence_rel_5000_vs_2000": float(
        abs(np.max(np.abs(theta_c5)) - np.max(np.abs(theta_c))) / np.max(np.abs(theta_c))),
    "C_convergence_rel_10000_vs_2000": float(
        abs(np.max(np.abs(theta_c10)) - np.max(np.abs(theta_c))) / np.max(np.abs(theta_c))),
    "D_ode_rk45_K50_theta_max_rad": float(np.max(np.abs(theta_d))),
    "D_t_at_max": float(t_d[int(np.argmax(np.abs(theta_d)))]),
    "C_modal_K50_theta_max_rad": float(np.max(np.abs(theta_cK))),
    "D_vs_C_sameK_rel": float(
        abs(np.max(np.abs(theta_d)) - np.max(np.abs(theta_cK))) / np.max(np.abs(theta_cK))),
}
print(json.dumps(out, indent=2))
