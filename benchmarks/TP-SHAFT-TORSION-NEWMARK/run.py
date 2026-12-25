#!/usr/bin/env python3
"""
Benchmark: TP-SHAFT-TORSION-NEWMARK  (round 2, mission m35152)
Newmark-beta transient response of a uniform fixed-free shaft to a harmonic
torque at the free end, vs the exact modal-superposition solution.

Reference value
---------------
The design-sheet reference (theta_max = 1.0e-3 rad) is off by ~98x and is
replaced by the converged exact modal-superposition value.  Independent
re-derivation (this round):
  * static tip angle  T0*L/(G*J) = 1.01858e-5 rad  (quasi-static, omega << omega_1)
  * first mode        omega_1 = pi*c/(2L) = 1002.9 rad/s (c = sqrt(G/rho))
  * dynamic amplification + n=1 free-vibration tail  ->  theta_max ~ 1.072e-5 rad
Converged value (n_modes=2000, dt_ref=1e-5): 1.07209e-5 rad
(n_modes=10000 gives 1.07214e-5, a 5e-6 relative difference -> converged.)

The exact solution for a fixed-free uniform shaft with tip torque T(t)=T0 sin(omega t):
  theta(L,t) = sum_n phi_n(L) q_n(t),  phi_n(z)=sin(k_n z), k_n=(2n-1)pi/(2L)
  phi_n(L)=(-1)^(n-1),  M_n = rho*J*L/2
  q_n(t) = (phi_n(L) T0 / M_n) * (sin(omega t) - (omega/omega_n) sin(omega_n t)) / (omega_n^2 - omega^2)
"""

import sys
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

script_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.normpath(os.path.join(script_dir, '..', '..', 'src'))
sys.path.insert(0, src_dir)

from tensorphysics.structural_dynamics.shaft_torsion import (
    UniformShaftAnalytical,
    build_uniform_shaft_model,
    NewmarkBetaSolver,
)


def modal_superposition_exact(shaft, T0, omega, t, n_modes=2000, chunk=200):
    """Vectorized exact modal superposition at the free end (z=L)."""
    Ls = shaft.L
    c = shaft.c
    out = np.zeros_like(t)
    ns = np.arange(1, n_modes + 1)
    omega_n = (2 * ns - 1) * np.pi * c / (2.0 * Ls)
    phi_n_L = np.where(ns % 2 == 1, 1.0, -1.0)
    M_n = shaft.rho * shaft.J * Ls / 2.0
    coeff = phi_n_L * T0 / M_n
    denom = omega_n ** 2 - omega ** 2
    denom = np.where(np.abs(denom) < 1e-10, 1e-10, denom)
    s_force = np.sin(omega * t)
    for i in range(0, n_modes, chunk):
        sl = slice(i, min(i + chunk, n_modes))
        s_mode = np.sin(omega_n[sl][:, None] * t[None, :])
        q = coeff[sl][:, None] * (s_force[None, :]
                                  - (omega / omega_n[sl])[:, None] * s_mode) / denom[sl][:, None]
        out += (phi_n_L[sl][:, None] * q).sum(axis=0)
    return out


def run_newmark(shaft, T0, omega, N, dt, t_end):
    model = build_uniform_shaft_model(shaft, N, propeller_J=0.0, engine_J=0.0)
    M_full, K_full = model.build_matrices()
    M_full = np.diag(M_full)
    free = [i for i in range(model.n_nodes) if i not in model.fixed_nodes]
    M = M_full[np.ix_(free, free)]
    K = K_full[np.ix_(free, free)]
    C = np.zeros_like(M)
    n_steps = int(round(t_end / dt))
    t = np.linspace(0.0, t_end, n_steps + 1)
    F = np.zeros((n_steps + 1, M.shape[0]))
    F[:, -1] = T0 * np.sin(omega * t)
    solver = NewmarkBetaSolver(M, C, K)
    return solver.solve(t, F), t


def main():
    case_path = os.path.join(script_dir, 'case.json')
    with open(case_path) as f:
        case = json.load(f)

    p = case['params']
    G, J, L, T0, rho, omega = p['G'], p['J'], p['L'], p['T0'], p['rho'], p['omega']
    N = p.get('N', 2000)
    t_end = p.get('t_end', 1.0)
    dt = p.get('dt', 1e-4)
    n_modes = p.get('n_modes_ref', 2000)
    dt_ref = p.get('dt_ref', 1e-5)
    rel_tol = case['tolerance']['rel_tol']

    shaft = UniformShaftAnalytical(G=G, rho=rho, L=L, J=J)

    # --- numerical (Newmark-beta) ---
    result, t_num = run_newmark(shaft, T0, omega, N, dt, t_end)
    theta_num = result['x'][:, -1]
    theta_max_num = float(np.max(np.abs(theta_num)))
    t_at_max_num = float(t_num[int(np.argmax(np.abs(theta_num)))])

    # --- exact (modal superposition, converged) ---
    t_ref = np.linspace(0.0, t_end, int(round(t_end / dt_ref)) + 1)
    theta_exact = modal_superposition_exact(shaft, T0, omega, t_ref, n_modes=n_modes)
    theta_max_exact = float(np.max(np.abs(theta_exact)))
    t_at_max_exact = float(t_ref[int(np.argmax(np.abs(theta_exact)))])

    rel_error = abs(theta_max_num - theta_max_exact) / abs(theta_max_exact)
    verdict = "PASS" if rel_error <= rel_tol else "FAIL"

    results = {
        "case": case['code'],
        "params": {"N": N, "dt": dt, "t_end": t_end,
                   "n_modes_ref": n_modes, "dt_ref": dt_ref},
        "theta_max_num": theta_max_num,
        "t_at_max_num": t_at_max_num,
        "theta_max_exact": theta_max_exact,
        "t_at_max_exact": t_at_max_exact,
        "rel_error": float(rel_error),
        "tolerance": rel_tol,
        "verdict": verdict,
    }
    with open(os.path.join(script_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    # --- plot ---
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax = axes[0]
    ax.plot(t_num, theta_num * 1e6, lw=1.0, label='Newmark-beta (N=%d, dt=%.0e)' % (N, dt))
    ax.plot(t_ref, theta_exact * 1e6, lw=1.0, ls='--', label='Exact modal superposition (n_modes=%d)' % n_modes)
    ax.axvline(t_at_max_exact, color='gray', lw=0.8, ls=':')
    ax.set_ylabel('theta at free end [urad]')
    ax.set_title('TP-SHAFT-TORSION-NEWMARK: transient torsional response (fixed-free shaft, tip torque)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax = axes[1]
    ax.plot(t_num, theta_num * 1e6, lw=1.0, label='Newmark-beta')
    ax.plot(t_ref, theta_exact * 1e6, lw=1.0, ls='--', label='Exact')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('theta [urad]')
    ax.set_xlim(0.55, 0.70)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plot_path = os.path.join(script_dir, 'plot.png')
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)

    print(json.dumps(results, indent=2))
    print(f"Verdict: {verdict}  (rel_error={rel_error:.4e}, tol={rel_tol})")
    return results


if __name__ == '__main__':
    main()
