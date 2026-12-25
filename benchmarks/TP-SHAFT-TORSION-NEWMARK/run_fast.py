#!/usr/bin/env python3
"""Fast local verification for TP-SHAFT-TORSION-NEWMARK (m35179 R3).

Runs the SAME Newmark-beta physics as run.py (N=2000, dt=1e-5, t_end=1.0)
but skips the solver's O(n_steps*n^2) energy diagnostic (not part of the
measured quantity theta_max).  Main loop is ~20 s; the authoritative full
run (including energy) is submitted to the cluster as cj15612.

Output: theta_max (Newmark vs exact modal), rel_error, and the comparison
plot -- written to results_fast.json / plot_fast.png for cross-checking
against the cluster run.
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


def run_newmark_fast(shaft, T0, omega, N, dt, t_end):
    """Newmark main loop only (skip O(n^2)-per-step energy diagnostic)."""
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
    # skip the energy diagnostic (not part of theta_max)
    solver._compute_energy = lambda x, v, a, F, dt: np.zeros(len(v))
    return solver.solve(t, F), t


def main():
    case_path = os.path.join(script_dir, 'case.json')
    with open(case_path) as f:
        case = json.load(f)
    p = case['params']
    G, J, L, T0, rho, omega = p['G'], p['J'], p['L'], p['T0'], p['rho'], p['omega']
    N = p.get('N', 2000)
    t_end = p.get('t_end', 1.0)
    dt = p.get('dt', 1e-5)
    n_modes = p.get('n_modes_ref', 2000)
    dt_ref = p.get('dt_ref', 1e-5)
    rel_tol = case['tolerance']['rel_tol']

    shaft = UniformShaftAnalytical(G=G, rho=rho, L=L, J=J)

    result, t_num = run_newmark_fast(shaft, T0, omega, N, dt, t_end)
    theta_num = result['x'][:, -1]
    theta_max_num = float(np.max(np.abs(theta_num)))
    t_at_max_num = float(t_num[int(np.argmax(np.abs(theta_num)))])

    t_ref = np.linspace(0.0, t_end, int(round(t_end / dt_ref)) + 1)
    theta_exact = modal_superposition_exact(shaft, T0, omega, t_ref, n_modes=n_modes)
    theta_max_exact = float(np.max(np.abs(theta_exact)))
    t_at_max_exact = float(t_ref[int(np.argmax(np.abs(theta_exact)))])

    rel_error = abs(theta_max_num - theta_max_exact) / abs(theta_max_exact)
    verdict = "PASS" if rel_error <= rel_tol else "FAIL"

    results = {
        "case": case['code'],
        "mode": "fast-local (energy diagnostic skipped)",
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
    with open(os.path.join(script_dir, 'results_fast.json'), 'w') as f:
        json.dump(results, f, indent=2)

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
    plot_path = os.path.join(script_dir, 'plot_fast.png')
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)

    print(json.dumps(results, indent=2))
    print(f"Verdict: {verdict}  (rel_error={rel_error:.4e}, tol={rel_tol})")
    return results


if __name__ == '__main__':
    main()
