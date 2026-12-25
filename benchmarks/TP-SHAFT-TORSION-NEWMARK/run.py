#!/usr/bin/env python3
"""
Benchmark: TP-SHAFT-TORSION-NEWMARK
Newmark-beta transient response of a uniform shaft to a harmonic torque pulse vs exact modal superposition.
"""

import sys
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add src to path
script_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(script_dir, '..', 'src')
sys.path.insert(0, src_dir)

from tensorphysics.structural_dynamics.shaft_torsion import (
    UniformShaftAnalytical,
    build_uniform_shaft_model,
    NewmarkBetaSolver
)

def modal_supersposition_exact(shaft, T0, omega, t, n_modes=50):
    """
    Exact transient response via modal superposition.
    theta(z,t) = sum_n phi_n(z) q_n(t)
    phi_n(z) = sin(k_n z), k_n = (2n-1)pi/(2L)
    q_n(t) = (2/(rho J L)) * integral_0^L phi_n(z) dz * integral_0^t F(tau) sin(omega_n(t-tau)) dtau / omega_n
    For force at free end: Q_n(t) = phi_n(L) F(t) = sin(k_n L) T0 sin(omega t)
    M_n = rho J L / 2
    q_n'' + omega_n^2 q_n = Q_n(t) / M_n
    """
    L = shaft.L
    rho = shaft.rho
    J = shaft.J
    c = shaft.c
    
    # Natural frequencies
    omega_n = (2 * np.arange(1, n_modes + 1) - 1) * np.pi * c / (2 * L)
    
    # Mode shapes at free end (z=L)
    # phi_n(L) = sin(k_n L) = sin((2n-1)pi/2) = (-1)^(n-1)
    phi_n_L = np.array([(-1)**(n-1) for n in range(1, n_modes + 1)])
    
    # Modal mass
    M_n = rho * J * L / 2.0
    
    # Modal force amplitude
    # Q_n(t) = phi_n(L) T0 sin(omega t)
    # Modal equation: q_n'' + omega_n^2 q_n = phi_n(L) T0 sin(omega t) / M_n
    # Solution: q_n(t) = (phi_n(L) T0 / M_n) * (sin(omega t) - (omega/omega_n) sin(omega_n t)) / (omega_n^2 - omega^2)
    
    # Precompute coefficients
    coeff = phi_n_L * T0 / M_n
    denom = omega_n**2 - omega**2
    
    # Avoid division by zero (resonance)
    denom = np.where(np.abs(denom) < 1e-10, 1e-10, denom)
    
    # Compute response at each time step
    theta_exact = np.zeros_like(t)
    for i, ti in enumerate(t):
        # Modal response at time ti
        # q_n(ti) = coeff_n * (sin(omega ti) - (omega/omega_n) sin(omega_n ti)) / denom_n
        q_n = coeff * (np.sin(omega * ti) - (omega / omega_n) * np.sin(omega_n * ti)) / denom
        # Sum over modes
        # theta(L, ti) = sum_n phi_n(L) q_n(ti)
        theta_exact[i] = np.sum(phi_n_L * q_n)
    
    return theta_exact

def main():
    # Load case
    case_path = os.path.join(script_dir, 'case.json')
    with open(case_path, 'r') as f:
        case = json.load(f)
    
    params = case['params']
    G = params['G']
    J = params['J']
    L = params['L']
    T0 = params['T0']
    rho = params['rho']
    omega = params['omega']
    N = params.get('N', 20)
    t_end = params.get('t_end', 1.0)
    dt = params.get('dt', 0.0001)
    
    # Time array
    n_steps = int(t_end / dt)
    t = np.linspace(0, t_end, n_steps + 1)
    
    # Analytical shaft
    shaft = UniformShaftAnalytical(G=G, rho=rho, L=L, J=J)
    
    # Lumped model
    model = build_uniform_shaft_model(shaft, N, propeller_J=0.0, engine_J=0.0)
    M_full, K_full = model.build_matrices()
    
    # Convert M to 2D
    M_full = np.diag(M_full)
    
    # Remove fixed DOF (node 0)
    free_nodes = [i for i in range(model.n_nodes) if i not in model.fixed_nodes]
    M = M_full[np.ix_(free_nodes, free_nodes)]
    K = K_full[np.ix_(free_nodes, free_nodes)]
    C = np.zeros_like(M)  # No damping
    
    # Newmark solver
    solver = NewmarkBetaSolver(M, C, K)
    
    # Force vector: harmonic torque at free end (last node)
    n_dof = M.shape[0]
    
    F = np.zeros((n_steps + 1, n_dof))
    for i, ti in enumerate(t):
        F[i, -1] = T0 * np.sin(omega * ti)
    
    # Solve
    result = solver.solve(t, F)
    theta_num = result['x'][:, -1]  # Angle at free end
    t_num = result['t']
    
    # Exact solution (modal superposition)
    theta_exact = modal_supersposition_exact(shaft, T0, omega, t, n_modes=50)
    theta_exact_max = np.max(np.abs(theta_exact))
    
    # Calculate relative error
    theta_max_num = np.max(np.abs(theta_num))
    rel_error = abs(theta_max_num - theta_exact_max) / abs(theta_exact_max)
    
    # Output results
    results = {
        "theta_max_num": float(theta_max_num),
        "theta_max_exact": float(theta_exact_max),
        "rel_error": float(rel_error),
        "tolerance": case['tolerance']['rel_tol'],
        "verdict": "PASS" if rel_error < case['tolerance']['rel_tol'] else "FAIL"
    }
    
    # Save results
    results_path = os.path.join(script_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Generate plots
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(t_num, theta_num * 1e6, label='Newmark-beta (num)')
    ax.plot(t_num, theta_exact * 1e6, label='Exact (modal superposition)', linestyle='--')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel('Angle at free end [rad]')
    ax.set_title('TP-SHAFT-TORSION-NEWMARK: Transient Torsional Response')
    ax.legend()
    ax.grid(True)
    
    plot_path = os.path.join(script_dir, 'plot.png')
    plt.savefig(plot_path)
    plt.close()
    
    print(f"Results saved to {results_path}")
    print(f"Plot saved to {plot_path}")
    print(f"Verdict: {results['verdict']}")
    print(f"Rel Error: {rel_error}")
    
    return results

if __name__ == '__main__':
    main()
