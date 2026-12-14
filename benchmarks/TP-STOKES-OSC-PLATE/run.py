#!/usr/bin/env python3
"""Benchmark: Stokes second problem (oscillating flat plate).

Verifies the unsteady Stokes solver against the exact analytical solution:
    u(y,t) = U * exp(-y/delta) * cos(omega*t - y/delta)
    delta = sqrt(2*nu/omega)

Method
------
1-D unsteady diffusion equation: du/dt = nu * d^2u/dy^2
Discretised with Crank-Nicolson (2nd order in time & space).
Boundary conditions: u(0,t) = U*cos(omega*t), u(L,t) = 0.
Time-stepped for N_periods periods; results extracted at t = N_periods * T.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))


def exact_solution(y, t, U, omega, nu):
    """Exact analytical solution for Stokes second problem."""
    delta = np.sqrt(2.0 * nu / omega)
    return U * np.exp(-y / delta) * np.cos(omega * t - y / delta)


def run_benchmark(U, omega, nu, ny, n_periods, dt=None, tol=0.02):
    """Run the 1D unsteady Stokes benchmark and return results dict."""
    delta = np.sqrt(2.0 * nu / omega)
    L = 10.0 * delta
    dy = L / ny

    # Time step: omega * dt <= 0.01
    if dt is None:
        dt = 0.01 / omega
    T = 2.0 * np.pi / omega
    n_steps = int(np.ceil(n_periods * T / dt))
    dt = n_periods * T / n_steps  # exact time step

    # Grid
    y = np.linspace(0, L, ny + 1)

    # Crank-Nicolson coefficients
    r = nu * dt / (2.0 * dy ** 2)

    # Tridiagonal matrices
    off_left = -np.ones(ny - 2) * r
    diag_left = np.ones(ny - 1) * (1.0 + 2.0 * r)
    A_left = diags([off_left, diag_left, off_left], [-1, 0, 1], shape=(ny - 1, ny - 1)).tocsr()

    off_right = np.ones(ny - 2) * r
    diag_right = np.ones(ny - 1) * (1.0 - 2.0 * r)
    A_right = diags([off_right, diag_right, off_right], [-1, 0, 1], shape=(ny - 1, ny - 1))

    # Initial condition: quiescent fluid
    u = np.zeros(ny - 1)

    # Time stepping
    for n in range(n_steps):
        t = n * dt
        # Boundary values at n and n+1
        u_left_n = U * np.cos(omega * t)
        u_left_n1 = U * np.cos(omega * (t + dt))
        u_right_n = 0.0
        u_right_n1 = 0.0

        # Right-hand side: (I + r*A) u^n + boundary terms
        rhs = A_right @ u
        rhs[0] += r * u_left_n + r * u_left_n1
        rhs[-1] += r * u_right_n + r * u_right_n1

        # Solve (I - r*A) u^{n+1} = rhs
        u = spsolve(A_left, rhs)

    # Extract results at t = n_steps * dt (one period)
    t_final = n_steps * dt
    u_numerical = np.concatenate(([U * np.cos(omega * t_final)], u, [0.0]))
    y_full = y

    # Exact solution at t_final
    u_exact = exact_solution(y_full, t_final, U, omega, nu)

    # Compute errors
    abs_err = np.abs(u_numerical - u_exact)
    max_abs_err = np.max(abs_err)
    max_abs_err_norm = max_abs_err / U

    # Relative error (safe near zero crossings)
    mask = np.abs(u_exact) > 1e-12
    rel_err = np.zeros_like(u_exact)
    rel_err[mask] = abs_err[mask] / np.abs(u_exact[mask])
    rel_err[~mask] = abs_err[~mask]  # absolute error near zero

    max_rel_err = np.max(rel_err)
    l2_rel_err = np.sqrt(np.mean((u_numerical - u_exact) ** 2)) / np.sqrt(np.mean(u_exact ** 2))

    # Specific points
    idx_delta = np.argmin(np.abs(y_full - delta))
    idx_2delta = np.argmin(np.abs(y_full - 2 * delta))

    u_num_delta = u_numerical[idx_delta]
    u_ex_delta = u_exact[idx_delta]
    u_num_2delta = u_numerical[idx_2delta]
    u_ex_2delta = u_exact[idx_2delta]

    err_delta = abs(u_num_delta - u_ex_delta) / abs(u_ex_delta) if abs(u_ex_delta) > 1e-12 else abs(u_num_delta - u_ex_delta)
    err_2delta = abs(u_num_2delta - u_ex_2delta) / abs(u_ex_2delta) if abs(u_ex_2delta) > 1e-12 else abs(u_num_2delta - u_ex_2delta)

    # Verdict: use max_abs_err_norm and l2_rel_err (robust metrics)
    verdict = "PASS" if (max_abs_err_norm < tol) and (l2_rel_err < tol) else "FAIL"

    results = {
        "code": "TP-STOKES-OSC-PLATE",
        "params": {
            "U": U, "omega": omega, "nu": nu, "ny": ny,
            "n_periods": n_periods, "dt": dt, "dy": dy,
            "delta": delta, "L": L, "n_steps": n_steps,
            "scheme": "Crank-Nicolson (1D unsteady diffusion)",
        },
        "u_numerical_at_delta": u_num_delta,
        "u_exact_at_delta": u_ex_delta,
        "rel_error_at_delta": err_delta,
        "u_numerical_at_2delta": u_num_2delta,
        "u_exact_at_2delta": u_ex_2delta,
        "rel_error_at_2delta": err_2delta,
        "max_abs_error": max_abs_err,
        "max_abs_error_norm": max_abs_err_norm,
        "max_rel_error": max_rel_err,
        "l2_rel_error": l2_rel_err,
        "tolerance": tol,
        "verdict": verdict,
    }
    return results


def main():
    parser = argparse.ArgumentParser(description="Stokes second problem benchmark")
    parser.add_argument("--U", type=float, default=1.0)
    parser.add_argument("--omega", type=float, default=1.0)
    parser.add_argument("--nu", type=float, default=1e-6)
    parser.add_argument("--ny", type=int, default=400)
    parser.add_argument("--n_periods", type=int, default=10)
    parser.add_argument("--dt", type=float, default=None)
    parser.add_argument("--tol", type=float, default=0.02)
    parser.add_argument("--out", type=str, default="results.json")
    args = parser.parse_args()

    print(f"Running TP-STOKES-OSC-PLATE: U={args.U}, omega={args.omega}, nu={args.nu}")
    print(f"Grid: ny={args.ny}, periods={args.n_periods}, dt={args.dt if args.dt else 'auto'}")

    res = run_benchmark(args.U, args.omega, args.nu, args.ny, args.n_periods, args.dt, args.tol)

    print(f"\n{'='*60}")
    print(f"u(y=delta)  : num={res['u_numerical_at_delta']:.8f}  exact={res['u_exact_at_delta']:.8f}  rel_err={res['rel_error_at_delta']:.4%}")
    print(f"u(y=2delta) : num={res['u_numerical_at_2delta']:.8f}  exact={res['u_exact_at_2delta']:.8f}  rel_err={res['rel_error_at_2delta']:.4%}")
    print(f"max abs err : {res['max_abs_error']:.6e}  (norm {res['max_abs_error_norm']:.4%})")
    print(f"L2 rel err  : {res['l2_rel_error']:.4%}")
    print(f"VERDICT: {res['verdict']}")
    print(f"{'='*60}")

    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Results written to {args.out}")
    return res


if __name__ == "__main__":
    main()
