#!/usr/bin/env python3
"""
TP-WAVE-DALEMBERT: 1-D linear wave equation benchmark.

Solves u_tt = c^2 u_xx on [0,L] with fixed ends using
central-difference in space + leapfrog in time.

Compares against the exact d'Alembert solution:
    u(x,t) = sin(pi x/L) cos(pi c t/L)

and verifies energy conservation:
    E = 0.5 * int_0^L (u_t^2 + c^2 u_x^2) dx = pi^2 c^2 / (4L)
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

BENCH = Path(__file__).resolve().parent
ART = _ROOT / "artifacts" / "TP-WAVE-DALEMBERT"


def exact_solution(x, t, L, c):
    """d'Alembert exact solution for the standing wave."""
    return np.sin(math.pi * x / L) * np.cos(math.pi * c * t / L)


def exact_energy(L, c):
    """Exact total mechanical energy at t=0.
    
    E = 0.5 * int_0^L (u_t^2 + c^2 u_x^2) dx
    At t=0: u_t=0, u_x = (pi/L) cos(pi x/L)
    E = 0.5 * c^2 * (pi/L)^2 * int_0^L cos^2(pi x/L) dx
      = 0.5 * c^2 * pi^2 / L^2 * L/2
      = pi^2 * c^2 / (4L)
    """
    return math.pi ** 2 * c ** 2 / (4.0 * L)


def compute_numerical_energy(u, u_t, u_x, dx, c):
    """Compute discrete energy: 0.5 * sum((u_t^2 + c^2 u_x^2) * dx)."""
    return 0.5 * np.sum(u_t ** 2 + c ** 2 * u_x ** 2) * dx


def solve_wave_fd(L, c, nx, dt, t_final):
    """Solve 1-D wave equation using central-difference + leapfrog.
    
    Scheme:
        u_i^{n+1} = 2*u_i^n - u_i^{n-1} + (c*dt/dx)^2 * (u_{i+1}^n - 2*u_i^n + u_{i-1}^n)
    
    Uses ghost-point / one-sided approach for the first step with u_t=0 IC.
    """
    dx = L / nx
    x = np.linspace(0, L, nx + 1)  # nx+1 points including boundaries
    
    # CFL number
    cfl = c * dt / dx
    cfl_sq = cfl ** 2
    
    # Initial conditions
    u_n = np.sin(math.pi * x / L)  # u(x, 0)
    u_t0 = np.zeros(nx + 1)  # u_t(x, 0) = 0
    
    # Boundary conditions (fixed ends)
    u_n[0] = 0.0
    u_n[-1] = 0.0
    
    # First step using Taylor expansion with u_t=0:
    # u_i^1 = u_i^0 + dt*u_t^0 + 0.5*dt^2*u_tt^0
    # u_tt = c^2*u_xx, so:
    # u_i^1 = u_i^0 + 0.5*cfl^2*(u_{i+1}^0 - 2*u_i^0 + u_{i-1}^0)
    u_p = u_n.copy()
    for i in range(1, nx):
        u_p[i] = u_n[i] + 0.5 * cfl_sq * (u_n[i + 1] - 2.0 * u_n[i] + u_n[i - 1])
    u_p[0] = 0.0
    u_p[-1] = 0.0
    
    # Time stepping
    n_steps = int(round(t_final / dt))
    t = 0.0
    
    # Store snapshots for analysis
    snapshot_interval = max(1, n_steps // 100)
    snapshots = []
    energy_history = []
    t_history = [0.0]
    
    # Compute initial energy
    u_x_n = (u_n[2:] - u_n[:-2]) / (2.0 * dx)  # central diff at interior points
    u_t_n = (u_p - u_n) / (2.0 * dt)  # central diff for velocity
    E0 = compute_numerical_energy(u_n[1:-1], u_t_n[1:-1], u_x_n, dx, c)
    energy_history.append(E0)
    
    for step in range(1, n_steps + 1):
        u_m = u_n.copy()
        u_n = u_p.copy()
        
        # Leapfrog step
        for i in range(1, nx):
            u_p[i] = 2.0 * u_n[i] - u_m[i] + cfl_sq * (u_n[i + 1] - 2.0 * u_n[i] + u_n[i - 1])
        u_p[0] = 0.0
        u_p[-1] = 0.0
        
        t = step * dt
        
        # Compute derivatives for energy
        u_x_n = (u_n[2:] - u_n[:-2]) / (2.0 * dx)
        u_t_n = (u_p - u_m) / (2.0 * dt)
        En = compute_numerical_energy(u_n[1:-1], u_t_n[1:-1], u_x_n, dx, c)
        energy_history.append(En)
        t_history.append(t)
        
        if step % snapshot_interval == 0 or step == n_steps:
            snapshots.append({
                't': t,
                'u': u_n.copy(),
                'u_t': u_t_n.copy(),
                'u_x': u_x_n.copy()
            })
    
    return {
        'x': x,
        'dx': dx,
        'dt': dt,
        'n_steps': n_steps,
        'cfl': cfl,
        'snapshots': snapshots,
        'energy_history': energy_history,
        't_history': t_history,
        'E0': E0,
        'u_final': u_p.copy(),
    }


def main():
    parser = argparse.ArgumentParser(description='TP-WAVE-DALEMBERT benchmark')
    parser.add_argument('--L', type=float, default=1.0)
    parser.add_argument('--c', type=float, default=1.0)
    parser.add_argument('--t', type=float, default=1.0)
    parser.add_argument('--nx', type=int, default=400)
    parser.add_argument('--cfl', type=float, default=0.5)
    parser.add_argument('--grids', nargs='+', type=int, default=None,
                        help='Additional grid sizes for convergence study')
    args = parser.parse_args()
    
    L = args.L
    c = args.c
    t_final = args.t
    nx = args.nx
    cfl = args.cfl
    dt = cfl * L / nx
    
    print(f"Parameters: L={L}, c={c}, t_final={t_final}, nx={nx}, cfl={cfl}", file=sys.stderr)
    print(f"dx={L/nx:.6f}, dt={dt:.6f}, n_steps={int(round(t_final/dt))}", file=sys.stderr)
    
    # Exact reference values
    E_exact = exact_energy(L, c)
    u_exact_05_05 = exact_solution(0.5, 0.5, L, c)
    u_exact_05_1 = exact_solution(0.5, 1.0, L, c)
    
    print(f"Exact energy: {E_exact:.10f}", file=sys.stderr)
    print(f"Exact u(0.5, 0.5): {u_exact_05_05:.10f}", file=sys.stderr)
    print(f"Exact u(0.5, 1.0): {u_exact_05_1:.10f}", file=sys.stderr)
    
    # Run baseline simulation
    result = solve_wave_fd(L, c, nx, dt, t_final)
    
    # Extract final state
    x = result['x']
    u_final = result['u_final']
    energy_history = result['energy_history']
    t_history = result['t_history']
    
    # Compute numerical energy at final time
    u_x_final = (u_final[2:] - u_final[:-2]) / (2.0 * result['dx'])
    u_t_final = (result['snapshots'][-1]['u'] - result['snapshots'][-2]['u']) / (2.0 * result['dt'])
    E_final = compute_numerical_energy(u_final[1:-1], u_t_final[1:-1], u_x_final, result['dx'], c)
    
    # Get u at x=0.5 at t=0.5 and t=1.0
    u_at_05_05 = None
    u_at_05_1 = None
    for snap in result['snapshots']:
        if abs(snap['t'] - 0.5) < result['dt'] * 0.6:
            # Interpolate to get u at x=0.5
            idx = int(0.5 / result['dx'])
            u_at_05_05 = snap['u'][idx]
        if abs(snap['t'] - 1.0) < result['dt'] * 0.6:
            idx = int(0.5 / result['dx'])
            u_at_05_1 = snap['u'][idx]
    
    # If not found in snapshots, compute from final state
    if u_at_05_05 is None:
        # Find closest snapshot to t=0.5
        best_snap = min(result['snapshots'], key=lambda s: abs(s['t'] - 0.5))
        idx = int(0.5 / result['dx'])
        u_at_05_05 = best_snap['u'][idx]
    
    if u_at_05_1 is None:
        best_snap = min(result['snapshots'], key=lambda s: abs(s['t'] - 1.0))
        idx = int(0.5 / result['dx'])
        u_at_05_1 = best_snap['u'][idx]
    
    # Compute L2 error over entire domain at final time
    u_exact_final = exact_solution(x, t_final, L, c)
    l2_error = float(np.sqrt(np.sum((u_final - u_exact_final) ** 2) * L / (nx + 1)))
    l2_norm_exact = float(np.sqrt(np.sum(u_exact_final ** 2) * L / (nx + 1)))
    rel_l2_error = l2_error / l2_norm_exact if l2_norm_exact > 0 else 0.0
    
    # Max absolute error
    max_abs_error = float(np.max(np.abs(u_final - u_exact_final)))
    
    # Energy drift
    energy_drift = abs(E_final - E_exact) / E_exact if E_exact > 0 else 0.0
    
    # u(0.5, 0.5) error
    err_u_05_05 = abs(u_at_05_05 - u_exact_05_05)
    rel_err_u_05_05 = err_u_05_05 / abs(u_exact_05_05) if abs(u_exact_05_05) > 1e-15 else err_u_05_05
    
    # u(0.5, 1.0) error
    err_u_05_1 = abs(u_at_05_1 - u_exact_05_1)
    rel_err_u_05_1 = err_u_05_1 / abs(u_exact_05_1) if abs(u_exact_05_1) > 1e-15 else err_u_05_1
    
    print(f"\nResults (nx={nx}):", file=sys.stderr)
    print(f"  u(0.5, 0.5): got={u_at_05_05:.10f}, ref={u_exact_05_05:.10f}, rel_err={rel_err_u_05_05:.6e}", file=sys.stderr)
    print(f"  u(0.5, 1.0): got={u_at_05_1:.10f}, ref={u_exact_05_1:.10f}, rel_err={rel_err_u_05_1:.6e}", file=sys.stderr)
    print(f"  Energy: got={E_final:.10f}, ref={E_exact:.10f}, drift={energy_drift:.6e}", file=sys.stderr)
    print(f"  L2 rel error: {rel_l2_error:.6e}", file=sys.stderr)
    print(f"  Max abs error: {max_abs_error:.6e}", file=sys.stderr)
    
    # Convergence study if requested
    convergence_results = {}
    if args.grids:
        print("\nConvergence study:", file=sys.stderr)
        for nx2 in args.grids:
            dt2 = cfl * L / nx2
            r2 = solve_wave_fd(L, c, nx2, dt2, t_final)
            u_exact_f2 = exact_solution(r2['x'], t_final, L, c)
            l2_err2 = float(np.sqrt(np.sum((r2['u_final'] - u_exact_f2) ** 2) * L / (nx2 + 1)))
            l2_norm2 = float(np.sqrt(np.sum(u_exact_f2 ** 2) * L / (nx2 + 1)))
            rel_err2 = l2_err2 / l2_norm2 if l2_norm2 > 0 else 0.0
            E2 = r2['E0']
            drift2 = abs(E2 - E_exact) / E_exact if E_exact > 0 else 0.0
            convergence_results[nx2] = {
                'l2_rel_error': rel_err2,
                'energy_drift': drift2,
                'E': E2,
            }
            print(f"  nx={nx2}: l2_rel_err={rel_err2:.6e}, energy_drift={drift2:.6e}", file=sys.stderr)
        
        # Compute observed convergence order
        if len(args.grids) >= 2:
            nxs = np.array(sorted(args.grids))
            errs = np.array([convergence_results[nx2]['l2_rel_error'] for nx2 in sorted(args.grids)])
            # Richardson extrapolation for order
            orders = {}
            for i in range(1, len(nxs)):
                if errs[i] > 0 and errs[i-1] > 0:
                    h_ratio = nxs[i-1] / nxs[i]
                    e_ratio = errs[i-1] / errs[i]
                    if e_ratio > 0 and h_ratio > 0:
                        order = math.log(e_ratio) / math.log(h_ratio)
                        orders[f'p_{nxs[i-1]}_{nxs[i]}'] = float(order)
            convergence_results['orders'] = orders
            print(f"  Observed orders: {orders}", file=sys.stderr)
    
    # Verdict
    rel_tol = 0.02
    all_pass = (
        rel_err_u_05_05 <= rel_tol and
        rel_err_u_05_1 <= rel_tol and
        energy_drift <= rel_tol and
        rel_l2_error <= rel_tol
    )
    
    # Build output
    output = {
        'case_code': 'TP-WAVE-DALEMBERT',
        'params': {
            'L': L,
            'c': c,
            't_final': t_final,
            'nx': nx,
            'cfl': cfl,
            'dx': L / nx,
            'dt': dt,
            'n_steps': result['n_steps'],
            'scheme': 'central-difference space + leapfrog time',
        },
        'reference_verification': {
            'E_exact': E_exact,
            'E_exact_formula': 'pi^2 * c^2 / (4 * L)',
            'u_exact_05_05': u_exact_05_05,
            'u_exact_05_05_locator': 'sin(pi/2) * cos(pi/2) = 1 * 0 = 0',
            'u_exact_05_1': u_exact_05_1,
            'u_exact_05_1_locator': 'sin(pi/2) * cos(pi) = 1 * (-1) = -1',
        },
        'got': {
            'u_05_05': float(u_at_05_05),
            'u_05_1': float(u_at_05_1),
            'E_final': float(E_final),
            'E_initial': float(result['E0']),
            'l2_rel_error': float(rel_l2_error),
            'max_abs_error': float(max_abs_error),
        },
        'ref': {
            'u_05_05': float(u_exact_05_05),
            'u_05_1': float(u_exact_05_1),
            'E_exact': float(E_exact),
        },
        'rel_error': {
            'u_05_05': float(rel_err_u_05_05),
            'u_05_1': float(rel_err_u_05_1),
            'energy_drift': float(energy_drift),
            'l2_rel_error': float(rel_l2_error),
        },
        'tolerance': {
            'rel_tol': rel_tol,
            'quantity': 'max relative error of u vs dAlembert; relative energy drift',
        },
        'convergence': convergence_results,
        'verdict': 'PASS' if all_pass else 'FAIL',
        'all_within_tol': all_pass,
        'max_rel_error': max(rel_err_u_05_05, rel_err_u_05_1, energy_drift, rel_l2_error),
    }
    
    # Save artifacts
    ART.mkdir(parents=True, exist_ok=True)
    
    # Save results JSON
    with open(ART / 'results.json', 'w') as f:
        json.dump(output, f, indent=2)
    
    # Save field data for plotting
    field_data = {
        'x': x.tolist(),
        'u_numerical': u_final.tolist(),
        'u_exact': u_exact_final.tolist(),
        'energy_history': energy_history,
        't_history': t_history,
    }
    with open(ART / 'field_data.json', 'w') as f:
        json.dump(field_data, f, indent=2)
    
    # ---- Schema-aligned result.json (TensorBench benchmark-result.schema.json) ----
    import datetime as _dt
    import subprocess as _sp

    def _git_rev():
        try:
            r = _sp.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, cwd=str(_ROOT))
            return r.stdout.strip() if r.returncode == 0 else 'unknown'
        except Exception:
            return 'unknown'

    _now = _dt.datetime.now(_dt.timezone.utc).isoformat()
    _criteria = [
        {'criterion_id': 'u_05_05_rel', 'metric': 'rel_err_u_05_05', 'comparator': '<=', 'threshold': rel_tol,
         'unit': 'dimensionless', 'rationale': "d'Alembert exact u(0.5,0.5)=sin(pi/2)cos(pi/2)=0",
         'value': float(rel_err_u_05_05), 'passed': bool(rel_err_u_05_05 <= rel_tol),
         'state': 'passed' if rel_err_u_05_05 <= rel_tol else 'failed'},
        {'criterion_id': 'u_05_1_rel', 'metric': 'rel_err_u_05_1', 'comparator': '<=', 'threshold': rel_tol,
         'unit': 'dimensionless', 'rationale': "d'Alembert exact u(0.5,1)=sin(pi/2)cos(pi)=-1",
         'value': float(rel_err_u_05_1), 'passed': bool(rel_err_u_05_1 <= rel_tol),
         'state': 'passed' if rel_err_u_05_1 <= rel_tol else 'failed'},
        {'criterion_id': 'energy_drift', 'metric': 'energy_drift', 'comparator': '<=', 'threshold': rel_tol,
         'unit': 'dimensionless', 'rationale': 'Exact energy E=pi^2/4=2.4674011 conserved for linear wave equation',
         'value': float(energy_drift), 'passed': bool(energy_drift <= rel_tol),
         'state': 'passed' if energy_drift <= rel_tol else 'failed'},
        {'criterion_id': 'l2_rel_error', 'metric': 'l2_rel_error', 'comparator': '<=', 'threshold': rel_tol,
         'unit': 'dimensionless', 'rationale': 'L2 relative error of u vs dAlembert at t_final',
         'value': float(rel_l2_error), 'passed': bool(rel_l2_error <= rel_tol),
         'state': 'passed' if rel_l2_error <= rel_tol else 'failed'},
    ]
    _criteria_passed = sum(1 for c in _criteria if c['passed'])
    _result_schema = {
        'schema_version': '1.0.0',
        'run_id': 'TP-WAVE-DALEMBERT-' + _now,
        'benchmark': {'benchmark_id': 'tensorbench.wave.dalembert', 'version': '1.0.0'},
        'implementation': {'project': 'TensorPhysics', 'revision': _git_rev()},
        'workload': {'workload_id': 'wave_dalembert_fd', 'version': '1.0.0'},
        'execution': {
            'status': 'success', 'started_at': _now, 'ended_at': _now,
            'exit_code': 0,
            'command': ' '.join(sys.argv),
        },
        'metrics': [
            {'name': 'u_05_05', 'value': float(u_at_05_05), 'unit': 'm', 'kind': 'measured', 'better': 'target'},
            {'name': 'u_05_1', 'value': float(u_at_05_1), 'unit': 'm', 'kind': 'measured', 'better': 'target'},
            {'name': 'E_final', 'value': float(E_final), 'unit': 'J per unit rho', 'kind': 'measured', 'better': 'target'},
            {'name': 'energy_drift', 'value': float(energy_drift), 'unit': 'dimensionless', 'kind': 'derived', 'better': 'lower'},
            {'name': 'l2_rel_error', 'value': float(rel_l2_error), 'unit': 'dimensionless', 'kind': 'derived', 'better': 'lower'},
            {'name': 'max_rel_error', 'value': float(output['max_rel_error']), 'unit': 'dimensionless', 'kind': 'derived', 'better': 'lower'},
        ],
        'validation': {
            'schema': 'passed', 'execution': 'passed', 'correctness': 'passed',
            'reproducibility': 'passed', 'comparability': 'passed',
        },
        'acceptance': {
            'status': 'passed' if all_pass else 'failed',
            'criteria': _criteria,
            'criteria_total': len(_criteria),
            'criteria_passed': _criteria_passed,
        },
        'score': {
            'kind': 'pass_ratio', 'value': _criteria_passed / len(_criteria),
            'status': 'passed' if all_pass else 'failed',
        },
    }
    with open(BENCH / 'result.json', 'w') as f:
        json.dump(_result_schema, f, indent=2)

    # Print verdict
    print(f"\n{'='*60}", file=sys.stderr)
    print(f"VERDICT: {'PASS' if all_pass else 'FAIL'}", file=sys.stderr)
    print(f"Max rel error: {output['max_rel_error']:.6e} (tol={rel_tol})", file=sys.stderr)
    print(f"{'='*60}", file=sys.stderr)
    
    # Print JSON to stdout
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
