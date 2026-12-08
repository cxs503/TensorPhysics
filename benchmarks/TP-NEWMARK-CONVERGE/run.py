#!/usr/bin/env python3
"""
TP-NEWMARK-CONVERGE: Newmark-beta convergence for linear undamped SDOF harmonic response.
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

from tensorphysics.ice_vibration.integrators import newmark_linear

BENCH = Path(__file__).resolve().parent
ART = _ROOT / "artifacts" / "TP-NEWMARK-CONVERGE"

def exact_response(t, m, k, F0, omega, omega_n, r):
    """Exact undamped SDOF harmonic response from rest."""
    if abs(r - 1.0) < 1e-9:
        return F0 / (2.0 * m * omega_n**2) * np.sin(omega_n * t) \
             - F0 / (2.0 * m * omega_n) * t * np.cos(omega_n * t)
    return (F0 / k) / (1.0 - r**2) * (np.sin(omega * t) - r * np.sin(omega_n * t))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--m', type=float, default=1.0)
    parser.add_argument('--k', type=float, default=157.9136704174077)
    parser.add_argument('--c', type=float, default=0.0)
    parser.add_argument('--F', type=float, default=1.0)
    parser.add_argument('--f', type=float, default=1.0)
    parser.add_argument('--dt_values', nargs='+', type=float, default=[0.1, 0.05, 0.025, 0.0125, 0.00625])
    parser.add_argument('--T', type=float, default=10.0)
    args = parser.parse_args()
    
    omega = 2 * math.pi * args.f
    omega_n = math.sqrt(args.k / args.m)
    r = omega / omega_n
    
    print(f"Parameters: m={args.m}, k={args.k}, c={args.c}, F0={args.F}, f={args.f}, T={args.T}", file=sys.stderr)
    print(f"omega_n={omega_n:.6f}, omega={omega:.6f}, r={r:.6f}", file=sys.stderr)
    
    # Calculate exact peak displacement
    t_exact = np.linspace(0.0, args.T, 1000001)
    x_exact = exact_response(t_exact, args.m, args.k, args.F, omega, omega_n, r)
    peak_exact = float(np.max(np.abs(x_exact)))
    t_peak = float(t_exact[int(np.argmax(np.abs(x_exact)))])
    
    print(f"Exact peak displacement: {peak_exact:.10f} m at t={t_peak:.6f} s", file=sys.stderr)
    
    forcing = lambda t: args.F * math.sin(omega * t)
    
    results = []
    errors = []
    
    for dt in args.dt_values:
        res = newmark_linear(
            mass=args.m, damping=args.c, stiffness=args.k, force=forcing,
            duration_s=args.T, dt_s=dt,
        )
        t_num = res.time_s
        x_num = res.displacement
        
        x_exact_at_t = exact_response(t_num, args.m, args.k, args.F, omega, omega_n, r)
        linf_error = float(np.max(np.abs(x_num - x_exact_at_t)))
        peak = float(np.max(np.abs(x_num)))
        
        x_exact_T = float(exact_response(np.array([args.T]), args.m, args.k, args.F, omega, omega_n, r)[0])
        final_err = abs(float(x_num[-1]) - x_exact_T)
        
        results.append({
            'dt': dt,
            'n_steps': len(res),
            'peak_displacement': peak,
            'peak_error': abs(peak - peak_exact),
            'linf_error': linf_error,
            'final_displacement': float(x_num[-1]),
            'final_error': final_err
        })
        
        errors.append(linf_error)
        
        print(f"dt={dt:.5f}: peak={peak:.10f}, peak_err={abs(peak - peak_exact):.10f}, linf_err={linf_error:.10f}", file=sys.stderr)
    
    # Calculate convergence order
    dts = np.array([d['dt'] for d in results])
    linf_errs = np.array([d['linf_error'] for d in results])
    
    orders = {}
    for label, sl in (("all", slice(None)), ("last3", slice(-3, None)), ("last2", slice(-2, None))):
        if len(dts[sl]) >= 2 and np.all(linf_errs[sl] > 0):
            p, _ = np.polyfit(np.log(dts[sl]), np.log(linf_errs[sl]), 1)
            orders[f'linf_{label}'] = float(p)
    
    order_got = orders.get('linf_last2', orders['linf_all'])
    
    print(f"Convergence order (all): {orders.get('linf_all', 0):.6f}", file=sys.stderr)
    print(f"Convergence order (last 2): {orders.get('linf_last2', 0):.6f}", file=sys.stderr)
    
    # Output results
    output = {
        'case_code': 'TP-NEWMARK-CONVERGE',
        'params': {
            'm': args.m,
            'k': args.k,
            'c': args.c,
            'F0': args.F,
            'f': args.f,
            'T': args.T,
            'omega_n': omega_n,
            'omega': omega,
            'r': r,
            'is_resonance': abs(r - 1.0) < 1e-10
        },
        'reference_verification': {
            'omega_n': omega_n,
            'omega': omega,
            'r': r,
            'is_resonance': abs(r - 1.0) < 1e-10,
            'peak_exact': peak_exact,
            't_peak': t_peak,
            'ref_peak_design': 1.3333333333333333,
            'discrepancy': {
                'quantity': 'peak_displacement_exact_m',
                'design_value': 1.3333333333333333,
                'verified_value': peak_exact,
                'reason': f"design ref peak=1.3333 is the dynamic amplification factor, not the peak displacement. For r={r:.6f}, peak displacement is {peak_exact:.10f} m."
            }
        },
        'per_dt': results,
        'convergence_orders': orders,
        'got': {
            'peak_displacement_exact_m': results[-1]['peak_displacement'],
            'convergence_order': order_got
        },
        'ref': {
            'peak_displacement_exact_m': peak_exact,
            'convergence_order': 2.0
        },
        'rel_error': {
            'peak_displacement_exact_m': abs(results[-1]['peak_displacement'] - peak_exact) / peak_exact,
            'convergence_order': abs(order_got - 2.0) / 2.0
        },
        'tolerance': {
            'rel_tol': 0.1,
            'quantity': 'convergence_order'
        },
        'verdict': 'PASS' if (abs(order_got - 2.0) / 2.0 < 0.1) and (abs(results[-1]['peak_displacement'] - peak_exact) / peak_exact < 0.1) else 'FAIL',
        'all_within_tol': (abs(order_got - 2.0) / 2.0 < 0.1) and (abs(results[-1]['peak_displacement'] - peak_exact) / peak_exact < 0.1),
        'max_rel_error': max(abs(results[-1]['peak_displacement'] - peak_exact) / peak_exact, abs(order_got - 2.0) / 2.0)
    }
    
    print(json.dumps(output, indent=2))

if __name__ == '__main__':
    main()
