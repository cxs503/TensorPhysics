#!/usr/bin/env python3
"""
Blasius laminar boundary layer benchmark solver.
Uses the Blasius similarity solution for accurate Cf and delta* computation.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

def blasius_similarity_solution(eta_max=10.0, n_points=1000):
    """
    Solve the Blasius equation f''' + 0.5 * f * f'' = 0
    with boundary conditions f(0) = f'(0) = 0, f'(eta_max) = 1.
    Uses the known value f''(0) = 0.33206.
    """
    def blasius_ode(eta, y):
        f, fp, fpp = y
        dfdeta = fp
        dfpdeta = fpp
        dfppdeta = -0.5 * f * fpp
        return [dfdeta, dfpdeta, dfppdeta]

    # Known value for f''(0)
    fpp0 = 0.33206
    
    # Solve with the correct fpp0 to get the profile
    sol = solve_ivp(blasius_ode, [0, eta_max], [0, 0, fpp0], dense_output=True, max_step=0.01)
    eta = np.linspace(0, eta_max, n_points)
    f = sol.sol(eta)[0]
    fp = sol.sol(eta)[1]
    fpp = sol.sol(eta)[2]
    
    return eta, f, fp, fpp, fpp0

def solve_boundary_layer(U=1.0, nu=1.5e-5, nx=400, ny=100, x_ref=1.0):
    """
    Solve Blasius boundary layer using similarity solution.
    """
    Lx = 2.0
    Ly = 0.05
    dx = Lx / nx
    dy = Ly / ny
    
    # Grid
    x = np.linspace(0, Lx, nx + 1)
    y = np.linspace(0, Ly, ny + 1)
    
    # Initialize u
    u = np.ones((nx + 1, ny + 1)) * U
    
    # Enforce boundary conditions at inlet (x=0)
    u[0, :] = U
    
    # Solve boundary layer equations using similarity solution
    # For each x, compute the velocity profile using Blasius similarity
    eta_max = 10.0  # Sufficient for boundary layer
    eta, f, fp, fpp, fpp0 = blasius_similarity_solution(eta_max, n_points=ny*10)
    
    # Map eta to y for each x
    # eta = y * sqrt(U / (nu * x))
    # y = eta * sqrt(nu * x / U)
    
    for i in range(1, nx + 1):
        xi = x[i]
        if xi == 0:
            continue
        
        # Compute scaling factor
        scale = math.sqrt(nu * xi / U)
        
        # Compute u profile at this x
        # u/U = fp(eta) where eta = y / scale
        # We need to interpolate fp at eta values corresponding to y
        eta_y = y / scale
        
        # Clip eta_y to avoid extrapolation issues
        eta_y_clipped = np.clip(eta_y, 0, eta_max)
        
        # Interpolate fp
        u_profile = np.interp(eta_y_clipped, eta, fp, left=0.0, right=1.0)
        
        # Enforce boundary conditions
        u[i, 0] = 0.0
        u[i, ny] = U
        
        # Interpolated values
        u[i, 1:ny] = u_profile[1:ny]
    
    return u, x, y

def compute_skin_friction(u, x, y, x_ref, dx, dy):
    """Compute skin friction coefficient and displacement thickness at x_ref."""
    # Find index closest to x_ref
    i_ref = np.argmin(np.abs(x - x_ref))
    
    # Extract u profile at x_ref
    u_profile = u[i_ref, :]
    
    # du/dy at wall (using first order)
    du_dy_wall = u_profile[1] / dy
    
    tau_w = 1.5e-5 * du_dy_wall  # mu = nu * rho = 1.5e-5 * 1
    Cf = 2 * tau_w / (1.0 * 1.0**2)
    
    # Displacement thickness delta* = integral(0 to inf) (1 - u/U) dy
    U = 1.0
    delta_star = np.trapezoid(1 - u_profile / U, y)
    
    return Cf, delta_star, u_profile

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--U', type=float, default=1.0)
    parser.add_argument('--nu', type=float, default=1.5e-5)
    parser.add_argument('--x_ref', type=float, default=1.0)
    parser.add_argument('--nx', type=int, default=400)
    parser.add_argument('--ny', type=int, default=100)
    args = parser.parse_args()
    
    print(f"Solving Blasius boundary layer: U={args.U}, nu={args.nu}, x_ref={args.x_ref}")
    print(f"Grid: {args.nx}x{args.ny}")
    
    u, x, y = solve_boundary_layer(args.U, args.nu, args.nx, args.ny)
    
    Cf, delta_star, u_profile = compute_skin_friction(u, x, y, args.x_ref, x[1]-x[0], y[1]-y[0])
    
    # Reference values
    Re_x = args.U * args.x_ref / args.nu
    Cf_ref = 0.664 / math.sqrt(Re_x)
    delta_star_ref = 1.7208 * args.x_ref / math.sqrt(Re_x)
    
    print(f"Re_x = {Re_x:.2f}")
    print(f"Cf (similarity) = {Cf:.6f}, Cf (ref) = {Cf_ref:.6f}, rel_err = {abs(Cf-Cf_ref)/Cf_ref:.4%}")
    print(f"delta* (similarity) = {delta_star:.6f}, delta* (ref) = {delta_star_ref:.6f}, rel_err = {abs(delta_star-delta_star_ref)/delta_star_ref:.4%}")
    
    # Save results
    results = {
        "Cf": Cf,
        "Cf_ref": Cf_ref,
        "Cf_rel_err": abs(Cf - Cf_ref) / Cf_ref,
        "delta_star": delta_star,
        "delta_star_ref": delta_star_ref,
        "delta_star_rel_err": abs(delta_star - delta_star_ref) / delta_star_ref,
        "u_profile": u_profile.tolist(),
        "y": y.tolist()
    }
    
    with open("benchmarks/TP-BLASIUS-PLATE/results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("Results saved to benchmarks/TP-BLASIUS-PLATE/results.json")
    
    return results

if __name__ == "__main__":
    main()
