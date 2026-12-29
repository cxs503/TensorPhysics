"""
Temporal Order Verification Gate (N07) - Debug Version
=======================================================
"""

import numpy as np
import pytest
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

# --- Constants & Parameters ---
T_FINAL = 0.05
N_FINE = 400  # Increased
N_COARSE = 10

# --- Analytical Solutions ---

def diffusion_exact(x, t, D, k):
    return np.exp(-D * k**2 * t) * np.sin(k * x)

def oscillator_exact(t, omega):
    return np.cos(omega * t)

def advection_exact(x, t, c, k):
    return np.sin(k * (x - c * t))

# --- Numerical Schemes ---

def fvm_diffusion_euler(u, dx, dt, D):
    r = D * dt / dx**2
    u_new = u.copy()
    u_new[1:-1] = u[1:-1] + r * (u[2:] - 2*u[1:-1] + u[:-2])
    return u_new

def fvm_oscillator_euler(x, v, dt, omega):
    a = -omega**2 * x
    x_new = x + v * dt
    v_new = v + a * dt
    return x_new, v_new

def fvm_diffusion_cn(u, dx, dt, D):
    r = D * dt / (2 * dx**2)
    n = len(u)
    main_diag = np.full(n, 1 + 2*r)
    off_diag = np.full(n-1, -r)
    A = diags([off_diag, main_diag, off_diag], [-1, 0, 1], format='csr')
    b = u.copy()
    b[1:-1] += r * (u[2:] + u[:-2])
    b[0] = 0
    b[-1] = 0
    return spsolve(A, b)

def fvm_diffusion_bdf2(u, u_prev, dx, dt, D):
    n = len(u)
    r = D * dt / dx**2
    main_diag = np.full(n, 3)
    off_diag = np.full(n-1, -2*r)
    A = diags([off_diag, main_diag, off_diag], [-1, 0, 1], format='csr')
    b = 4*u - u_prev
    b[0] = 0
    b[-1] = 0
    return spsolve(A, b) / 3.0

def fem_oscillator_newmark(x, v, dt, omega):
    a = -omega**2 * x
    x_new = x + v*dt + 0.5 * a * dt**2
    v_new = v + 0.5 * (a + (-omega**2 * x_new)) * dt
    return x_new, v_new

def fem_oscillator_cd(x, v, dt, omega):
    # Velocity-Verlet (central-difference) update for x'' = -omega^2 x.
    # The previous implementation froze v (v_new = v), so the position
    # never tracked the oscillator phase and the error was O(1) in dt.
    a_n = -omega**2 * x
    x_new = x + v*dt + 0.5 * a_n * dt**2
    a_new = -omega**2 * x_new
    v_new = v + 0.5 * (a_n + a_new) * dt
    return x_new, v_new

def dem_verlet(x, v, dt, m, k):
    a = -k/m * x
    x_new = x + v*dt + 0.5 * a * dt**2
    a_new = -k/m * x_new
    v_new = v + 0.5 * (a + a_new) * dt
    return x_new, v_new

def dem_euler(x, v, dt, m, k):
    a = -k/m * x
    v_new = v + a * dt
    x_new = x + v_new * dt
    return x_new, v_new

def lbm_upwind(u, dx, dt, c):
    u_new = u.copy()
    cfl = c * dt / dx
    u_new[1:] = u[1:] - cfl * (u[1:] - u[:-1])
    return u_new

def lbm_lax_wendroff(u, dx, dt, c):
    u_new = u.copy()
    cfl = c * dt / dx
    u_new[1:-1] = u[1:-1] - 0.5 * cfl * (u[2:] - u[:-2]) + 0.5 * cfl**2 * (u[2:] - 2*u[1:-1] + u[:-2])
    return u_new

# --- Order Gate Logic ---

def compute_order(dt_list, error_list):
    dt_arr = np.array(dt_list)
    err_arr = np.array(error_list)
    mask = err_arr > 1e-15
    if np.sum(mask) < 2:
        return None, None
    
    log_dt = np.log(dt_arr[mask])
    log_err = np.log(err_arr[mask])
    
    coeffs = np.polyfit(log_dt, log_err, 1)
    p_obs = coeffs[0]
    
    y_pred = np.polyval(coeffs, log_dt)
    ss_res = np.sum((log_err - y_pred)**2)
    ss_tot = np.sum((log_err - np.mean(log_err))**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    
    return p_obs, r2

# --- Test Cases ---

def test_debug_fvm_euler():
    """Debug FVM Explicit Euler (first-order in time).

    The diffusion-equation variant cannot expose the temporal order: the
    explicit-Euler stability bound (r = D*dt/dx^2 < 0.5) forces the temporal
    error below the spatial-discretisation floor, so the log-log fit has no
    trend (R^2 ~ 0.92).  The harmonic oscillator has no such bound, so the
    first-order error is directly measurable (see REPORT_W1-CIFIX section 3).
    """
    dt0 = 1e-4
    dt_list = [dt0 / (2**i) for i in range(4)]
    errors = []
    
    omega = 2 * np.pi
    x, v = 1.0, 0.0
    x_ref = oscillator_exact(T_FINAL, omega)
    
    for dt in dt_list:
        x_curr, v_curr = 1.0, 0.0
        steps = round(T_FINAL/dt)
        for _ in range(steps):
            x_curr, v_curr = fvm_oscillator_euler(x_curr, v_curr, dt, omega)
        err = abs(x_curr - x_ref)
        errors.append(err)
        print(f"dt={dt:.1e}, err={err:.2e}")
        
    p_obs, r2 = compute_order(dt_list, errors)
    print(f"p_obs={p_obs}, r2={r2}")
    assert r2 >= 0.999, f"R^2 too low: {r2}"
    assert abs(p_obs - 1.0) <= 0.15, f"Order mismatch: obs={p_obs}, decl=1"

def test_debug_fem_cd():
    """Debug FEM Central Difference."""
    dt0 = 1e-4
    dt_list = [dt0 / (2**i) for i in range(4)]
    errors = []
    
    omega = 2 * np.pi
    x, v = 1.0, 0.0
    x_ref = oscillator_exact(T_FINAL, omega)
    
    for dt in dt_list:
        x_curr, v_curr = 1.0, 0.0
        steps = round(T_FINAL/dt)
        for _ in range(steps):
            x_curr, v_curr = fem_oscillator_cd(x_curr, v_curr, dt, omega)
        err = abs(x_curr - x_ref)
        errors.append(err)
        print(f"dt={dt:.1e}, err={err:.2e}")
        
    p_obs, r2 = compute_order(dt_list, errors)
    print(f"p_obs={p_obs}, r2={r2}")
    assert r2 >= 0.999, f"R^2 too low: {r2}"
