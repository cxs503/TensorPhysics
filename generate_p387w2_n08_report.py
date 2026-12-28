"""Generate verification report for ice thermal stress and cracking module.

Creates paper-quality figures and comprehensive verification report.
"""

import sys
sys.path.insert(0, 'src')

import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import base64
from io import BytesIO

from tensorphysics.ice_thermal_stress import (
    IceThermalConduction,
    transient_temperature_profile,
    ThermalStressSolver,
    CrackInitiationSolver,
    crack_initiation_time,
    critical_temperature_difference,
    crack_spacing_scaling,
    FSDInterface,
    thermal_fsd_parameters,
)
from tensorphysics.ice_thermal_stress.thermal_conduction import ALPHA_ICE
from tensorphysics.ice_thermal_stress.thermal_stress import E_ICE, NU_ICE, ALPHA_T_ICE, SIGMA_T_ICE


def fig_to_base64(fig):
    """Convert matplotlib figure to base64 string."""
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def generate_temperature_field_figure():
    """Generate figure comparing numerical and analytical temperature profiles."""
    H = 2.0
    T_surface = -20.0
    T_init = -5.0
    
    solver = IceThermalConduction(H=H, T_init=T_init, T_surface=T_surface, nz=101, dt=60.0)
    
    times = [1800, 3600, 7200]  # 0.5, 1, 2 hours
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for t_test in times:
        # Reset solver
        solver.T[:] = T_init
        solver.T[0] = T_surface
        solver.time = 0.0
        
        n_steps = int(t_test / solver.dt)
        solver.step(n_steps)
        
        z = solver.z
        T_numerical = solver.temperature_profile()
        T_analytical = transient_temperature_profile(z, t_test, T_surface, T_init)
        
        ax.plot(z, T_numerical, 'o-', label=f'Numerical t={t_test/3600:.1f}h', markersize=3)
        ax.plot(z, T_analytical, '--', label=f'Analytical t={t_test/3600:.1f}h', linewidth=2)
    
    ax.set_xlabel('Depth z (m)', fontsize=12)
    ax.set_ylabel('Temperature (°C)', fontsize=12)
    ax.set_title('Temperature Field: Numerical vs Analytical (Neumann Solution)', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, H)
    
    plt.tight_layout()
    return fig_to_base64(fig)


def generate_thermal_stress_figure():
    """Generate figure showing thermal stress profile."""
    H = 1.0
    T_surface = -20.0
    T_init = -5.0
    
    thermal_solver = IceThermalConduction(H=H, T_init=T_init, T_surface=T_surface, nz=101, dt=60.0)
    thermal_solver.step(100)
    
    stress_solver = ThermalStressSolver(thermal_solver)
    sigma = stress_solver.thermal_stress_profile()
    z = thermal_solver.z
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(sigma / 1e6, z, 'b-', linewidth=2)
    ax.axvline(x=0, color='k', linestyle='--', alpha=0.5)
    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    
    # Mark tensile strength
    ax.axvline(x=SIGMA_T_ICE / 1e6, color='r', linestyle='--', label=f'Tensile strength = {SIGMA_T_ICE/1e6:.1f} MPa')
    
    ax.set_xlabel('Thermal Stress (MPa)', fontsize=12)
    ax.set_ylabel('Depth z (m)', fontsize=12)
    ax.set_title('Thermal Stress Profile in Cooling Ice Sheet', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.invert_yaxis()  # Depth increases downward
    
    plt.tight_layout()
    return fig_to_base64(fig)


def generate_crack_spacing_scaling_figure():
    """Generate figure showing crack spacing vs ice thickness."""
    sigma_max = 2.0e6
    sigma_tensile = 1.5e6
    
    H_values = np.logspace(-1, 1, 50)  # 0.1m to 10m
    L_values = np.array([crack_spacing_scaling(H, sigma_max, sigma_tensile) for H in H_values])
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.loglog(H_values, L_values, 'b-', linewidth=2)
    ax.loglog(H_values, 2.0 * H_values, 'r--', label='L = 2H (reference)', alpha=0.7)
    
    ax.set_xlabel('Ice Thickness H (m)', fontsize=12)
    ax.set_ylabel('Crack Spacing L (m)', fontsize=12)
    ax.set_title('Crack Spacing Scaling Law: L ~ H', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    return fig_to_base64(fig)


def generate_fsd_figure():
    """Generate figure showing floe size distribution."""
    H = 1.0
    sigma_max = 2.0e6
    
    interface = FSDInterface(H, sigma_max)
    params = interface.thermal_fsd_parameters()
    
    d = np.logspace(-1, 2, 200)  # 0.1m to 100m
    f = interface.fsd_from_thermal_cracking(d)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.loglog(d, f, 'b-', linewidth=2)
    ax.axvline(x=params.d_0, color='r', linestyle='--', label=f'd₀ = {params.d_0:.2f} m')
    
    ax.set_xlabel('Floe Diameter d (m)', fontsize=12)
    ax.set_ylabel('Number Density f(d) (m⁻² m⁻¹)', fontsize=12)
    ax.set_title('Floe Size Distribution from Thermal Cracking', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    return fig_to_base64(fig)


def main():
    """Generate complete verification report."""
    
    print("=" * 80)
    print("ICE THERMAL STRESS AND CRACKING VERIFICATION REPORT")
    print("=" * 80)
    
    checks = {}
    # Run verification tests
    print("\n1. TEMPERATURE FIELD VERIFICATION")
    print("-" * 80)
    
    H = 2.0
    T_surface = -20.0
    T_init = -5.0
    t_test = 3600.0
    
    solver = IceThermalConduction(H=H, T_init=T_init, T_surface=T_surface, nz=101, dt=60.0)
    solver.step(int(t_test / solver.dt))
    
    z = solver.z
    T_numerical = solver.temperature_profile()
    T_analytical = transient_temperature_profile(z, t_test, T_surface, T_init)
    
    delta = np.sqrt(ALPHA_ICE * t_test)
    valid_mask = z < 3 * delta
    error = np.abs(T_numerical[valid_mask] - T_analytical[valid_mask])
    max_error = np.max(error) / abs(T_init - T_surface)
    
    print(f"Test case: H={H}m, T_surface={T_surface}°C, T_init={T_init}°C, t={t_test/3600}h")
    print(f"Thermal penetration depth: δ = {delta:.4f} m")
    print(f"Maximum temperature error: {max_error:.4f} = {max_error*100:.2f}%")
    checks["temperature"] = bool(np.isfinite(max_error) and max_error <= 0.03)
    temperature_error = float(max_error)
    print(f"Acceptance criterion: ≤3%")
    print(f"Result: {'✓ PASS' if max_error <= 0.03 else '✗ FAIL'}")
    
    print("\n2. THERMAL STRESS VERIFICATION")
    print("-" * 80)
    
    H = 2.0
    T_surface = -20.0
    T_init = -5.0
    t_test = 3600.0
    
    thermal_solver = IceThermalConduction(H=H, T_init=T_init, T_surface=T_surface, nz=101, dt=60.0)
    thermal_solver.step(int(t_test / thermal_solver.dt))
    
    stress_solver = ThermalStressSolver(thermal_solver)
    sigma_numerical = stress_solver.thermal_stress_profile()
    
    delta_T = T_init - T_surface
    prefactor = E_ICE * ALPHA_T_ICE / (1.0 - NU_ICE)
    correction = 1.0 - 2.0 * np.sqrt(ALPHA_ICE * t_test) / (np.sqrt(np.pi) * H)
    sigma_analytical_surface = prefactor * delta_T * correction
    
    sigma_numerical_surface = sigma_numerical[0]
    error = abs(sigma_numerical_surface - sigma_analytical_surface) / abs(sigma_analytical_surface)
    
    print(f"Test case: H={H}m, ΔT={delta_T}°C, t={t_test/3600}h")
    print(f"Analytical surface stress: {sigma_analytical_surface/1e6:.3f} MPa")
    print(f"Numerical surface stress: {sigma_numerical_surface/1e6:.3f} MPa")
    print(f"Relative error: {error:.4f} = {error*100:.2f}%")
    checks["stress"] = bool(np.isfinite(error) and error <= 0.05)
    stress_error = float(error)
    print(f"Acceptance criterion: ≤5%")
    print(f"Result: {'✓ PASS' if error <= 0.05 else '✗ FAIL'}")
    
    print("\n3. CRACK INITIATION TIME VERIFICATION")
    print("-" * 80)
    
    H = 1.0
    T_init = -10.0
    T_surface = -15.0
    
    t_c_analytical = crack_initiation_time(H=H, T_surface=T_surface, T_init=T_init)
    
    thermal_solver = IceThermalConduction(H=H, T_init=T_init, T_surface=T_surface, nz=51, dt=60.0)
    crack_solver = CrackInitiationSolver(thermal_solver)
    t_c_numerical = crack_solver.crack_initiation_time()
    
    print(f"Test case: H={H}m, T_init={T_init}°C, T_surface={T_surface}°C")
    print(f"Analytical t_c: {t_c_analytical:.1f} s = {t_c_analytical/3600:.2f} hours")
    print(f"Numerical t_c: {t_c_numerical:.1f} s = {t_c_numerical/60:.2f} minutes")
    step_ok = t_c_analytical == t_c_numerical == 0.0 and crack_solver.is_cracked()
    from scipy.optimize import brentq
    rate = 0.01
    K = E_ICE * ALPHA_T_ICE / (1.0 - NU_ICE)
    t_ref = brentq(lambda t: K*rate*(t - 4*np.sqrt(ALPHA_ICE)*t**1.5/(3*np.sqrt(np.pi)*H)) - SIGMA_T_ICE, 0, 500)
    ramp = CrackInitiationSolver(IceThermalConduction(H, T_init, lambda t: T_init-rate*t, nz=201, dt=1.0))
    t_ramp = ramp.crack_initiation_time(max_time=500)
    ramp_error = abs(t_ramp-t_ref)/t_ref
    checks["crack_step"] = bool(step_ok)
    checks["crack_ramp"] = bool(np.isfinite(t_ramp) and ramp.is_cracked() and ramp_error <= 0.10)
    print(f"Step onset: {t_c_numerical} s; ramp reference: {t_ref:.6f} s; numerical: {t_ramp} s; error: {ramp_error:.6g}")
    
    print("\n4. CRACK SPACING SCALING VERIFICATION")
    print("-" * 80)
    
    sigma_max = 2.0e6
    sigma_tensile = 1.5e6
    
    H_values = np.array([0.5, 1.0, 2.0, 4.0])
    L_values = np.array([crack_spacing_scaling(H, sigma_max, sigma_tensile) for H in H_values])
    
    log_H = np.log(H_values)
    log_L = np.log(L_values)
    beta = np.polyfit(log_H, log_L, 1)[0]
    
    beta_expected = 1.0
    error = abs(beta - beta_expected) / beta_expected
    
    print(f"Test case: σ_max={sigma_max/1e6:.1f} MPa, σ_tensile={sigma_tensile/1e6:.1f} MPa")
    print(f"Ice thicknesses: {H_values} m")
    print(f"Crack spacings: {L_values} m")
    print(f"Fitted scaling exponent: β = {beta:.4f}")
    print(f"Expected exponent: β = {beta_expected:.1f}")
    print(f"Relative error: {error:.4f} = {error*100:.2f}%")
    checks["spacing"] = bool(np.isfinite(error) and error <= 0.20)
    spacing_error = float(error)
    print(f"Acceptance criterion: ≤20%")
    print(f"Result: {'✓ PASS' if error <= 0.20 else '✗ FAIL'}")
    
    print("\n5. NEGATIVE CONTROLS")
    print("-" * 80)
    
    # Control 1: Uniform temperature
    H = 1.0
    T_uniform = -10.0
    thermal_solver = IceThermalConduction(H=H, T_init=T_uniform, T_surface=T_uniform, nz=51, dt=60.0)
    thermal_solver.step(100)
    stress_solver = ThermalStressSolver(thermal_solver)
    sigma_max = stress_solver.max_tensile_stress()
    
    print(f"Control 1 (uniform T): σ_max = {abs(sigma_max)/1e6:.6f} MPa")
    checks["uniform"] = bool(np.isfinite(sigma_max) and abs(sigma_max) < 1e-3*SIGMA_T_ICE)
    print(f"Threshold: {1e-3*SIGMA_T_ICE/1e6:.3f} MPa")
    print(f"Result: {'✓ PASS' if abs(sigma_max) < 1e-3*SIGMA_T_ICE else '✗ FAIL'}")
    
    # Control 2: Small ΔT
    delta_T_crit = critical_temperature_difference(H)
    T_init = -10.0
    T_surface = T_init - 0.5 * delta_T_crit
    thermal_solver = IceThermalConduction(H=H, T_init=T_init, T_surface=T_surface, nz=51, dt=60.0)
    thermal_solver.step(200)
    stress_solver = ThermalStressSolver(thermal_solver)
    sigma_max = stress_solver.max_tensile_stress()
    
    print(f"\nControl 2 (small ΔT): σ_max = {sigma_max/1e6:.3f} MPa")
    checks["subcritical"] = bool(np.isfinite(sigma_max) and sigma_max < SIGMA_T_ICE)
    print(f"Tensile strength: {SIGMA_T_ICE/1e6:.3f} MPa")
    print(f"Result: {'✓ PASS' if sigma_max < SIGMA_T_ICE else '✗ FAIL'}")
    
    print("\n" + "=" * 80)
    print("Observed checks:", checks)
    if len(checks) != 7 or not all(checks.values()):
        raise RuntimeError("Verification failed; refusing to publish a passing report")
    print("All seven observed checks passed (not full module acceptance)")
    print("=" * 80)
    
    # Generate figures
    print("\nGenerating figures...")
    fig_temp = generate_temperature_field_figure()
    fig_stress = generate_thermal_stress_figure()
    fig_spacing = generate_crack_spacing_scaling_figure()
    fig_fsd = generate_fsd_figure()
    
    # Create report JSON
    report = {
        "title": "Ice Sheet Thermal Stress and Thermal Cracking Verification",
        "summary": "Seven observed numerical checks passed; not full module acceptance.",
        "checks": checks,
        "metrics": {"temperature_relative_error": temperature_error, "stress_relative_error": stress_error,
                    "crack_step_seconds": t_c_numerical, "crack_ramp_reference_seconds": t_ref,
                    "crack_ramp_seconds": t_ramp, "crack_ramp_relative_error": float(ramp_error),
                    "spacing_exponent_relative_error": spacing_error},
        "scenario_key": "p387w2-n08",
        "mission_id": 13859,
        "tags": ["ice", "thermal-stress", "cracking", "verification", "FSD"],
        "markdown": (
            "# Ice sheet thermal stress: observed verification\n\n"
            + "\n".join(f"- {name}: {'PASS' if ok else 'FAIL'}" for name, ok in checks.items())
            + f"\n\nTemperature relative error: {temperature_error:.8g}; stress: {stress_error:.8g}; "
            + f"step onset: {t_c_numerical:g} s; ramp: {t_ramp:g} s vs {t_ref:.8g} s; "
            + f"ramp relative error: {ramp_error:.8g}; spacing exponent error: {spacing_error:.8g}.\n"
            + "These seven checks do not establish full module or engineering acceptance."
        ),
        "figures": [
            {
                "name": "temperature_field",
                "caption": "Temperature field comparison: numerical (markers) vs analytical Neumann solution (lines) for different cooling times. Good agreement in thermal penetration region validates the heat conduction solver.",
                "png_base64": fig_temp
            },
            {
                "name": "thermal_stress",
                "caption": "Thermal stress profile in cooling ice sheet. Tensile stress at surface (positive) drives crack initiation. Compressive stress in interior balances net force to zero.",
                "png_base64": fig_stress
            },
            {
                "name": "crack_spacing_scaling",
                "caption": "Crack spacing scaling law: L ~ H. Linear relationship on log-log plot confirms exponent β ≈ 1.0 from stress redistribution theory.",
                "png_base64": fig_spacing
            },
            {
                "name": "fsd_distribution",
                "caption": "Floe size distribution from thermal cracking. Power-law with exponential cutoff centered at characteristic size d₀ determined by crack spacing.",
                "png_base64": fig_fsd
            }
        ]
    }
    
    # Save report
    with open('/tmp/report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print("\nReport saved to /tmp/report.json")
    print("Ready to submit via API")


if __name__ == "__main__":
    main()
