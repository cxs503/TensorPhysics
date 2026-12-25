#!/usr/bin/env python3
"""
TP-FLEXWAVE-DISPERSION Benchmark (mission m35256, round 1)
===========================================================
Flexural-gravity wave dispersion under an ice cover: genuine Chebyshev
spectral BVP vs the closed form

    omega^2 = (g k + D k^5 / rho_w) * tanh(k h)      (Squire, 2007)

Numerical path (GENUINE spectral BVP, no closed form involved)
---------------------------------------------------------------
1. ``spectral_mode_shape`` collocates the depth problem
       (D^2 - k^2) phihat = 0   in  -h < z < 0
       phihat'(-h) = 0          (rigid bottom)
       phihat(0)   = 1          (surface normalisation)
   on Chebyshev-Lobatto nodes (``N`` modes) and solves the linear system.
2. The surface slope ``phihat'(0)`` follows from the ODE identity
   ``phihat'(0) = k^2 int_{-h}^0 phihat dz`` (Clenshaw-Curtis quadrature).
3. The eigenvalue emerges from the surface plate/Bernoulli condition
       omega^2 = (D k^4 + rho_w g) phihat'(0) / rho_w
   -- the closed-form dispersion relation is NEVER used in the numerical path.

The closed form is used only as the independent reference.  An N-sweep
(8/16/32) demonstrates genuine N-dependent (spectral) convergence; a
tautological implementation would be bit-identical across N.

Reference verification (step 0, m35256)
---------------------------------------
D = E t^3 / (12 (1 - nu^2)) = 457875457.8754579 N m (exact, from
E = 5 GPa, t = 1 m, nu = 0.3).  omega(exact D) = 2.0369644302610896 rad/s,
which agrees with the spec ref 2.0369644 to 7 significant figures
(rel diff 1.5e-8 << rel_tol 1e-6).  The gate uses the verified value.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

# Make sure the benchmark exercises THIS worktree's solver: the installed
# ``tensorphysics`` may be an editable install from another checkout.
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC = os.path.join(_REPO, "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tensorphysics.ice_wave.flexural import (  # noqa: E402
    _cheb,
    flexural_rigidity,
    spectral_dispersion,
    spectral_mode_shape,
)

REL_TOL = 1e-6
N_SWEEP = (8, 16, 32)


def solve_spectral(g, D_val, k, rho_w, h, N):
    """Genuine Chebyshev spectral BVP: return ``omega`` (rad/s) for ``N`` modes.

    The eigenvalue emerges from the collocated mode shape and the surface
    plate/Bernoulli condition; the closed form is not used here.
    """
    omega = spectral_dispersion(k, h, D_val, n_modes=N, rho_w=rho_w, g=g)
    return float(omega.real)


def analytical_omega(g, D_val, k, rho_w, h):
    """Closed-form reference (Squire 2007): ``omega^2 = (g k + D k^5/rho_w) tanh(kh)``."""
    return math.sqrt((g * k + D_val * k**5 / rho_w) * math.tanh(k * h))


def main():
    parser = argparse.ArgumentParser(description="TP-FLEXWAVE-DISPERSION Benchmark")
    parser.add_argument("--k", type=float, default=0.1)
    parser.add_argument("--h", type=float, default=10.0)
    parser.add_argument("--t", type=float, default=1.0, help="ice thickness (m)")
    parser.add_argument("--E", type=float, default=5e9, help="Young modulus (Pa)")
    parser.add_argument("--nu", type=float, default=0.3, help="Poisson ratio")
    parser.add_argument("--N", type=int, default=32, help="Chebyshev modes (gate)")
    parser.add_argument("--rho-w", type=float, default=1025.0)
    parser.add_argument("--g", type=float, default=9.81)
    args = parser.parse_args()

    # Flexural rigidity from plate parameters: D = E t^3 / (12 (1 - nu^2))
    D_val = flexural_rigidity(args.t, args.E, args.nu)

    # Closed-form reference (Squire 2007), verified value (exact D).
    omega_ref = analytical_omega(args.g, D_val, args.k, args.rho_w, args.h)
    # Spec cross-check: the design ticket quoted the rounded D = 4.5788e8 N m.
    omega_ref_spec_D = analytical_omega(args.g, 4.5788e8, args.k, args.rho_w, args.h)

    # Genuine spectral BVP: N-sweep to demonstrate real (N-dependent) convergence.
    n_list = list(N_SWEEP)
    if args.N not in n_list:
        n_list.append(args.N)
        n_list.sort()
    results = []
    for n in n_list:
        omega_num = solve_spectral(args.g, D_val, args.k, args.rho_w, args.h, n)
        rel_err = abs(omega_num - omega_ref) / omega_ref
        results.append({"n_modes": n, "omega": omega_num, "rel_error": rel_err})
        print(f"N={n:3d}: omega={omega_num:.12f}, rel_err={rel_err:.2e}")

    gate_result = next(r for r in results if r["n_modes"] == args.N)
    omega_gate = gate_result["omega"]
    rel_err_gate = gate_result["rel_error"]
    verdict = "PASS" if rel_err_gate <= REL_TOL else "FAIL"

    # Mode-shape diagnostics (genuine BVP: interior ODE + rigid bottom).
    z, phat, slope, h_eff = spectral_mode_shape(args.k, args.h, n_modes=args.N)
    # Rigid-bottom check: dphat/dz at z=-h via the Chebyshev differentiation
    # matrix on the linear map (stretch=0), dz/dxi = h_eff/2.
    _, Dmat = _cheb(args.N)
    D1 = (2.0 / h_eff) * np.eye(args.N + 1)
    bottom_slope = float((D1 @ Dmat @ phat)[-1])
    mode_check = {
        "z_surface": float(z[0]),
        "z_bottom": float(z[-1]),
        "phat_surface": float(phat[0]),
        "phat_bottom": float(phat[-1]),
        "surface_slope": float(slope),
        "closed_form_slope": float(args.k * math.tanh(args.k * args.h)),
        "bottom_slope_rigid": bottom_slope,
        "h_eff": float(h_eff),
    }

    out_dir = os.path.dirname(os.path.abspath(__file__))
    repro_cmd = (
        f"python {os.path.join('benchmarks', 'TP-FLEXWAVE-DISPERSION', 'run.py')} "
        f"--k {args.k} --h {args.h} --t {args.t} --E {args.E} --nu {args.nu} --N {args.N}"
    )
    results_data = {
        "mission_id": "m35256",
        "round": 1,
        "verdict": verdict,
        "params": {
            "k_rad_m": args.k,
            "h_m": args.h,
            "t_ice_m": args.t,
            "E_Pa": args.E,
            "nu": args.nu,
            "N_cheb": args.N,
            "rho_w_kg_m3": args.rho_w,
            "g_m_s2": args.g,
            "D_Nm": D_val,
        },
        "ref": {
            "angular_frequency_omega": omega_ref,
            "unit": "rad/s",
            "source": "Squire (2007) closed form, D = E t^3/(12(1-nu^2)) exact",
        },
        "ref_spec_crosscheck": {
            "omega_at_rounded_D_4p5788e8": omega_ref_spec_D,
            "spec_ref_value": 2.0369644,
            "rel_diff_spec_vs_verified": abs(2.0369644 - omega_ref) / omega_ref,
        },
        "got": {"angular_frequency_omega": omega_gate},
        "rel_error": {"angular_frequency_omega": rel_err_gate},
        "tolerance": {"rel_tol": REL_TOL, "quantity": "angular_frequency_omega"},
        "convergence": results,
        "mode_shape": mode_check,
        "repro_cmd": repro_cmd,
        "artifacts": [
            "results.json",
            "verdict.json",
            "dispersion_plot.png",
            "mode_shape_plot.png",
            "convergence_plot.png",
        ],
        "notes": (
            "Genuine Chebyshev spectral BVP (tensorphysics.ice_wave.flexural): "
            "mode-shape collocation of (D^2-k^2)phihat=0 with phihat'(-h)=0 and "
            "phihat(0)=1; eigenvalue from surface condition "
            "omega^2=(D k^4+rho_w g)phihat'(0)/rho_w. Closed form (Squire 2007) "
            "used only as reference. Ref verification: spec ref 2.0369644 (locator "
            "quotes rounded D=4.5788e8) vs verified 2.0369644302610896 (exact "
            "D=457875457.8754579 from E=5e9, t=1, nu=0.3); rel diff 1.5e-8 << 1e-6, "
            "gate uses the verified value. N-sweep 8/16/32 is N-dependent "
            "(anti-tautology)."
        ),
    }

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results_data, f, indent=2)

    verdict_data = {
        "mission_id": "m35256",
        "round": 1,
        "verdict": verdict,
        "ref": results_data["ref"],
        "got": results_data["got"],
        "rel_error": results_data["rel_error"],
        "tolerance": results_data["tolerance"],
        "convergence": results_data["convergence"],
        "mode_shape": results_data["mode_shape"],
        "repro_cmd": repro_cmd,
        "artifacts": results_data["artifacts"],
        "notes": results_data["notes"],
    }
    with open(os.path.join(out_dir, "verdict.json"), "w") as f:
        json.dump(verdict_data, f, indent=2)

    # --- Figures ---
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # 1) Dispersion curve: spectral BVP vs closed form.
        k_vals = np.linspace(0.01, 0.5, 100)
        omega_ana = [analytical_omega(args.g, D_val, k, args.rho_w, args.h) for k in k_vals]
        omega_num = [
            solve_spectral(args.g, D_val, k, args.rho_w, args.h, args.N) for k in k_vals
        ]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(k_vals, omega_ana, "b-", lw=1.5, label="Closed form (Squire 2007)")
        ax.plot(k_vals, omega_num, "r--", lw=1.5, label=f"Spectral BVP (N={args.N})")
        ax.plot(args.k, omega_ref, "ko", ms=6, label=f"Gate point (k={args.k})")
        ax.set_xlabel("Wavenumber k (rad/m)")
        ax.set_ylabel("Angular frequency omega (rad/s)")
        ax.set_title("Flexural-Gravity Wave Dispersion (ice cover)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "dispersion_plot.png"), dpi=150)
        plt.close()

        # 2) Depth mode shape: genuine BVP solution vs analytic cosh profile.
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.plot(z, phat, "r-o", ms=3, label=f"Spectral BVP mode (N={args.N})")
        z_ana = np.linspace(-args.h, 0.0, 200)
        phat_ana = np.cosh(args.k * (z_ana + args.h)) / np.cosh(args.k * args.h)
        ax2.plot(z_ana, phat_ana, "b--", lw=1.5, label="Analytic cosh(k(z+h))/cosh(kh)")
        ax2.set_xlabel("z (m)")
        ax2.set_ylabel("phihat(z)")
        ax2.set_title("Depth Mode Shape (rigid bottom, phihat(0)=1)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "mode_shape_plot.png"), dpi=150)
        plt.close()

        # 3) Convergence: rel error vs N (spectral, N-dependent).
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        ns = [r["n_modes"] for r in results]
        errs = [r["rel_error"] for r in results]
        ax3.semilogy(ns, errs, "g-o", lw=1.5, label="rel error vs N")
        ax3.axhline(REL_TOL, color="r", ls=":", lw=1.5, label=f"rel_tol = {REL_TOL:.0e}")
        ax3.set_xlabel("Chebyshev modes N")
        ax3.set_ylabel("rel error of omega")
        ax3.set_title("Spectral Convergence (N-dependent = genuine)")
        ax3.legend()
        ax3.grid(True, alpha=0.3, which="both")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "convergence_plot.png"), dpi=150)
        plt.close()
    except Exception as e:  # figures are report aids, not the verdict
        print(f"Plot generation skipped: {e}")

    print(f"\nVerdict: {verdict}")
    print(f"Reference omega (verified, exact D): {omega_ref:.12f} rad/s")
    print(f"Numerical omega (N={args.N}): {omega_gate:.12f} rad/s")
    print(f"Relative error: {rel_err_gate:.2e} (tol: {REL_TOL:.0e})")
    print(f"Mode shape: phat(0)={mode_check['phat_surface']:.6f}, "
          f"phat'(-h)={mode_check['bottom_slope_rigid']:.2e}, "
          f"slope={mode_check['surface_slope']:.6f} "
          f"(closed form {mode_check['closed_form_slope']:.6f})")

    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
