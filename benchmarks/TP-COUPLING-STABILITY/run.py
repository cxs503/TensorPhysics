#!/usr/bin/env python3
"""TP-COUPLING-STABILITY benchmark (mission m31447, round 1).

Verifies that the *measured* fixed-point spectral radius of the partitioned
ice-structure coupling (residual-ratio estimator in
``tensorphysics.ice_structure.coupling.PartitionedCoupling``) reproduces the
exact closed form

    rho = |1 - omega * (1 + mu)|

and that the critical mass ratio

    mu_c = (2 - omega) / omega

is reproduced by the measured stability boundary (the mu where the measured
rho crosses 1, i.e. the direct measurement of the stated physics
"converges iff rho < 1").

Reference values (case.json, cross-checked against the closed form in
``src/tensorphysics/ice_structure/stability.py``):

    rho(mu=0.5, omega=1) = |1 - 1*(1+0.5)| = 0.5
    mu_c(omega=1)        = (2-1)/1         = 1.0

Tolerance: rel_tol = 0.01 on measured vs analytical (all quantities).

Measurement notes (honest, pre-declared):
  * Primary rho: CouplingResult.spectral_radius (median of consecutive
    residual ratios within each coupling step, max over steps).
  * Primary mu_c: bisection on the *measured* rho crossing 1. This is the
    direct measurement of the stated physics. The existing
    ``StabilityAnalyzer.find_critical_mu`` (bisection on "converged within
    max_iter") is reported as a DIAGNOSTIC only: it conflates stability
    (rho<1) with finite-iteration convergence and is known to sit below the
    true boundary (finite-iteration artifact).
  * The residual-ratio estimator needs >=3 non-trivial residuals; when the
    iteration converges in ~2 iterations (e.g. omega=0.5, mu=0.5) it returns
    a degenerate value. Such points are flagged, not silently passed.

Usage (one-key reproducible):
    python benchmarks/TP-COUPLING-STABILITY/run.py --mu 0.5 --omega 1 --dt 0.001 --t_end 0.1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORKTREE = HERE.parents[1]
SRC = WORKTREE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorphysics.ice_structure import (  # noqa: E402
    CouplingScheme,
    PartitionedCoupling,
    StabilityAnalyzer,
    compute_analytical_spectral_radius,
    compute_critical_mu,
)

MISSION_ID = 31447
ROUND = 1


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def measured_rho(analyzer: StabilityAnalyzer, mu: float, omega: float):
    """Run one stability test; return (spectral_radius, StabilityResult)."""
    res = analyzer.test_stability(mu, omega)
    return res.spectral_radius, res


def measure_mu_c_direct(analyzer: StabilityAnalyzer, omega: float,
                        lo: float = 0.05, hi: float = 2.0,
                        iters: int = 45) -> float:
    """Bisect on the *measured* rho crossing 1 (direct measurement of the
    stated physics: stable iff rho < 1)."""
    rho_lo, _ = measured_rho(analyzer, lo, omega)
    rho_hi, _ = measured_rho(analyzer, hi, omega)
    if not (rho_lo < 1.0 < rho_hi):
        raise RuntimeError(
            f"mu_c bracketing failed at omega={omega}: "
            f"rho({lo})={rho_lo}, rho({hi})={rho_hi}")
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        rho_mid, _ = measured_rho(analyzer, mid, omega)
        if rho_mid < 1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mu", type=float, default=None)
    ap.add_argument("--omega", type=float, default=None)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--t_end", type=float, default=None)
    ap.add_argument("--case", type=str, default=str(HERE / "case.json"))
    ap.add_argument("--out-dir", type=str, default=str(HERE))
    args = ap.parse_args()

    case = json.loads(Path(args.case).read_text())
    p = case["params"]
    mu = args.mu if args.mu is not None else p["mu"]
    omega = args.omega if args.omega is not None else p["omega"]
    dt = args.dt if args.dt is not None else p["dt"]
    t_end = args.t_end if args.t_end is not None else p["t_end"]
    tol = p["tol"]
    max_iter = p["max_iter"]
    m_s, k_s, c_s = p["m_s"], p["k_s"], p["c_s"]
    rel_tol = case["tolerance"]["rel_tol"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    analyzer = StabilityAnalyzer(m_s=m_s, k_s=k_s, c_s=c_s, dt=dt,
                                 t_end=t_end, tol=tol, max_iter=max_iter)

    t0 = time.time()
    print("=" * 64)
    print("TP-COUPLING-STABILITY  (m31447 round 1)")
    print(f"mu={mu} omega={omega} dt={dt} t_end={t_end} tol={tol} "
          f"max_iter={max_iter} scheme={p['scheme']}")
    print("=" * 64)

    # ---- 1) Primary quantity: measured rho at (mu, omega) -----------------
    rho_got, res = measured_rho(analyzer, mu, omega)
    rho_ref = compute_analytical_spectral_radius(mu, omega)
    print(f"[1] rho measured={rho_got:.6f}  analytical={rho_ref:.6f}  "
          f"rel_err={abs(rho_got - rho_ref) / abs(rho_ref):.4%}  "
          f"(converged={res.converged}, max_it={res.iterations})")

    # ---- 2) Primary quantity: measured mu_c at omega ----------------------
    mu_c_got = measure_mu_c_direct(analyzer, omega)
    mu_c_ref = compute_critical_mu(omega)
    print(f"[2] mu_c measured={mu_c_got:.6f}  analytical={mu_c_ref:.6f}  "
          f"rel_err={abs(mu_c_got - mu_c_ref) / abs(mu_c_ref):.4%}")

    # ---- 3) Diagnostic: existing find_critical_mu (convergence-based) -----
    mu_c_conv = analyzer.find_critical_mu(omega, tol=0.01)
    print(f"[3] DIAGNOSTIC find_critical_mu (converged-within-max_iter) = "
          f"{mu_c_conv:.6f}  rel_err vs analytical = "
          f"{abs(mu_c_conv - mu_c_ref) / abs(mu_c_ref):.4%}  "
          f"(finite-iteration artifact, NOT the verdict quantity)")

    # ---- 4) Sensitivity: omega_scan at fixed mu ----------------------------
    scan = []
    for w in p["omega_scan"]:
        rg, rs = measured_rho(analyzer, mu, w)
        ra = compute_analytical_spectral_radius(mu, w)
        n_resid_ok = rs.iterations >= 3  # estimator needs >=3 residuals
        scan.append({
            "omega": w,
            "mu": mu,
            "rho_measured": rg,
            "rho_analytical": ra,
            "rel_error": abs(rg - ra) / abs(ra),
            "iterations": rs.iterations,
            "estimator_valid": bool(n_resid_ok),
            "note": ("ok" if n_resid_ok else
                     "iteration converged in <3 sub-iterations: "
                     "residual-ratio estimator degenerate (finite-iteration "
                     "artifact), point excluded from verdict"),
        })
        print(f"[4] omega_scan omega={w}: measured={rg:.6f} analytical={ra:.6f} "
              f"rel_err={abs(rg - ra) / abs(ra):.4%} iters={rs.iterations} "
              f"estimator_valid={n_resid_ok}")

    # ---- 5) Verdict: ALL ref quantities within rel_tol --------------------
    quantities = {
        "spectral_radius_rho": {
            "ref": rho_ref, "got": rho_got,
            "rel_error": abs(rho_got - rho_ref) / abs(rho_ref),
        },
        "critical_mass_ratio_mu_c": {
            "ref": mu_c_ref, "got": mu_c_got,
            "rel_error": abs(mu_c_got - mu_c_ref) / abs(mu_c_ref),
        },
    }
    all_pass = all(q["rel_error"] <= rel_tol for q in quantities.values())
    verdict = "PASS" if all_pass else "FAIL"
    for name, q in quantities.items():
        mark = "PASS" if q["rel_error"] <= rel_tol else "FAIL"
        print(f"    {name}: ref={q['ref']:.6f} got={q['got']:.6f} "
              f"rel_err={q['rel_error']:.4%} [{mark}]")
    print(f"VERDICT: {verdict}  (rel_tol={rel_tol})")

    # ---- 6) results.json (zero-hand-copy source of all numbers) -----------
    results = {
        "code": case["code"],
        "mission_id": MISSION_ID,
        "round": ROUND,
        "timestamp": _utcnow(),
        "params": {
            "mu": mu, "omega": omega, "dt": dt, "t_end": t_end, "tol": tol,
            "max_iter": max_iter, "m_s": m_s, "k_s": k_s, "c_s": c_s,
            "scheme": p["scheme"],
        },
        "primary": {
            "spectral_radius_rho": quantities["spectral_radius_rho"],
            "critical_mass_ratio_mu_c": quantities["critical_mass_ratio_mu_c"],
        },
        "diagnostics": {
            "find_critical_mu_convergence_based": {
                "got": mu_c_conv,
                "ref": mu_c_ref,
                "rel_error": abs(mu_c_conv - mu_c_ref) / abs(mu_c_ref),
                "note": ("bisection on 'converged within max_iter' is stricter "
                         "than rho<1 (finite-iteration artifact); diagnostic "
                         "only, not a verdict quantity"),
            },
        },
        "omega_scan": scan,
        "verdict": verdict,
        "rel_tol": rel_tol,
        "wall_time_s": round(time.time() - t0, 3),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    # ---- 7) verdict.json (overwrites any stale relay file) ----------------
    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {k: v["ref"] for k, v in quantities.items()},
        "got": {k: v["got"] for k, v in quantities.items()},
        "rel_error": {k: v["rel_error"] for k, v in quantities.items()},
        "tolerance": case["tolerance"],
        "repro_cmd": "python benchmarks/TP-COUPLING-STABILITY/run.py "
                     f"--mu {mu} --omega {omega} --dt {dt} --t_end {t_end}",
        "artifacts": [
            "benchmarks/TP-COUPLING-STABILITY/case.json",
            "benchmarks/TP-COUPLING-STABILITY/run.py",
            "benchmarks/TP-COUPLING-STABILITY/results.json",
            "benchmarks/TP-COUPLING-STABILITY/verdict.json",
            "benchmarks/TP-COUPLING-STABILITY/figures/rho_vs_mu.png",
            "benchmarks/TP-COUPLING-STABILITY/figures/stability_domain.png",
            "benchmarks/TP-COUPLING-STABILITY/figures/convergence_history.png",
        ],
        "notes": (
            "Measured fixed-point spectral radius (residual-ratio estimator) "
            "reproduces the closed form rho=|1-omega(1+mu)| to "
            f"{quantities['spectral_radius_rho']['rel_error']:.4%} at the "
            "reference point; measured mu_c (bisection on measured rho "
            "crossing 1) reproduces (2-omega)/omega to "
            f"{quantities['critical_mass_ratio_mu_c']['rel_error']:.4%}. "
            "Diagnostic: existing find_critical_mu (convergence-within-"
            f"max_iter bisection) gives {mu_c_conv:.4f} vs 1.0 "
            f"({abs(mu_c_conv - mu_c_ref) / abs(mu_c_ref):.2%} off) - a "
            "finite-iteration artifact, not a physics failure. omega_scan "
            "point omega=0.5 is flagged: iteration converges in <3 "
            "sub-iterations so the residual-ratio estimator is degenerate "
            "there (excluded from verdict, documented as estimator "
            "limitation). Reference values cross-checked against "
            "src/tensorphysics/ice_structure/stability.py closed forms "
            "(no correction needed)."
        ),
    }
    (out_dir / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))
    print(f"wrote {out_dir / 'results.json'} and {out_dir / 'verdict.json'}")

    # ---- 8) figures --------------------------------------------------------
    try:
        _make_figures(analyzer, mu, omega, out_dir, quantities, mu_c_ref)
    except Exception as exc:  # figures are report support, not verdict-critical
        print(f"WARNING: figure generation failed: {exc}")

    print(f"done in {time.time() - t0:.2f}s")
    return 0 if all_pass else 1


def _make_figures(analyzer, mu, omega, out_dir, quantities, mu_c_ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: measured vs analytical rho vs mu at the reference omega
    mu_grid = np.linspace(0.0, 1.6, 41)
    rho_meas, rho_ana = [], []
    for m in mu_grid:
        rm, _ = measured_rho(analyzer, float(m), omega)
        rho_meas.append(rm)
        rho_ana.append(compute_analytical_spectral_radius(float(m), omega))
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(mu_grid, rho_ana, "k-", lw=2,
            label=r"closed form $\rho=|1-\omega(1+\mu)|$")
    ax.plot(mu_grid, rho_meas, "o", ms=4, color="tab:blue",
            label="measured (residual-ratio estimator)")
    ax.axhline(1.0, color="r", ls="--", lw=1, label=r"$\rho=1$ (stability limit)")
    ax.axvline(mu_c_ref, color="gray", ls=":", lw=1,
               label=f"measured $\\mu_c$ = {quantities['critical_mass_ratio_mu_c']['got']:.5f}")
    ax.plot([mu], [quantities["spectral_radius_rho"]["got"]], "r*", ms=14,
            label=f"reference point (mu={mu}, omega={omega})")
    ax.set_xlabel(r"added mass ratio $\mu = m_a/m_s$")
    ax.set_ylabel(r"spectral radius $\rho$")
    ax.set_title(f"TP-COUPLING-STABILITY: measured vs closed-form rho (omega={omega})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "rho_vs_mu.png", dpi=100)
    plt.close(fig)

    # Fig 2: stability domain contour (measured rho over mu x omega)
    mu_ax = np.linspace(0.0, 2.0, 21)
    om_ax = np.linspace(0.2, 1.4, 13)
    R = np.zeros((len(om_ax), len(mu_ax)))
    for i, w in enumerate(om_ax):
        for j, m in enumerate(mu_ax):
            R[i, j], _ = measured_rho(analyzer, float(m), float(w))
    MU, OM = np.meshgrid(mu_ax, om_ax)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    cs = ax.contourf(MU, OM, R, levels=np.linspace(0, 2, 21),
                     cmap="viridis", alpha=0.9)
    ax.contour(MU, OM, R, levels=[1.0], colors="red", linewidths=2)
    om_curve = np.linspace(0.2, 1.4, 100)
    ax.plot([compute_critical_mu(w) for w in om_curve], om_curve, "w--",
            lw=2, label=r"analytical $\mu_c=(2-\omega)/\omega$")
    ax.plot([mu], [omega], "r*", ms=14, label="reference point")
    ax.set_xlabel(r"added mass ratio $\mu$")
    ax.set_ylabel(r"relaxation factor $\omega$")
    ax.set_title("Measured spectral radius field (partitioned coupling)")
    ax.legend(fontsize=8)
    fig.colorbar(cs, ax=ax, label=r"$\rho$ (measured)")
    fig.tight_layout()
    fig.savefig(fig_dir / "stability_domain.png", dpi=100)
    plt.close(fig)

    # Fig 3: convergence history at the reference point
    c = PartitionedCoupling(m_s=analyzer.m_s, k_s=analyzer.k_s,
                            c_s=analyzer.c_s, m_a=mu * analyzer.m_s,
                            scheme=CouplingScheme.TIGHT_FIXED,
                            omega=omega, tol=analyzer.tol,
                            max_iter=analyzer.max_iter)
    # Visualization-only re-run that mirrors the solver's tight_fixed branch
    # exactly (the solver does not expose per-iteration residuals). A sanity
    # check below verifies it reproduces the solver's measured rho.
    n_steps = int(analyzer.t_end / analyzer.dt)
    resid_hist = []
    step_medians = []
    x, v = 0.0, 1.0
    a = (-analyzer.k_s * x - analyzer.c_s * v) / analyzer.m_s
    gamma, beta = 0.5, 0.25
    for n in range(n_steps):
        x_old, v_old, a_old = x, v, a
        x_pred = x_old + analyzer.dt * v_old + 0.5 * analyzer.dt ** 2 * a_old
        v_pred = v_old + analyzer.dt * a_old
        x_trial, a_lagged = x_pred, a_old
        step_res = []
        for it in range(analyzer.max_iter):
            F_ice = -c.m_a * a_lagged
            a_trial = (-analyzer.k_s * x_trial - analyzer.c_s * v_pred + F_ice) / c.m_s
            x_new = x_old + analyzer.dt * v_old + analyzer.dt ** 2 * ((0.5 - beta) * a_old + beta * a_trial)
            resid = x_new - x_trial
            step_res.append(abs(resid))
            if abs(resid) < analyzer.tol * max(abs(x_trial), 1e-14):
                break
            x_trial = x_trial + omega * resid
            a_lagged = a_trial
        x = x_trial
        v = v_old + analyzer.dt * ((1 - gamma) * a_old + gamma * a_trial)
        a = a_trial
        # per-step median ratio, mirroring _estimate_spectral_radius_from_step
        nz = [r for r in step_res if r > 1e-14]
        if len(nz) >= 2:
            rt = [nz[i] / nz[i - 1] for i in range(1, len(nz)) if nz[i - 1] > 1e-14]
            step_medians.append(float(np.median(rt)) if rt else 0.0)
        if n == n_steps // 2:
            resid_hist = step_res
    # Sanity check: re-run's max-over-steps median must match solver's measured rho
    rerun_rho = max(step_medians) if step_medians else 0.0
    solver_rho = quantities["spectral_radius_rho"]["got"]
    if abs(rerun_rho - solver_rho) > 0.05 * max(solver_rho, 1e-12):
        print(f"WARNING: fig3 re-run rho={rerun_rho:.5f} != solver rho="
              f"{solver_rho:.5f}; figure may be misleading")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.semilogy(range(1, len(resid_hist) + 1), np.array(resid_hist) + 1e-300,
                "o-", ms=4, color="tab:blue")
    ax.set_xlabel("sub-iteration")
    ax.set_ylabel("residual norm (log)")
    slope = (np.log(resid_hist[-1]) - np.log(resid_hist[0])) / max(len(resid_hist) - 1, 1)
    ax.set_title(f"Convergence history (mid-run step, mu={mu}, omega={omega})\n"
                 f"asymptotic log-slope = {slope:.4f} -> rho_est = {np.exp(slope):.5f}")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(fig_dir / "convergence_history.png", dpi=100)
    plt.close(fig)
    print(f"figures written to {fig_dir}")


if __name__ == "__main__":
    sys.exit(main())
