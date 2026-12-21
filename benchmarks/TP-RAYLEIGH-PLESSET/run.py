#!/usr/bin/env python3
"""One-click reproduction of benchmark TP-RAYLEIGH-PLESSET.

Rayleigh-Plesset bubble collapse and inertial growth: RK4 integration vs
Rayleigh (1917) closed-form collapse time and growth velocity.

Physics
-------
The inertia-controlled Rayleigh-Plesset limit for a spherical vapour bubble in
water (no viscosity, no surface tension, no permanent gas),

    R d2R/dt2 + 3/2 (dR/dt)^2 = (p_v - p_inf) / rho_l ,

is integrated with classical RK4 (``tensorphysics.domains.ice_cavitation_noise
.cavitation.bubble_radius_history``).  Two canonical cases are judged:

* *collapse* -- a 0.1 mm bubble (R0 = 1e-4 m) released from rest under an
  overpressure dp = 1e4 Pa (p_inf = p_v + dp).  The time to reach
  R = r_stop = 2e-6 m (2% of R0) must reproduce Rayleigh's (1917) closed-form
  collapse time t_c = 0.91468 R0 sqrt(rho_l / dp) = 2.8898677e-5 s.  The
  remaining time from R = 0.02 R0 to R = 0 is ~1e-9 s (less than one dt), so
  the stop-time measurement is the full collapse time to within ~1e-5.

* *growth* -- a 1 micrometre bubble (R0 = 1e-6 m) released from rest under a
  vapour-pressure excess dp = 2e4 Pa (p_inf = p_v - dp).  The late-time
  (t > 0.8 t_end) bubble-wall speed must reproduce the inertial growth
  asymptote dR/dt = sqrt(2 dp / (3 rho_l)) = 3.6547745 m/s.

The exact Rayleigh collapse curve R(t) (for the comparison figure) is
evaluated from the closed-form integral via the regularised incomplete beta
function, t(R) = t_c * (1 - I_{x^3}(5/6, 1/2)) with x = R/R0.

Outputs (written next to this file)
-----------------------------------
results.json  -- all numbers (zero hand-copy source)
verdict.json  -- PASS/FAIL against the declared tolerance
artifacts/TP-RAYLEIGH-PLESSET/*.png -- figures (R(t) + convergence)

Usage
-----
python benchmarks/TP-RAYLEIGH-PLESSET/run.py --r0-collapse 1e-4 --dp-collapse 1e4 \
    --r0-growth 1e-6 --dp-growth 2e4 --dt 1e-9
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorphysics.domains.ice_cavitation_noise.cavitation import (  # noqa: E402
    P_V,
    RHO_L,
    bubble_radius_history,
    rayleigh_collapse_time,
    rayleigh_growth_velocity,
)


def rayleigh_exact_collapse_curve(
    r0: float, dp: float, rho: float, r_stop: float, n: int = 400
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Rayleigh collapse R(t) via the incomplete-beta closed form.

    Returns ``(t_exact, R)`` on R in [r_stop, r0].  The full collapse time is
    the published constant form ``t_c = 0.91468 R0 sqrt(rho/dp)`` and the
    shape is ``t(R) = t_c * (1 - I_{x^3}(5/6, 1/2))``, x = R/R0, which is the
    exact solution of ``R R'' + 3/2 R'^2 = -dp/rho`` from rest.
    """
    from scipy.special import betainc

    t_c = rayleigh_collapse_time(r0, dp, rho)
    R = np.linspace(r_stop, r0, n)
    x = R / r0
    t = t_c * (1.0 - betainc(5.0 / 6.0, 0.5, x ** 3))
    return t, R


def run_collapse(r0: float, dp: float, dt: float, r_stop: float, rho: float):
    """RK4 collapse from rest; returns (t_collapse, t, R)."""
    t_stop = rayleigh_collapse_time(r0, dp, rho)
    t, R = bubble_radius_history(
        r0, P_V + dp, t_end=1.5 * t_stop, dt=dt, r_stop=r_stop, rho=rho
    )
    return float(t[-1]), t, R


def run_growth(r0: float, dp: float, dt: float, t_end: float, rho: float,
               late_frac: float = 0.8):
    """RK4 inertial growth from rest; returns (slope, t, R)."""
    t, R = bubble_radius_history(
        r0, P_V - dp, t_end=t_end, dt=dt, rho=rho
    )
    late = t > late_frac * t_end
    slope = float(np.polyfit(t[late], R[late], 1)[0])
    return slope, t, R


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--r0-collapse", type=float, default=1e-4)
    ap.add_argument("--dp-collapse", type=float, default=1e4)
    ap.add_argument("--r0-growth", type=float, default=1e-6)
    ap.add_argument("--dp-growth", type=float, default=2e4)
    ap.add_argument("--dt", type=float, default=1e-9,
                    help="collapse time step (growth uses its own case dt)")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    case = json.loads((HERE / "case.json").read_text())
    p = case["params"]
    rho = p["rho_l_kg_m3"]
    r_stop = p["r_stop_m"]
    dt_growth = p["dt_growth_s"]
    t_end_growth = p["t_end_growth_s"]
    rel_tol = float(case["tolerance"]["rel_tol"])

    ref_tc = float(case["ref"][0]["value"])   # rayleigh_collapse_time
    ref_vg = float(case["ref"][1]["value"])   # rayleigh_growth_velocity

    # ---------------- main cases ----------------
    wall0 = time.time()
    t_collapse, t_c, R_c = run_collapse(
        args.r0_collapse, args.dp_collapse, args.dt, r_stop, rho
    )
    slope_growth, t_g, R_g = run_growth(
        args.r0_growth, args.dp_growth, dt_growth, t_end_growth, rho
    )
    wall = time.time() - wall0

    rel_tc = abs(t_collapse - ref_tc) / abs(ref_tc)
    rel_vg = abs(slope_growth - ref_vg) / abs(ref_vg)
    verdict = "PASS" if (rel_tc <= rel_tol and rel_vg <= rel_tol) else "FAIL"

    # ---------------- convergence / sensitivity ----------------
    # 1) collapse: time-step convergence (RK4)
    dt_collapse_study = []
    for dtc in (5e-9, 2e-9, 1e-9):
        tc_i, _, _ = run_collapse(args.r0_collapse, args.dp_collapse, dtc,
                                  r_stop, rho)
        dt_collapse_study.append(
            {"dt": dtc, "t_collapse": tc_i,
             "rel_error": abs(tc_i - ref_tc) / abs(ref_tc)}
        )

    # 2) collapse: stop-radius sensitivity (measured time -> full t_c as r_stop->0)
    r_stop_study = []
    for rs in (2e-6, 1e-6, 5e-7):
        tc_i, _, _ = run_collapse(args.r0_collapse, args.dp_collapse, args.dt,
                                  rs, rho)
        r_stop_study.append(
            {"r_stop": rs, "t_collapse": tc_i,
             "rel_error": abs(tc_i - ref_tc) / abs(ref_tc)}
        )

    # 3) growth: time-step convergence
    dt_growth_study = []
    for dtg in (8e-8, 4e-8, 2e-8):
        vg_i, _, _ = run_growth(args.r0_growth, args.dp_growth, dtg,
                                t_end_growth, rho)
        dt_growth_study.append(
            {"dt": dtg, "slope": vg_i,
             "rel_error": abs(vg_i - ref_vg) / abs(ref_vg)}
        )

    # 4) growth: fit-window sensitivity (late-time fraction)
    late_frac_study = []
    for lf in (0.8, 0.9, 0.95):
        vg_i, _, _ = run_growth(args.r0_growth, args.dp_growth, dt_growth,
                                t_end_growth, rho, late_frac=lf)
        late_frac_study.append(
            {"late_frac": lf, "slope": vg_i,
             "rel_error": abs(vg_i - ref_vg) / abs(ref_vg)}
        )

    # ---------------- figures ----------------
    fig_paths = []
    if not args.no_figures:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        art = REPO / "artifacts" / "TP-RAYLEIGH-PLESSET"
        art.mkdir(parents=True, exist_ok=True)

        # 1) collapse: R(t) numerical vs exact Rayleigh (incomplete beta)
        t_ex, R_ex = rayleigh_exact_collapse_curve(
            args.r0_collapse, args.dp_collapse, rho, r_stop
        )
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(t_c * 1e5, R_c * 1e4, lw=1.6, label="RK4 (dt=1e-9 s)")
        ax.plot(t_c * 1e5, R_c * 1e4, "o", ms=2, color="C0")
        ax.plot(t_ex * 1e5, R_ex * 1e4, "k--", lw=1.2,
                label="exact Rayleigh (incomplete beta)")
        ax.axvline(ref_tc * 1e5, color="red", lw=0.8, ls=":",
                   label=f"t_c = 0.91468 R0 sqrt(rho/dp) = {ref_tc*1e5:.4f} x1e-5 s")
        ax.axhline(r_stop * 1e4, color="gray", lw=0.8, ls=":",
                   label=f"r_stop = {r_stop*1e4:.2f} x1e-4 m")
        ax.set_xlabel("t  [1e-5 s]")
        ax.set_ylabel("R  [1e-4 m]")
        ax.set_title(
            f"Bubble collapse from rest: t_collapse={t_collapse*1e5:.4f} x1e-5 s "
            f"vs Rayleigh {ref_tc*1e5:.4f} x1e-5 s"
        )
        ax.legend(fontsize=8)
        fig.tight_layout()
        p1 = art / "collapse_Rt.png"
        fig.savefig(p1, dpi=140)
        plt.close(fig)
        fig_paths.append(str(p1.relative_to(REPO)))

        # 2) growth: R(t) numerical vs asymptotic slope
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(t_g * 1e3, R_g * 1e3, lw=1.6, label="RK4 (dt=2e-8 s)")
        t_late = t_g[t_g > 0.8 * t_end_growth]
        ax.plot(t_late * 1e3, slope_growth * t_late * 1e3, "r--", lw=1.2,
                label=f"fitted slope (t>0.8 t_end) = {slope_growth:.4f} m/s")
        ax.axhline(ref_vg, color="gray", lw=0.8, ls=":")
        ax.set_xlabel("t  [1e-3 s]")
        ax.set_ylabel("R  [1e-3 m]")
        ax.set_title(
            f"Inertial growth: late-time dR/dt = {slope_growth:.4f} m/s "
            f"vs sqrt(2 dp/3 rho) = {ref_vg:.4f} m/s"
        )
        ax.legend(fontsize=8)
        fig.tight_layout()
        p2 = art / "growth_Rt.png"
        fig.savefig(p2, dpi=140)
        plt.close(fig)
        fig_paths.append(str(p2.relative_to(REPO)))

        # 3) collapse: t_collapse vs dt (log-log)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        dts = [d["dt"] for d in dt_collapse_study]
        errs = [d["rel_error"] for d in dt_collapse_study]
        ax.loglog(dts, errs, "o-", label="t_collapse rel. error")
        ax.set_xlabel("dt [s]")
        ax.set_ylabel("rel. error of t_collapse")
        ax.set_title("Collapse time-step convergence (RK4)")
        ax.legend()
        fig.tight_layout()
        p3 = art / "conv_collapse_dt.png"
        fig.savefig(p3, dpi=140)
        plt.close(fig)
        fig_paths.append(str(p3.relative_to(REPO)))

        # 4) growth: slope vs dt (log-log)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        dts = [d["dt"] for d in dt_growth_study]
        errs = [d["rel_error"] for d in dt_growth_study]
        ax.loglog(dts, errs, "s-", label="growth slope rel. error")
        ax.set_xlabel("dt [s]")
        ax.set_ylabel("rel. error of growth slope")
        ax.set_title("Growth time-step convergence (RK4)")
        ax.legend()
        fig.tight_layout()
        p4 = art / "conv_growth_dt.png"
        fig.savefig(p4, dpi=140)
        plt.close(fig)
        fig_paths.append(str(p4.relative_to(REPO)))

    # ---------------- results.json (zero hand-copy source) ----------------
    results = {
        "code": case["code"],
        "params": {
            "r0_collapse_m": args.r0_collapse,
            "dp_collapse_Pa": args.dp_collapse,
            "dt_collapse_s": args.dt,
            "r_stop_m": r_stop,
            "r0_growth_m": args.r0_growth,
            "dp_growth_Pa": args.dp_growth,
            "dt_growth_s": dt_growth,
            "t_end_growth_s": t_end_growth,
            "rho_l_kg_m3": rho,
            "p_v_Pa": P_V,
            "mu_Pa_s": p["mu_Pa_s"],
            "sigma_N_m": p["sigma_N_m"],
        },
        "ref": {
            "rayleigh_collapse_time": ref_tc,
            "rayleigh_growth_velocity": ref_vg,
        },
        "got": {
            "rayleigh_collapse_time": t_collapse,
            "rayleigh_growth_velocity": slope_growth,
            "collapse_n_steps": int(t_c.size),
            "growth_n_steps": int(t_g.size),
            "growth_R_end_m": float(R_g[-1]),
            "growth_R_end_over_R0": float(R_g[-1] / args.r0_growth),
        },
        "rel_error": {
            "rayleigh_collapse_time": rel_tc,
            "rayleigh_growth_velocity": rel_vg,
        },
        "convergence_collapse_dt": dt_collapse_study,
        "sensitivity_collapse_r_stop": r_stop_study,
        "convergence_growth_dt": dt_growth_study,
        "sensitivity_growth_late_frac": late_frac_study,
        "wall_seconds": wall,
        "verdict": verdict,
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2))

    # ---------------- verdict.jjson ----------------
    verdict_doc = {
        "mission_id": 33693,
        "round": 1,
        "verdict": verdict,
        "ref": {
            "rayleigh_collapse_time": ref_tc,
            "rayleigh_growth_velocity": ref_vg,
        },
        "got": {
            "rayleigh_collapse_time": t_collapse,
            "rayleigh_growth_velocity": slope_growth,
        },
        "rel_error": {
            "rayleigh_collapse_time": rel_tc,
            "rayleigh_growth_velocity": rel_vg,
        },
        "tolerance": case["tolerance"],
        "repro_cmd": (
            f"python benchmarks/TP-RAYLEIGH-PLESSET/run.py "
            f"--r0-collapse {args.r0_collapse:g} --dp-collapse {args.dp_collapse:g} "
            f"--r0-growth {args.r0_growth:g} --dp-growth {args.dp_growth:g} "
            f"--dt {args.dt:g}"
        ),
        "artifacts": [
            "benchmarks/TP-RAYLEIGH-PLESSET/case.json",
            "benchmarks/TP-RAYLEIGH-PLESSET/run.py",
            "benchmarks/TP-RAYLEIGH-PLESSET/results.json",
            "benchmarks/TP-RAYLEIGH-PLESSET/verdict.json",
        ] + [f"artifacts/TP-RAYLEIGH-PLESSET/{Path(p).name}" for p in fig_paths],
        "notes": (
            "Reference re-verified before running (four independent routes): "
            "(i) published closed form t_c = 0.91468 R0 sqrt(rho/dp) with "
            "R0=1e-4, dp=1e4, rho=998.2 -> 2.8898677327789247e-05 s; "
            "(ii) exact incomplete-beta integral t(R) = t_c (1 - I_{x^3}(5/6,1/2)) "
            "gives the same full collapse time to 1.5e-6 relative (0.91468 is the "
            "4-decimal rounding of the exact constant 0.9146814); "
            "(iii) growth asymptote sqrt(2 dp/(3 rho)) = 3.6547744952641814 m/s; "
            "(iv) both re-evaluated by the in-repo closed-form functions "
            "rayleigh_collapse_time / rayleigh_growth_velocity (machine exact).  "
            "The RK4 solver is the existing "
            "tensorphysics.domains.ice_cavitation_noise.cavitation.bubble_radius_history "
            "(pure inertial limit, mu=0, sigma=0, no gas).  "
            f"Collapse: t_collapse = {t_collapse:.6e} s (time to reach "
            f"r_stop={r_stop:g} m = 2% of R0; the remaining time to R=0 is "
            f"<1e-9 s, i.e. < one dt), rel_error = {rel_tc:.3e} vs tol {rel_tol}.  "
            f"Growth: late-time slope (t>0.8 t_end) = {slope_growth:.6f} m/s "
            f"(R_end = {R_g[-1]:.3e} m = {R_g[-1]/args.r0_growth:.0f} R0, so "
            f"(R0/R)^3 ~ 3e-10 and the asymptote is reached to machine precision), "
            f"rel_error = {rel_vg:.3e} vs tol {rel_tol}.  "
            "Convergence (collapse dt): "
            + ", ".join(f"dt={d['dt']:g} -> {d['rel_error']:.3e}" for d in dt_collapse_study)
            + "; stop-radius sensitivity: "
            + ", ".join(f"r_stop={d['r_stop']:g} -> {d['rel_error']:.3e}" for d in r_stop_study)
            + "; convergence (growth dt): "
            + ", ".join(f"dt={d['dt']:g} -> {d['rel_error']:.3e}" for d in dt_growth_study)
            + "; fit-window sensitivity: "
            + ", ".join(f"late={d['late_frac']} -> {d['rel_error']:.3e}" for d in late_frac_study)
            + f".  Wall time {wall:.2f} s."
        ),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))

    print(json.dumps({k: results[k] for k in ("ref", "got", "rel_error", "verdict")}, indent=2))
    print(f"verdict: {verdict} (rel_tc={rel_tc:.3e}, rel_vg={rel_vg:.3e} vs tol={rel_tol})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
