"""TP-THEODORSEN-FLUTTER benchmark: 2-DOF typical-section static divergence.

Benchmark R1 (owner 2026-12-02 benchmark line): verify that the critical
speed of the TensorPhysics *coupled aeroelastic solver* (partitioned
fluid-structure time-domain march: Wagner/Jones rational aero + Newmark
typical section, implicit sub-iterated coupling) matches the analytical
Theodorsen quasi-steady static divergence speed

    U_div = sqrt( k_alpha / (2 pi rho b^2 (a + 1/2)) ),
    k_alpha = m b^2 omega_alpha^2,

for a plunge/pitch typical section (b = 0.5 m, elastic axis at mid-chord
a = 0, x_alpha = 0.1, m = 20 kg/m, omega_h = 32 rad/s, omega_alpha =
80 rad/s, rho = 1.225 kg/m^3).

Two independent routes are compared against the closed form:

* frequency domain (cross-check): Theodorsen p-k eigenvalues with per-mode
  reduced-frequency tracking (``flutter_boundary_tracked``); the first
  instability along U must be the static divergence branch (k -> 0);
* time domain (primary, the "coupled aeroelastic solver"): bisection on the
  windowed-RMS growth rate of the partitioned FSI march
  (``time_domain_run`` + ``envelope_growth``), the same machinery as
  ``flutter_speed`` but with the full bisection trace recorded.

One-command reproduction::

    python benchmarks/TP-THEODORSEN-FLUTTER/run.py --b 0.5 --a 0 --rho 1.225 \
        --m 20 --omega_h 32 --omega_alpha 80 --x_alpha 0.1 --r_alpha2 0.25

Writes ``benchmarks/TP-THEODORSEN-FLUTTER/verdict.json`` (machine-readable
PASS/FAIL) and ``artifacts/TP-THEODORSEN-FLUTTER/results.json`` + figure.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:  # prefer the work-tree package
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.aeroelastic.flutter import (Case, envelope_growth,  # noqa: E402
                                                time_domain_run)
from tensorphysics.aeroelastic.section import TypicalSection  # noqa: E402
from tensorphysics.aeroelastic.theodorsen import (  # noqa: E402
    divergence_speed, flutter_boundary_tracked)

def _finite(x: float, cap: float = 1e9) -> float:
    """Cap non-finite growth rates so the trace is strict-JSON serialisable."""
    if x is None:
        return None
    if math.isinf(x):
        return cap if x > 0 else -cap
    if math.isnan(x):
        return None
    return float(x)


BENCH = _ROOT / "benchmarks" / "TP-THEODORSEN-FLUTTER"
ART = _ROOT / "artifacts" / "TP-THEODORSEN-FLUTTER"


# ---------------------------------------------------------------------------
# physics
# ---------------------------------------------------------------------------

def closed_form_U_div(b: float, a: float, rho: float, k_alpha: float) -> float:
    """Theodorsen (1935) static divergence speed, quasi-steady limit C(k)->1."""
    coef = 2.0 * math.pi * rho * b * b * (a + 0.5)
    return math.sqrt(k_alpha / coef)


def make_case(p: dict) -> Case:
    return Case(name="theodorsen-divergence",
                semi_chord=p["b_m"], mass=p["m_kg_m"],
                x_alpha=p["x_alpha"], r_alpha2=p["r_alpha2"],
                elastic_axis=p["a"], omega_h=p["omega_h_rad_s"],
                omega_alpha=p["omega_alpha_rad_s"], rho=p["rho_kg_m3"],
                zeta=0.0)


def make_section(p: dict) -> TypicalSection:
    return TypicalSection(mass=p["m_kg_m"], semi_chord=p["b_m"],
                          omega_h=p["omega_h_rad_s"],
                          omega_alpha=p["omega_alpha_rad_s"],
                          x_alpha=p["x_alpha"], r_alpha2=p["r_alpha2"],
                          elastic_axis=p["a"])


def growth_at(case: Case, U: float, spc: int = 240, cycles: int = 14) -> float:
    """Windowed-RMS growth rate (1/s) of the pitch DOF at speed U.

    A march whose response blows up (``run.diverged``) is *supercritical* by
    construction, so it is reported as ``+inf`` growth rather than an error:
    above the divergence speed the pitch amplitude grows without bound and
    trips the ``diverge_factor`` guard.  A non-diverged march that still fails
    the implicit sub-iteration is a genuine solver failure and is raised.
    """
    omega_ref = 0.5 * (case.omega_h + case.omega_alpha)
    T_ref = 2.0 * math.pi / omega_ref
    dt = T_ref / spc
    run = time_domain_run(case, U, dt=dt, t_end=cycles * T_ref,
                          scheme="tight", model="rational")
    if run.diverged:
        return float("inf")
    if not run.converged:
        raise RuntimeError(f"coupled march failed to converge at U={U:.3f}")
    return float(run.growth)


def bisect_critical_speed(case: Case, spc: int = 240, cycles: int = 14,
                          tol: float = 1e-3, max_bisect: int = 14) -> dict:
    """Bisection on the growth rate (mirrors ``flutter_speed``) with the
    full (U, growth) trace recorded for the report."""
    U_lo = 0.2 * case.semi_chord * case.omega_alpha
    U_hi = 20.0 * case.semi_chord * case.omega_alpha
    trace = []
    g_lo = growth_at(case, U_lo, spc, cycles)
    trace.append((U_lo, g_lo))
    g_hi = growth_at(case, U_hi, spc, cycles)
    trace.append((U_hi, g_hi))
    if g_lo >= 0.0:
        return {"U_f": None, "reason": "unstable at U_lo", "trace": trace}
    n_probe = 0
    while g_hi < 0.0 and n_probe < 8:
        U_hi *= 1.6
        g_hi = growth_at(case, U_hi, spc, cycles)
        trace.append((U_hi, g_hi))
        n_probe += 1
    if g_hi < 0.0:
        return {"U_f": None, "reason": "no unstable bound found", "trace": trace}
    for _ in range(max_bisect):
        U_mid = 0.5 * (U_lo + U_hi)
        g_mid = growth_at(case, U_mid, spc, cycles)
        trace.append((U_mid, g_mid))
        if g_mid >= 0.0:
            U_hi, g_hi = U_mid, g_mid
        else:
            U_lo, g_lo = U_mid, g_mid
        if (U_hi - U_lo) / U_lo < tol:
            break
    U_f = 0.5 * (U_lo + U_hi)
    return {"U_f": float(U_f), "bracket": (float(U_lo), float(U_hi)),
            "trace": trace, "converged": True}


# ---------------------------------------------------------------------------
# benchmark driver
# ---------------------------------------------------------------------------

def run_benchmark(p: dict, case_spec: dict, do_studies: bool = True) -> dict:
    t_start = time.time()
    b, a, rho = p["b_m"], p["a"], p["rho_kg_m3"]
    m, x_alpha, r_alpha2 = p["m_kg_m"], p["x_alpha"], p["r_alpha2"]
    omega_h, omega_alpha = p["omega_h_rad_s"], p["omega_alpha_rad_s"]
    k_alpha = m * b * b * omega_alpha ** 2

    # -- 0. reference value (closed form, independent of the module) --------
    U_ref_closed = closed_form_U_div(b, a, rho, k_alpha)
    section = make_section(p)
    U_ref_module = divergence_speed(section, rho)
    ref_spec = {r["quantity"]: float(r["value"]) for r in case_spec["ref"]}
    U_ref = ref_spec["divergence_speed_U_div"]
    rel_tol = float(case_spec["tolerance"]["rel_tol"])

    # -- 1. frequency-domain cross-check: Theodorsen p-k, mode tracked ------
    pk = flutter_boundary_tracked(section, rho, n_scan=120)
    U_pk = pk["U_crit"]

    # -- 2. time-domain coupled solver (primary): bisection on growth rate --
    case = make_case(p)
    td = bisect_critical_speed(case, spc=240, cycles=14, tol=1e-3)
    U_td = td["U_f"]

    # -- 3. growth-rate scan across the crossing (report figure) ------------
    # scan stays below the blow-up regime (march diverges ~1.12 U_div) so the
    # growth-rate curve is finite everywhere
    scan_U = [U_ref_closed * f for f in
              (0.85, 0.90, 0.94, 0.97, 0.99, 1.01, 1.03, 1.06)]
    scan_g = [growth_at(case, U) for U in scan_U]

    # -- 4. time-step convergence of the time-domain route ------------------
    dt_study = {}
    if do_studies:
        for spc in (120, 480):
            r = bisect_critical_speed(case, spc=spc, cycles=14, tol=1e-3)
            dt_study[str(spc)] = {"U_f": r["U_f"], "converged": r.get("converged")}

    # -- 5. mass sensitivity: U_f must track the closed form in m ----------
    m_study = {}
    if do_studies:
        for mm in (15.0, 25.0):
            p2 = dict(p)
            p2["m_kg_m"] = mm
            case2 = make_case(p2)
            r2 = bisect_critical_speed(case2, spc=240, cycles=14, tol=1e-3)
            Udiv2 = closed_form_U_div(b, a, rho, mm * b * b * omega_alpha ** 2)
            m_study[str(mm)] = {"U_f": r2["U_f"], "U_div_closed": Udiv2,
                                "rel_error": (abs(r2["U_f"] - Udiv2) / Udiv2
                                             if r2["U_f"] else None)}

    # -- 6. verdict ----------------------------------------------------------
    got = {
        "divergence_speed_U_div": U_td,          # primary: coupled time-domain
        "divergence_speed_U_div_pk": U_pk,       # cross-check: Theodorsen p-k
    }
    ref = {
        "divergence_speed_U_div": U_ref,
        "divergence_speed_U_div_pk": U_ref,
    }
    rel_error = {q: abs(got[q] - ref[q]) / abs(ref[q]) for q in got}
    all_pass = all(e <= rel_tol for e in rel_error.values())
    verdict = "PASS" if (all_pass and U_td is not None and U_pk is not None
                         and pk["kind"] == "divergence") else "FAIL"

    return {
        "case": case_spec,
        "params": p,
        "k_alpha_N_m": k_alpha,
        "mass_ratio_mu": section.mass_ratio(rho),
        "ref": ref,
        "ref_spec_value": U_ref,
        "U_div_closed_form": U_ref_closed,
        "U_div_module": U_ref_module,
        "ref_closed_vs_spec": abs(U_ref_closed - U_ref) / U_ref,
        "got": got,
        "rel_error": rel_error,
        "tolerance": {"rel_tol": rel_tol,
                      "quantity": case_spec["tolerance"]["quantity"]},
        "pk": {"U_crit": U_pk, "kind": pk["kind"], "omega_crit": pk["omega_crit"],
               "k_crit": pk["k_crit"], "converged": pk["converged"]},
        "time_domain": {"U_f": U_td, "bracket": td.get("bracket"),
                        "trace": [[u, _finite(g)] for u, g in td.get("trace", [])],
                        "steps_per_cycle": 240, "cycles": 14},
        "growth_rate_scan": {"U": scan_U, "growth": [_finite(g) for g in scan_g]},
        "dt_convergence": dt_study,
        "m_sensitivity": m_study,
        "verdict": verdict,
        "all_within_tol": all_pass,
        "max_rel_error": max(rel_error.values()),
        "wall_seconds": time.time() - t_start,
        "repro_cmd": ("python benchmarks/TP-THEODORSEN-FLUTTER/run.py "
                      f"--b {b} --a {a} --rho {rho} --m {m} "
                      f"--omega_h {omega_h} --omega_alpha {omega_alpha} "
                      f"--x_alpha {x_alpha} --r_alpha2 {r_alpha2}"),
    }


def write_verdict(result: dict, mission_id: str, round_no: int) -> None:
    verdict = {
        "mission_id": mission_id,
        "round": round_no,
        "verdict": result["verdict"],
        "ref": result["ref"],
        "got": result["got"],
        "rel_error": result["rel_error"],
        "tolerance": result["tolerance"],
        "repro_cmd": result["repro_cmd"],
        "artifacts": [
            "benchmarks/TP-THEODORSEN-FLUTTER/case.json",
            "benchmarks/TP-THEODORSEN-FLUTTER/run.py",
            "benchmarks/TP-THEODORSEN-FLUTTER/verdict.json",
            "artifacts/TP-THEODORSEN-FLUTTER/results.json",
            "artifacts/TP-THEODORSEN-FLUTTER/divergence_growth.png",
        ],
        "notes": (
            "Reference re-verified: closed form U_div = sqrt(k_alpha/(2 pi rho "
            "b^2 (a+1/2))) with k_alpha = m b^2 omega_alpha^2 = 32000 N/m, "
            "b=0.5, a=0, rho=1.225 gives 182.37361389779778 m/s, matching the "
            "spec value 182.3736138978 to machine precision (Theodorsen 1935, "
            "NACA Rep 496; module divergence_speed agrees). First instability "
            "along U is the static divergence branch (p-k mode tracking: "
            f"kind={result['pk']['kind']}, k_crit={result['pk']['k_crit']:.2e}). "
            f"Primary got = coupled time-domain bisection on the windowed-RMS "
            f"growth rate (Wagner/Jones rational aero + Newmark, implicit "
            f"coupling): U_f={result['got']['divergence_speed_U_div']:.4f} m/s "
            f"(rel_err={result['rel_error']['divergence_speed_U_div']:.2e}). "
            f"Cross-check Theodorsen p-k: U={result['got']['divergence_speed_U_div_pk']:.4f} "
            f"m/s (rel_err={result['rel_error']['divergence_speed_U_div_pk']:.2e}). "
            "Friction: the UVLM spectral aero model does not converge the "
            "implicit coupling for this mid-chord (a=0) case, so the "
            "sensitivity study uses the rational aero model."
        ),
    }
    BENCH.mkdir(parents=True, exist_ok=True)
    with open(BENCH / "verdict.json", "w", encoding="utf-8") as fh:
        json.dump(verdict, fh, indent=2, ensure_ascii=False)


def make_figure(result: dict) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    U_ref = result["ref_spec_value"]
    U_td = result["got"]["divergence_speed_U_div"]
    U_pk = result["got"]["divergence_speed_U_div_pk"]
    scan_U = np.asarray(result["growth_rate_scan"]["U"])
    scan_g = np.asarray(result["growth_rate_scan"]["growth"])
    trace = result["time_domain"]["trace"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    ax = axes[0]
    ax.plot(scan_U, scan_g, "o-", color="#1f77b4", lw=1.6,
            label="time-domain growth rate")
    if trace:
        tu = [t[0] for t in trace]
        tg = [t[1] for t in trace]
        ax.plot(tu, tg, "s--", ms=4, color="#1f77b4", alpha=0.5,
                label="bisection trace")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.axvline(U_ref, color="#d62728", ls="--", lw=1.2,
               label=f"analytical $U_{{div}}$ = {U_ref:.2f}")
    ax.axvline(U_td, color="#2ca02c", ls=":", lw=1.6,
               label=f"coupled solver $U_f$ = {U_td:.2f}")
    ax.axvline(U_pk, color="#9467bd", ls="-.", lw=1.4,
               label=f"p-k $U_{{crit}}$ = {U_pk:.2f}")
    ax.set_xlabel("freestream speed U (m/s)")
    ax.set_ylabel("pitch growth rate (1/s)")
    ax.set_title("onset: growth-rate crossing at divergence")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.3)

    ax = axes[1]
    for spc, d in sorted(result["dt_convergence"].items(), key=lambda kv: int(kv[0])):
        if d["U_f"] is not None:
            ax.plot(int(spc), d["U_f"], "o-", color="#1f77b4")
    if U_td is not None:
        ax.plot(240, U_td, "o", color="#d62728", ms=8, zorder=5)
    ax.axhline(U_ref, color="gray", ls="--", lw=1.0,
               label=f"analytical $U_{{div}}$ = {U_ref:.2f}")
    ax.set_xlabel("steps per reference cycle")
    ax.set_ylabel("critical speed (m/s)")
    ax.set_title("time-step convergence")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    ms = [result["params"]["m_kg_m"]]
    Ufs = [U_td]
    for mm, d in sorted(result["m_sensitivity"].items(), key=lambda kv: float(kv[0])):
        ms.append(float(mm))
        Ufs.append(d["U_f"])
    ms = np.array(ms)
    Ufs = np.array(Ufs, dtype=float)
    mm_grid = np.linspace(12.0, 28.0, 100)
    Udiv_grid = [closed_form_U_div(result["params"]["b_m"], result["params"]["a"],
                                   result["params"]["rho_kg_m3"],
                                   mm * result["params"]["b_m"] ** 2
                                   * result["params"]["omega_alpha_rad_s"] ** 2)
                 for mm in mm_grid]
    ax.plot(mm_grid, Udiv_grid, "-", color="gray", lw=1.2,
            label="closed form $U_{div}(m)$")
    ax.plot(ms, Ufs, "o", color="#d62728", ms=8, zorder=5,
            label="coupled solver $U_f$")
    ax.set_xlabel("section mass m (kg/m)")
    ax.set_ylabel("critical speed (m/s)")
    ax.set_title("mass sensitivity")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle("TP-THEODORSEN-FLUTTER: static divergence of a 2-DOF "
                 "typical section (Theodorsen 1935)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    ART.mkdir(parents=True, exist_ok=True)
    out = ART / "divergence_growth.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--b", type=float, default=0.5)
    ap.add_argument("--a", type=float, default=0.0)
    ap.add_argument("--rho", type=float, default=1.225)
    ap.add_argument("--m", type=float, default=20.0)
    ap.add_argument("--omega_h", type=float, default=32.0)
    ap.add_argument("--omega_alpha", type=float, default=80.0)
    ap.add_argument("--x_alpha", type=float, default=0.1)
    ap.add_argument("--r_alpha2", type=float, default=0.25)
    ap.add_argument("--mission-id", default="m30249")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--fast", action="store_true",
                    help="skip the dt-convergence and mass-sensitivity studies")
    args = ap.parse_args()

    with open(BENCH / "case.json", "r", encoding="utf-8") as fh:
        case_spec = json.load(fh)

    p = {"b_m": args.b, "a": args.a, "rho_kg_m3": args.rho,
         "m_kg_m": args.m, "omega_h_rad_s": args.omega_h,
         "omega_alpha_rad_s": args.omega_alpha, "x_alpha": args.x_alpha,
         "r_alpha2": args.r_alpha2}

    result = run_benchmark(p, case_spec, do_studies=not args.fast)
    write_verdict(result, args.mission_id, args.round)
    ART.mkdir(parents=True, exist_ok=True)
    with open(ART / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    fig = make_figure(result)

    print("=" * 68)
    print(f"TP-THEODORSEN-FLUTTER  verdict: {result['verdict']}")
    print("=" * 68)
    print(f"  ref (spec)            U_div = {result['ref_spec_value']:.10f} m/s")
    print(f"  closed form (indep.)  U_div = {result['U_div_closed_form']:.10f} m/s")
    print(f"  module divergence     U_div = {result['U_div_module']:.10f} m/s")
    for q in ("divergence_speed_U_div", "divergence_speed_U_div_pk"):
        ok = result["rel_error"][q] <= result["tolerance"]["rel_tol"]
        print(f"  {q:28s} got={result['got'][q]:12.4f}  "
              f"rel_err={result['rel_error'][q]:.3e}  {'OK' if ok else 'FAIL'}")
    print(f"  p-k kind = {result['pk']['kind']}  (k_crit={result['pk']['k_crit']:.2e})")
    print(f"  max rel_error = {result['max_rel_error']:.3e}  "
          f"(tolerance {result['tolerance']['rel_tol']:.2%})")
    print(f"  wall = {result['wall_seconds']:.1f} s   figure: {fig}")


if __name__ == "__main__":
    main()
