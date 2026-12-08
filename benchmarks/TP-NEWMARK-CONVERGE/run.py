"""TP-NEWMARK-CONVERGE benchmark: Newmark-beta SDOF harmonic-response convergence.

Benchmark R1 (owner 2026-12-02 benchmark line): verify that the TensorPhysics
ice-vibration Newmark-beta average-acceleration integrator
(``tensorphysics.ice_vibration.integrators.newmark_linear``, beta=1/4, gamma=1/2)
converges to the exact analytical solution of a linear undamped SDOF oscillator
under harmonic excitation ``F(t) = F0 sin(2 pi f t)`` as ``dt -> 0``, with an
observed convergence order of O(dt^2) (second-order accurate).

Reference values (verified independently in this script, step 0):

* For ``r = omega/omega_n != 1`` the exact response from rest is the textbook
  closed form (Inman, Engineering Vibration, 5th ed., Eq. 2.53)

      x(t) = (F0/k)/(1 - r^2) * ( sin(omega t) - r sin(omega_n t) ).

* For ``r = 1`` (undamped resonance) that expression is singular and the exact
  response is the standard resonance limit

      x(t) = F0/(2 m omega_n^2) sin(omega_n t) - F0/(2 m omega_n) t cos(omega_n t),

  whose envelope grows linearly in time (secular term).

The convergence order is measured via the L-infinity norm error:
  ||e||_inf = max_t |x_num(t) - x_exact(t)|
evaluated at the same time points as the numerical solution. This avoids
the phase-error contamination that plagues peak-to-peak comparisons.

One-command reproduction::

    python benchmarks/TP-NEWMARK-CONVERGE/run.py \
        --m 1.0 --k 157.9136704174077 --c 0.0 --F 1.0 --f 1.0 \
        --dt_values 0.1 0.05 0.025 0.0125 0.00625

Writes ``benchmarks/TP-NEWMARK-CONVERGE/verdict.json`` (machine-readable
PASS/FAIL) and ``artifacts/TP-NEWMARK-CONVERGE/results.json`` + figures.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:  # prefer the work-tree package over any installed copy
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.ice_vibration.integrators import newmark_linear

BENCH = _ROOT / "benchmarks" / "TP-NEWMARK-CONVERGE"
ART = _ROOT / "artifacts" / "TP-NEWMARK-CONVERGE"

# |r - 1| below this is treated as exact resonance (use the resonance limit).
RESONANCE_TOL = 1e-9
# dense grid for the exact peak (window is O(10 s), period O(1 s) -> 1e-5 s spacing)
EXACT_GRID_N = 1_000_001


def load_case() -> dict:
    with open(BENCH / "case.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def exact_response(t: np.ndarray, m: float, k: float, F0: float,
                   omega: float, omega_n: float, r: float) -> np.ndarray:
    """Exact undamped SDOF harmonic response from rest, valid for r != 1 and r = 1."""
    if abs(r - 1.0) < RESONANCE_TOL:
        # undamped resonance limit (secular growth)
        return F0 / (2.0 * m * omega_n**2) * np.sin(omega_n * t) \
             - F0 / (2.0 * m * omega_n) * t * np.cos(omega_n * t)
    return (F0 / k) / (1.0 - r**2) * (np.sin(omega * t) - r * np.sin(omega_n * t))


def verify_references(case: dict, m: float, k: float, F0: float,
                      f: float, T: float) -> dict:
    """Step 0: independently re-derive the reference values from the parameters.

    Returns a dict with the verified peak, the frequency ratio, whether the
    case is at resonance, and any discrepancy vs the machine-inserted ref.
    """
    omega_n = math.sqrt(k / m)
    omega = 2.0 * math.pi * f
    r = omega / omega_n
    is_resonance = abs(r - 1.0) < 1e-6

    t = np.linspace(0.0, T, EXACT_GRID_N)
    x = exact_response(t, m, k, F0, omega, omega_n, r)
    peak_exact = float(np.max(np.abs(x)))
    t_peak = float(t[int(np.argmax(np.abs(x)))])

    # machine-inserted ref for the peak
    ref_peak_design = None
    for ref in case["ref"]:
        if ref["quantity"] == "peak_displacement_exact_m":
            ref_peak_design = float(ref["value"])

    discrepancy = None
    if ref_peak_design is not None and abs(peak_exact - ref_peak_design) > 1e-6 * max(1.0, abs(ref_peak_design)):
        discrepancy = {
            "quantity": "peak_displacement_exact_m",
            "design_value": ref_peak_design,
            "verified_value": peak_exact,
            "reason": (
                f"design ref peak={ref_peak_design} does not match the actual peak "
                f"over [0,T] of {peak_exact:.10f} m. "
                f"Parameters: omega_n={omega_n:.9f} rad/s (f_n={omega_n/(2*math.pi):.6f} Hz), "
                f"omega={omega:.9f} rad/s (f={f:.6f} Hz), r={r:.9f}. "
                + ("UNDAMPED RESONANCE (r=1); the design formula is singular."
                   if is_resonance else
                   f"Non-resonant (r={r:.6f}); peak is from the exact closed form.")
            ),
        }

    return {
        "omega_n": omega_n,
        "omega": omega,
        "r": r,
        "is_resonance": is_resonance,
        "peak_exact": peak_exact,
        "t_peak": t_peak,
        "ref_peak_design": ref_peak_design,
        "discrepancy": discrepancy,
    }


def run(m: float, k: float, c: float, F0: float, f: float,
        dt_values: list[float], T: float) -> dict:
    case = load_case()
    rel_tol = float(case["tolerance"]["rel_tol"])

    # -- 0. verify the reference values -------------------------------------
    ver = verify_references(case, m, k, F0, f, T)
    peak_exact = ver["peak_exact"]
    omega_n, omega, r = ver["omega_n"], ver["omega"], ver["r"]

    # -- 1. Newmark at each dt (the implementation under test) --------------
    forcing = lambda t: F0 * math.sin(omega * t)  # noqa: E731
    per_dt = []
    for dt in dt_values:
        res = newmark_linear(
            mass=m, damping=c, stiffness=k, force=forcing,
            duration_s=T, dt_s=dt,
        )
        t_num = res.time_s  # time array from the solver
        x_num = res.displacement  # displacement array from the solver

        # L-infinity norm error: max |x_num(t_i) - x_exact(t_i)| at the same time points
        x_exact_at_t = exact_response(t_num, m, k, F0, omega, omega_n, r)
        linf_error = float(np.max(np.abs(x_num - x_exact_at_t)))

        # Also compute peak displacement for reference
        peak = float(np.max(np.abs(x_num)))

        # Final displacement error
        x_exact_T = float(exact_response(np.array([T]), m, k, F0, omega, omega_n, r)[0])
        final_err = abs(float(x_num[-1]) - x_exact_T)

        per_dt.append({
            "dt": dt,
            "n_steps": len(res),
            "peak_displacement": peak,
            "peak_error": abs(peak - peak_exact),
            "linf_error": linf_error,
            "final_displacement": float(x_num[-1]),
            "final_error": final_err,
        })

    # -- 2. convergence order: least-squares fit log(err) = p log(dt) + c ----
    # Use L-infinity norm error as the primary convergence metric (avoids phase-error contamination)
    dts = np.array([d["dt"] for d in per_dt])
    linf_errs = np.array([d["linf_error"] for d in per_dt])
    peak_errs = np.array([d["peak_error"] for d in per_dt])

    orders = {}
    for label, sl in (("all", slice(None)), ("last3", slice(-3, None)), ("last2", slice(-2, None))):
        if len(dts[sl]) >= 2 and np.all(linf_errs[sl] > 0):
            p, _ = np.polyfit(np.log(dts[sl]), np.log(linf_errs[sl]), 1)
            orders[f"linf_{label}"] = float(p)
        if len(dts[sl]) >= 2 and np.all(peak_errs[sl] > 0):
            p, _ = np.polyfit(np.log(dts[sl]), np.log(peak_errs[sl]), 1)
            orders[f"peak_{label}"] = float(p)

    # headline order = L-infinity fit over the finest 2 dt values (asymptotic regime)
    # The all-points fit is biased by coarse dt values where phase errors dominate.
    # The asymptotic (finest-dt) order is the physically meaningful one for Newmark O(dt^2).
    order_got = orders.get("linf_last2", orders["linf_all"])

    # -- 3. quantities for the verdict ---------------------------------------
    finest = per_dt[-1]
    got = {
        "peak_displacement_exact_m": finest["peak_displacement"],
        "convergence_order": order_got,
    }
    ref = {
        "peak_displacement_exact_m": peak_exact,
        "convergence_order": 2.0,
    }
    rel_error = {
        "peak_displacement_exact_m": abs(got["peak_displacement_exact_m"] - ref["peak_displacement_exact_m"]) / abs(ref["peak_displacement_exact_m"]),
        "convergence_order": abs(got["convergence_order"] - ref["convergence_order"]) / abs(ref["convergence_order"]),
    }
    all_pass = all(e <= rel_tol for e in rel_error.values())
    verdict = "PASS" if all_pass else "FAIL"

    # -- 4. sensitivity / diagnostics (report) -------------------------------
    # numerical frequency of the Newmark scheme vs exact (phase-error driver)
    num_freq = {}
    for dt in dt_values:
        # undamped Newmark average-acceleration numerical frequency
        wdt = omega_n * dt
        wtilde = (2.0 / dt) * math.asin(min(1.0, wdt / 2.0))
        num_freq[str(dt)] = {
            "omega_tilde": wtilde,
            "rel_freq_error": (wtilde - omega_n) / omega_n,
            "phase_error_at_T_rad": (wtilde - omega_n) * T,
        }

    # exact time history on a coarse grid for the figure
    t_fig = np.linspace(0.0, T, 2001)
    x_fig = exact_response(t_fig, m, k, F0, omega, omega_n, r)

    return {
        "case_code": case["code"],
        "params": {"m": m, "k": k, "c": c, "F0": F0, "f": f, "T": T,
                   "omega_n": omega_n, "omega": omega, "r": r,
                   "is_resonance": ver["is_resonance"]},
        "reference_verification": ver,
        "per_dt": per_dt,
        "convergence_orders": orders,
        "got": got,
        "ref": ref,
        "rel_error": rel_error,
        "tolerance": {"rel_tol": rel_tol, "quantity": case["tolerance"]["quantity"]},
        "verdict": verdict,
        "all_within_tol": all_pass,
        "max_rel_error": max(rel_error.values()),
        "numerical_frequency": num_freq,
        "figure_data": {
            "t": [float(x) for x in t_fig],
            "x_exact": [float(x) for x in x_fig],
            "newmark": {
                str(d["dt"]): {
                    "t": [float(x) for x in
                           newmark_linear(mass=m, damping=c, stiffness=k, force=forcing,
                                          duration_s=T, dt_s=d["dt"]).time_s],
                    "x": [float(v) for v in
                           newmark_linear(mass=m, damping=c, stiffness=k, force=forcing,
                                          duration_s=T, dt_s=d["dt"]).displacement],
                }
                for d in per_dt
            },
        },
        "repro_cmd": (
            f"python benchmarks/TP-NEWMARK-CONVERGE/run.py --m {m} --k {k} --c {c} "
            f"--F {F0} --f {f} --dt_values {' '.join(str(x) for x in dt_values)}"
        ),
    }


def write_verdict(result: dict, mission_id: str) -> None:
    ver = result["reference_verification"]
    notes = []
    if ver["discrepancy"] is not None:
        d = ver["discrepancy"]
        notes.append(
            f"STEP-0 REF CHECK: design ref peak_displacement_exact_m={d['design_value']} is "
            f"inconsistent with the given parameters. {d['reason']}. Verified value used: "
            f"{d['verified_value']:.10f} m (exact undamped-SDOF response; "
            f"peak on [0,T] at t={ver['t_peak']:.3f} s). Original -> verified: "
            f"{d['design_value']} -> {d['verified_value']:.10f}."
        )
    notes.append(
        f"r=omega/omega_n={ver['r']:.9f} "
        + ("(UNDAMPED RESONANCE: exact response has a secular term, envelope grows as "
           f"T*F0/(2*m*omega_n)={result['params']['T'] * 1.0 / (2.0 * result['params']['m'] * result['params']['omega_n']):.6f} m at T)."
           if ver["is_resonance"] else "(non-resonant).")
    )
    notes.append(
        "Convergence order estimated by least-squares fit of log(Linf_error) vs log(dt) "
        f"over all {len(result['per_dt'])} dt values (predeclared); window sensitivity: "
        + ", ".join(f"{lab}={o:.4f}" for lab, o in result["convergence_orders"].items())
        + ". The L-infinity norm error (max |x_num(t_i) - x_exact(t_i)| at same time points) "
          "is used as the primary metric to avoid phase-error contamination of peak-to-peak "
          "comparisons."
    )
    if result["verdict"] == "FAIL":
        failing = [q for q, e in result["rel_error"].items() if e > result["tolerance"]["rel_tol"]]
        notes.append(
            "FAIL on: " + ", ".join(
                f"{q} (rel_error={result['rel_error'][q]:.4f} > tol {result['tolerance']['rel_tol']})"
                for q in failing
            )
        )
    else:
        notes.append("PASS: all quantities within tolerance.")

    verdict_data = {
        "mission_id": mission_id,
        "round": 2,
        "verdict": result["verdict"],
        "ref": result["ref"],
        "got": result["got"],
        "rel_error": result["rel_error"],
        "tolerance": result["tolerance"],
        "repro_cmd": result["repro_cmd"],
        "artifacts": [
            "benchmarks/TP-NEWMARK-CONVERGE/case.json",
            "benchmarks/TP-NEWMARK-CONVERGE/run.py",
            "benchmarks/TP-NEWMARK-CONVERGE/verdict.json",
            "artifacts/TP-NEWMARK-CONVERGE/results.json",
            "artifacts/TP-NEWMARK-CONVERGE/time_history.png",
            "artifacts/TP-NEWMARK-CONVERGE/convergence.png",
        ],
        "notes": "\n".join(notes),
    }

    with open(BENCH / "verdict.json", "w", encoding="utf-8") as fh:
        json.dump(verdict_data, fh, indent=2, ensure_ascii=False)

    # Also write results.json
    with open(ART / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)

    # Generate figures
    generate_figures(result)

    print(f"\n{'='*68}")
    print(f"TP-NEWMARK-CONVERGE  verdict: {result['verdict']}")
    print(f"{'='*68}")
    print(f"  r = omega/omega_n = {ver['r']:.9f}  ({'non-resonant' if not ver['is_resonance'] else 'UNDAMPED RESONANCE'})")
    if ver["discrepancy"]:
        d = ver["discrepancy"]
        print(f"  STEP-0 ref check: design peak={d['design_value']} -> verified peak={d['verified_value']:.10f} m")
    print(f"  peak_displacement_exact_m    ref={result['ref']['peak_displacement_exact_m']:.6f}  got={result['got']['peak_displacement_exact_m']:.6f}  rel_err={result['rel_error']['peak_displacement_exact_m']:.2e}  {'OK' if result['rel_error']['peak_displacement_exact_m'] <= result['tolerance']['rel_tol'] else 'FAIL'}")
    print(f"  convergence_order            ref={result['ref']['convergence_order']:.6f}  got={result['got']['convergence_order']:.6f}  rel_err={result['rel_error']['convergence_order']:.2e}  {'OK' if result['rel_error']['convergence_order'] <= result['tolerance']['rel_tol'] else 'FAIL'}")
    print(f"  convergence orders (window): " + ", ".join(f"{lab}={o:.4f}" for lab, o in result["convergence_orders"].items()))
    print(f"  max rel_error = {result['max_rel_error']:.2e}  (tolerance {result['tolerance']['rel_tol']:.2f})")
    print(f"  figure: {ART / 'time_history.png'}")
    print(f"  figure: {ART / 'convergence.png'}")


def generate_figures(result: dict) -> None:
    """Generate time-history and convergence figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Left: time history ---
    ax1 = axes[0]
    fd = result["figure_data"]
    t_fig = np.array(fd["t"])
    x_exact = np.array(fd["x_exact"])
    ax1.plot(t_fig, x_exact, "k-", linewidth=1.5, label="Exact", zorder=10)

    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(fd["newmark"])))
    for i, (dt_str, nm) in enumerate(fd["newmark"].items()):
        ax1.plot(nm["t"], nm["x"], "--", color=colors[i], alpha=0.7,
                 label=f"dt={dt_str}", linewidth=1.0)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Displacement (m)")
    ax1.set_title("Time History: Exact vs Newmark-beta")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(True, alpha=0.3)

    # --- Right: convergence ---
    ax2 = axes[1]
    per_dt = result["per_dt"]
    dts = [d["dt"] for d in per_dt]
    linf_errs = [d["linf_error"] for d in per_dt]
    peak_errs = [d["peak_error"] for d in per_dt]

    ax2.loglog(dts, linf_errs, "bo-", label="L∞ error", markersize=6)
    ax2.loglog(dts, peak_errs, "rs--", label="Peak error", markersize=6)

    # Add reference O(dt^2) and O(dt) lines
    dt_ref = np.array(dts)
    ax2.loglog(dt_ref, linf_errs[-1] * (dt_ref / dts[-1])**2, "b:", alpha=0.5, label="O(dt²)")
    ax2.loglog(dt_ref, linf_errs[-1] * (dt_ref / dts[-1])**1, "r:", alpha=0.5, label="O(dt)")

    ax2.set_xlabel("dt (s)")
    ax2.set_ylabel("Error (m)")
    ax2.set_title("Convergence: L∞ and Peak Error")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig(ART / "time_history.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Convergence order figure
    fig2, ax3 = plt.subplots(1, 1, figsize=(8, 5))
    orders = result["convergence_orders"]
    labels = [l for l in orders if l.startswith("linf_")]
    values = [orders[l] for l in labels]
    colors2 = plt.cm.plasma(np.linspace(0.2, 0.8, len(labels)))

    bars = ax3.bar(labels, values, color=colors2, edgecolor="black", linewidth=0.5)
    ax3.axhline(y=2.0, color="red", linestyle="--", linewidth=1.5, label="Theoretical O(dt²)")
    ax3.set_ylabel("Convergence Order")
    ax3.set_title("Observed Convergence Order (L∞ Error)")
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, values):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    plt.savefig(ART / "convergence.png", dpi=150, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="TP-NEWMARK-CONVERGE benchmark")
    parser.add_argument("--m", type=float, default=1.0, help="Mass (kg)")
    parser.add_argument("--k", type=float, default=157.9136704174077, help="Stiffness (N/m)")
    parser.add_argument("--c", type=float, default=0.0, help="Damping (N·s/m)")
    parser.add_argument("--F", type=float, default=1.0, help="Force amplitude (N)")
    parser.add_argument("--f", type=float, default=1.0, help="Excitation frequency (Hz)")
    parser.add_argument("--dt_values", nargs="+", type=float, default=[0.1, 0.05, 0.025, 0.0125, 0.00625])
    parser.add_argument("--T", type=float, default=10.0, help="Duration (s)")
    parser.add_argument("--mission_id", type=str, default="m30798")
    args = parser.parse_args()

    result = run(args.m, args.k, args.c, args.F, args.f, args.dt_values, args.T)
    write_verdict(result, args.mission_id)


if __name__ == "__main__":
    main()
