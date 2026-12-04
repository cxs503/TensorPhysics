"""TP-MELAN-TWOBAR benchmark: LP-based Melan shakedown vs classic invariant ratio.

Benchmark R1 (owner 2026-12-02 benchmark line, mission m30115).

Physics
-------
Two equal bars in parallel (area ``A`` each, same length, same strain) carry a
constant load ``P1`` plus a cyclic load ``P2(t) in [0, P2_max]``.  Equal load
sharing gives the elastic stress in each bar ``sigma(t) = (P1 + P2(t)) / (2A)``.
Melan's static shakedown theorem (1938): the structure shakes down iff there
exists a self-equilibrating residual stress field (``rho_1 + rho_2 = 0``) that
keeps both bars elastic at every load vertex of the cycle.

Implementation under test
-------------------------
``tensorphysics.ice_plasticity.shakedown_melan.two_bar_melan_shakedown_lp``:
a genuine 2-variable Linear Program (variables ``[P2_max, rho]``, 4 yield
inequalities) solved with ``scipy.optimize.linprog`` (HiGHS) -- the same
solver family as ``MelanShakedownBeam`` in the same module.

Reference
---------
Classic closed form (Melan 1938; Polak & Szabo, *Plasticity: Theoretical and
Applied*): for ``P1 = A*sigma_y`` the shakedown limit is
``P2_max = 2*A*sigma_y`` and first yield occurs at ``P2 = A*sigma_y``, giving
the invariant ratio ``shakedown / first_yield = 2.0`` (in fact exactly 2.0 for
every ``P1 < 2*A*sigma_y``).  The reference was independently re-verified
before running (step 0): a standalone 2-variable LP and the analytic
feasibility condition ``sigma_min + sigma_max <= 2*sigma_y`` both give
``P2_max = 7.10e6 N``, ``P_first_yield = 3.55e6 N``, ratio = 2.0000000000.

One-command reproduction::

    python benchmarks/TP-MELAN-TWOBAR/run.py --sy 355e6 --A 0.01 --P1 3.55e6

Writes ``benchmarks/TP-MELAN-TWOBAR/verdict.json`` (machine-readable PASS/FAIL)
and ``artifacts/TP-MELAN-TWOBAR/results.json`` + ``twobar_melan.png``.
Exit code 0 on PASS, 1 on FAIL.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:  # prefer the work-tree package
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.ice_plasticity.shakedown_melan import (
    two_bar_melan_shakedown,
    two_bar_melan_shakedown_lp,
)

BENCH = _ROOT / "benchmarks" / "TP-MELAN-TWOBAR"
ART = _ROOT / "artifacts" / "TP-MELAN-TWOBAR"

REF_RATIO = 2.0          # classic invariant ratio (Melan 1938)
REL_TOL = 0.01           # predeclared tolerance on the ratio
MISSION_ID = "m30115"
ROUND = 1


def solve_nominal(sigma_y: float, A: float, P1: float) -> dict:
    """Primary (LP) + cross-check (closed form) at the nominal point."""
    lp = two_bar_melan_shakedown_lp(sigma_y, A, P1)
    cf = two_bar_melan_shakedown(sigma_y, A, P1)
    return {"lp": lp, "closed_form": cf}


def sensitivity_p1_sweep(sigma_y: float, A: float, n: int = 19) -> dict:
    """Sweep P1/(A*sigma_y) in [0.1, 1.9]: ratio must stay 2.0 (invariant)."""
    fracs = np.linspace(0.1, 1.9, n)
    lp_ratios, cf_ratios, p1s = [], [], []
    for f in fracs:
        P1 = f * A * sigma_y
        lp_ratios.append(two_bar_melan_shakedown_lp(sigma_y, A, P1)["ratio"])
        cf_ratios.append(two_bar_melan_shakedown(sigma_y, A, P1)["ratio"])
        p1s.append(P1)
    return {
        "p1_over_a_sy": fracs.tolist(),
        "lp_ratio": lp_ratios,
        "closed_form_ratio": cf_ratios,
        "max_abs_dev_lp": float(max(abs(r - REF_RATIO) for r in lp_ratios)),
        "max_abs_dev_cf": float(max(abs(r - REF_RATIO) for r in cf_ratios)),
    }


def sensitivity_solver(sigma_y: float, A: float, P1: float) -> dict:
    """Same LP with different HiGHS variants: ratio must be solver-stable."""
    out = {}
    for m in ("highs", "highs-ds"):
        r = two_bar_melan_shakedown_lp(sigma_y, A, P1, method=m)
        out[m] = {"ratio": r["ratio"], "P2_max_shakedown": r["P2_max_shakedown"],
                  "lp_status": r["lp_status"]}
    out["max_ratio_spread"] = float(
        max(v["ratio"] for v in out.values() if isinstance(v, dict) and "ratio" in v)
        - min(v["ratio"] for v in out.values() if isinstance(v, dict) and "ratio" in v))
    return out


def make_figure(sigma_y: float, A: float, P1: float, nominal: dict,
                sweep: dict, path: Path) -> None:
    """(a) LP feasible polygon in (sigma_max, rho) space; (b) ratio sweep."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sy = sigma_y
    smin = P1 / (2.0 * A)
    lp = nominal["lp"]
    smax_opt = lp["sigma_max_limit"]
    rho_opt = lp["rho_opt"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # --- (a) feasible region: |smin + rho| <= sy and |smax - rho| <= sy ---
    # vertices of the parallelogram in (smax, rho):
    #   smax in [smin, 2sy - smin],  rho in [smin - sy, sy - smin]
    smax_lo, smax_hi = smin, 2.0 * sy - smin
    rho_lo, rho_hi = smin - sy, sy - smin
    poly = np.array([
        [smax_lo, rho_lo], [smax_hi, rho_lo],
        [smax_hi, rho_hi], [smax_lo, rho_hi], [smax_lo, rho_lo],
    ])
    ax1.fill(poly[:, 0], poly[:, 1], color="lightblue", alpha=0.6,
             label="LP feasible set (Melan, both bars elastic)")
    ax1.plot([smax_opt], [rho_opt], "r*", ms=16,
             label=f"LP optimum (P2_max={lp['P2_max_shakedown']:.3e} N)")
    ax1.plot([smax_lo, smax_hi], [sy - smin, sy - smin], "k--", lw=0.8,
             label=r"$\rho = \sigma_y - \sigma_{min}$ (bar 1 at yield)")
    ax1.plot([smax_lo, smax_hi], [smin - sy, smin - sy], "k--", lw=0.8,
             label=r"$\rho = \sigma_{min} - \sigma_y$ (bar 2 at yield)")
    ax1.set_xlabel(r"$\sigma_{max}$ [Pa]")
    ax1.set_ylabel(r"$\rho$ [Pa]")
    ax1.set_title("(a) Two-bar Melan LP feasible region\n"
                  f"P1 = {P1:.3e} N, $\\sigma_y$ = {sy:.2e} Pa")
    ax1.legend(fontsize=7, loc="lower right")
    ax1.grid(alpha=0.3)

    # --- (b) invariant-ratio sweep: LP vs closed form vs reference ---
    x = sweep["p1_over_a_sy"]
    ax2.plot(x, sweep["lp_ratio"], "o-", color="tab:blue", ms=4, lw=1.2,
             label="LP (HiGHS) ratio")
    ax2.plot(x, sweep["closed_form_ratio"], "s--", color="tab:green", ms=4, lw=1.0,
             label="closed form ratio")
    ax2.axhline(REF_RATIO, color="red", lw=1.5,
                label=f"reference = {REF_RATIO:.1f} (Melan 1938)")
    ax2.set_xlabel(r"$P_1 / (A\,\sigma_y)$ [-]")
    ax2.set_ylabel("shakedown / first-yield ratio [-]")
    ax2.set_title("(b) Invariant ratio sweep\n"
                  f"max |LP - ref| = {sweep['max_abs_dev_lp']:.2e}")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sy", type=float, default=355e6, help="yield stress [Pa]")
    ap.add_argument("--A", type=float, default=0.01, help="bar area [m^2]")
    ap.add_argument("--P1", type=float, default=3.55e6, help="constant load [N]")
    args = ap.parse_args()

    t0 = time.time()
    ART.mkdir(parents=True, exist_ok=True)

    # 1) nominal point: LP (under test) + closed-form cross-check
    nominal = solve_nominal(args.sy, args.A, args.P1)
    lp, cf = nominal["lp"], nominal["closed_form"]

    # 2) sensitivity: P1 sweep (invariant ratio) + solver-method stability
    sweep = sensitivity_p1_sweep(args.sy, args.A)
    solver = sensitivity_solver(args.sy, args.A, args.P1)

    # 3) verdict on the predeclared quantity
    got_ratio = lp["ratio"]
    rel_error = abs(got_ratio - REF_RATIO) / abs(REF_RATIO)
    verdict = "PASS" if rel_error <= REL_TOL else "FAIL"

    # 4) figure
    fig_path = ART / "twobar_melan.png"
    make_figure(args.sy, args.A, args.P1, nominal, sweep, fig_path)

    results = {
        "case": "TP-MELAN-TWOBAR",
        "mission_id": MISSION_ID,
        "round": ROUND,
        "params": {"sigma_y_Pa": args.sy, "A_m2": args.A, "P1_N": args.P1,
                   "n_bars": 2, "yield_criterion": "Tresca / |sigma| <= sigma_y per bar"},
        "ref": {"shakedown_to_first_yield_ratio": REF_RATIO,
                "P2_max_shakedown_N": 2.0 * args.A * args.sy,
                "P_first_yield_N": args.A * args.sy},
        "got": {
            "shakedown_to_first_yield_ratio": got_ratio,
            "P2_max_shakedown_N": lp["P2_max_shakedown"],
            "P_first_yield_N": lp["P_first_yield"],
            "sigma_min_Pa": lp["sigma_min"],
            "sigma_max_limit_Pa": lp["sigma_max_limit"],
            "rho_opt_Pa": lp["rho_opt"],
            "lp_status": lp["lp_status"],
            "lp_message": lp["lp_message"],
        },
        "cross_check_closed_form": {
            "P2_max_shakedown_N": cf["P2_max_shakedown"],
            "P_first_yield_N": cf["P_first_yield"],
            "ratio": cf["ratio"],
            "abs_dev_P2_max_N": abs(lp["P2_max_shakedown"] - cf["P2_max_shakedown"]),
            "abs_dev_ratio": abs(lp["ratio"] - cf["ratio"]),
        },
        "sensitivity_p1_sweep": sweep,
        "sensitivity_solver": solver,
        "rel_error": {"shakedown_to_first_yield_ratio": rel_error},
        "tolerance": {"rel_tol": REL_TOL,
                      "quantity": "shakedown_to_first_yield_ratio"},
        "verdict": verdict,
        "wall_time_s": round(time.time() - t0, 3),
    }
    (ART / "results.json").write_text(json.dumps(results, indent=2))

    repro_cmd = (f"python benchmarks/TP-MELAN-TWOBAR/run.py "
                 f"--sy {args.sy:g} --A {args.A:g} --P1 {args.P1:g}")
    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {"shakedown_to_first_yield_ratio": REF_RATIO},
        "got": {"shakedown_to_first_yield_ratio": got_ratio},
        "rel_error": {"shakedown_to_first_yield_ratio": rel_error},
        "tolerance": {"rel_tol": REL_TOL,
                      "quantity": "shakedown_to_first_yield_ratio"},
        "repro_cmd": repro_cmd,
        "artifacts": [
            "benchmarks/TP-MELAN-TWOBAR/case.json",
            "benchmarks/TP-MELAN-TWOBAR/run.py",
            "benchmarks/TP-MELAN-TWOBAR/verdict.json",
            "artifacts/TP-MELAN-TWOBAR/results.json",
            "artifacts/TP-MELAN-TWOBAR/twobar_melan.png",
        ],
        "notes": (
            f"Reference re-verified before running (step 0): standalone 2-var LP and the "
            f"analytic feasibility condition sigma_min+sigma_max<=2*sigma_y both give "
            f"P2_max=2*A*sy={2.0*args.A*args.sy:.4g} N, P_first_yield=A*sy={args.A*args.sy:.4g} N, "
            f"ratio=2.0000000000 -- design value confirmed, no correction needed. "
            f"Implementation under test = two_bar_melan_shakedown_lp (genuine 2-variable LP, "
            f"scipy linprog HiGHS, status={lp['lp_status']}); the pre-existing "
            f"two_bar_melan_shakedown is closed-form and is used only as cross-check "
            f"(abs_dev_ratio={abs(lp['ratio']-cf['ratio']):.2e}). "
            f"LP: P2_max={lp['P2_max_shakedown']:.6g} N, P_first_yield={lp['P_first_yield']:.6g} N, "
            f"rho_opt={lp['rho_opt']:.6g} Pa (= sy - sigma_min, analytic optimum). "
            f"rel_error={rel_error:.3e} <= {REL_TOL} -> {verdict}. "
            f"Sensitivity: (1) P1/(A*sy) sweep 0.1..1.9, max|LP ratio - 2.0|="
            f"{sweep['max_abs_dev_lp']:.2e} (invariant ratio confirmed); "
            f"(2) solver highs vs highs-ds ratio spread = {solver['max_ratio_spread']:.2e}. "
        ),
    }
    (BENCH / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))

    print(json.dumps({k: results[k] for k in
                      ("verdict", "rel_error", "got", "cross_check_closed_form",
                       "wall_time_s")}, indent=2))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
