#!/usr/bin/env python3
"""TP-COWPER-SYM-AMP — Cowper-Symonds rate-dependent flow stress.

Benchmark: rate-dependent von Mises (J2) plasticity under constant
strain-rate uniaxial tension.  The *numerical* side is the 1-D rate-dependent
J2 radial return map of :mod:`tensorphysics.plasticity.cowper_symonds`
(:class:`RateDependentJ2`), in which the Cowper-Symonds overstress factor is
evaluated on the *plastic* strain rate of the same step (self-consistent).
The *reference* side is the closed-form steady-state flow stress

    sigma_ss = (sigma_0 + H*eps_p) * [1 + (eps_p_dot/D)^(1/p)],
    eps_p_dot = eps_dot / (1 + H/E),

which for H = 0 reduces to the textbook ``sigma_0 * (1 + (eps_dot/D)^(1/p))``.

One-click reproduction (writes results.json + verdict.json + figure):

    python benchmarks/TP-COWPER-SYM-AMP/run.py \
        --E 2.1e11 --sigma-0 2.35e8 --D 40.4 --p 5 \
        --eps-dot 100 --strain-max 0.05 --n-steps 1000

Every number in results.json / verdict.json is machine-written by this script
(zero hand-copy).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _c in (_REPO / "src", _REPO):
    if str(_c) not in sys.path:
        sys.path.insert(0, str(_c))

import numpy as np  # noqa: E402

from tensorphysics.plasticity.cowper_symonds import (  # noqa: E402
    CowperSymonds,
    RateDependentJ2,
    analytic_uniaxial_flow_stress,
)

MISSION_ID = 29984
ROUND = 1
CASE = _HERE / "case.json"
RESULTS = _HERE / "results.json"
VERDICT = _HERE / "verdict.json"
FIG = _HERE / "cowper_sym_amp.png"


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def run_case(E, sigma_0, D, p, eps_dot, strain_max, n_steps, H=0.0):
    """Run the J2 return-map integration and the closed-form reference."""
    cs = CowperSymonds(D=D, p=p)
    mat = RateDependentJ2(youngs_modulus=E, sigma_0=sigma_0, hardening=H, cs=cs)
    resp = mat.uniaxial_tension_constant_rate(eps_dot, strain_max, n_steps)

    got = resp.final_stress
    # closed form at the *final* plastic strain (steady state)
    ref_closed = analytic_uniaxial_flow_stress(
        eps_p=resp.plastic_strain[-1],
        total_strain_rate=eps_dot,
        sigma_0=sigma_0,
        hardening=H,
        youngs_modulus=E,
        cs=cs,
    )
    # textbook limit H=0: sigma_0 * A(eps_dot)
    ref_textbook = sigma_0 * cs.amplification(eps_dot)
    rel_error = abs(got - ref_closed) / abs(ref_closed)
    return {
        "response": resp,
        "got": got,
        "ref_closed": ref_closed,
        "ref_textbook": ref_textbook,
        "rel_error": rel_error,
        "final_plastic_strain": float(resp.plastic_strain[-1]),
        "final_plastic_rate": resp.final_plastic_strain_rate,
        "yield_step": int(np.argmax(resp.stress > sigma_0 * cs.amplification(eps_dot) * 0.999999)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--E", type=float, default=2.1e11, help="Young's modulus [Pa]")
    ap.add_argument("--sigma-0", type=float, default=2.35e8, help="quasi-static yield stress [Pa]")
    ap.add_argument("--D", type=float, default=40.4, help="Cowper-Symonds D [s^-1]")
    ap.add_argument("--p", type=float, default=5.0, help="Cowper-Symonds p [-]")
    ap.add_argument("--eps-dot", type=float, default=100.0, help="total strain rate [s^-1]")
    ap.add_argument("--strain-max", type=float, default=0.05, help="end strain [-]")
    ap.add_argument("--n-steps", type=int, default=1000, help="time steps")
    ap.add_argument("--H", type=float, default=0.0, help="hardening modulus [Pa]")
    ap.add_argument("--ref", type=float, default=None,
                    help="spec reference value [Pa] (default: closed form)")
    ap.add_argument("--rel-tol", type=float, default=0.02)
    args = ap.parse_args()

    t0 = time.time()
    case = json.loads(CASE.read_text())
    ref_spec = args.ref if args.ref is not None else case["ref"][0]["value"]

    # ---- primary case ------------------------------------------------------
    r = run_case(args.E, args.sigma_0, args.D, args.p, args.eps_dot,
                 args.strain_max, args.n_steps, args.H)
    rel_error = abs(r["got"] - ref_spec) / abs(ref_spec)
    verdict = "PASS" if rel_error <= args.rel_tol else "FAIL"

    # ---- convergence study (n_steps) --------------------------------------
    conv = []
    for n in (250, 500, 1000, 2000):
        rc = run_case(args.E, args.sigma_0, args.D, args.p, args.eps_dot,
                      args.strain_max, n, args.H)
        conv.append({
            "n_steps": n,
            "final_stress_Pa": rc["got"],
            "rel_error_vs_ref": abs(rc["got"] - ref_spec) / abs(ref_spec),
        })

    # ---- sensitivity study (strain rate) ----------------------------------
    sens = []
    for rate in (10.0, 100.0, 1000.0):
        rs = run_case(args.E, args.sigma_0, args.D, args.p, rate,
                      args.strain_max, args.n_steps, args.H)
        sens.append({
            "eps_dot_s": rate,
            "final_stress_Pa": rs["got"],
            "closed_form_Pa": rs["ref_closed"],
            "rel_error": rs["rel_error"],
            "amplification": rs["got"] / args.sigma_0,
        })

    results = {
        "case": case["code"],
        "title": case["title"],
        "solver": case["solver"],
        "params": {
            "E_Pa": args.E, "sigma_0_Pa": args.sigma_0, "H_Pa": args.H,
            "D_s": args.D, "p": args.p, "eps_dot_s": args.eps_dot,
            "strain_max": args.strain_max, "n_steps": args.n_steps,
        },
        "primary": {
            "got_steady_state_flow_stress_Pa": r["got"],
            "ref_spec_Pa": ref_spec,
            "ref_closed_form_Pa": r["ref_closed"],
            "ref_textbook_H0_Pa": r["ref_textbook"],
            "rel_error": rel_error,
            "rel_error_vs_closed_form": r["rel_error"],
            "final_plastic_strain": r["final_plastic_strain"],
            "final_plastic_strain_rate_s": r["final_plastic_rate"],
            "yield_step": r["yield_step"],
        },
        "convergence_n_steps": conv,
        "sensitivity_eps_dot": sens,
        "tolerance": {"rel_tol": args.rel_tol, "quantity": "steady-state flow stress"},
        "verdict": verdict,
        "runner": {
            "script": "benchmarks/TP-COWPER-SYM-AMP/run.py",
            "elapsed_s": round(time.time() - t0, 2),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
    }
    RESULTS.write_text(json.dumps(results, indent=2, default=_json_default))

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {
            "steady_state_flow_stress_Pa": ref_spec,
            "source": case["ref"][0]["source"],
            "locator": case["ref"][0]["locator"],
        },
        "got": {
            "steady_state_flow_stress_Pa": r["got"],
            "method": "RateDependentJ2 return map, final stress at strain_max",
        },
        "rel_error": {"steady_state_flow_stress": rel_error},
        "tolerance": {"rel_tol": args.rel_tol, "quantity": "steady-state flow stress"},
        "repro_cmd": (
            "python benchmarks/TP-COWPER-SYM-AMP/run.py --E 2.1e11 --sigma-0 2.35e8 "
            "--D 40.4 --p 5 --eps-dot 100 --strain-max 0.05 --n-steps 1000"
        ),
        "artifacts": [
            "benchmarks/TP-COWPER-SYM-AMP/case.json",
            "benchmarks/TP-COWPER-SYM-AMP/run.py",
            "benchmarks/TP-COWPER-SYM-AMP/results.json",
            "benchmarks/TP-COWPER-SYM-AMP/cowper_sym_amp.png",
        ],
        "notes": (
            "ref independently re-verified: sigma_0*(1+(eps_dot/D)^(1/p)) = "
            f"{r['ref_textbook']:.6f} Pa (rel_diff vs spec = "
            f"{abs(r['ref_textbook']-ref_spec)/ref_spec:.3e}). "
            f"Return-map final stress {r['got']:.3f} Pa vs closed form "
            f"{r['ref_closed']:.3f} Pa (rel {r['rel_error']:.3e}). "
            f"Convergence: rel_error at n=250/500/1000/2000 = "
            + "/".join(f"{c['rel_error_vs_ref']:.2e}" for c in conv)
            + ". Sensitivity: rate sweep 10/100/1000 s^-1 all match closed form "
            + "(max rel " + f"{max(s['rel_error'] for s in sens):.2e})."
        ),
    }
    VERDICT.write_text(json.dumps(verdict_doc, indent=2, default=_json_default))

    # ---- figure ------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        resp = r["response"]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        ax = axes[0]
        ax.plot(resp.strain * 1e3, resp.stress / 1e6, lw=2, color="tab:blue",
                label="J2 return map (this work)")
        ax.axhline(ref_spec / 1e6, color="tab:red", ls="--", lw=1.5,
                   label=f"closed form {ref_spec/1e6:.1f} MPa")
        ax.axhline(args.sigma_0 / 1e6, color="gray", ls=":", lw=1.2,
                   label=f"$\\sigma_0$ = {args.sigma_0/1e6:.0f} MPa")
        ax.set_xlabel("strain [m/m] (x1e-3)")
        ax.set_ylabel("axial stress [MPa]")
        ax.set_title(f"uniaxial tension, strain rate = {args.eps_dot:.0f} s$^{{-1}}$")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        ax = axes[1]
        ax.semilogx([c["n_steps"] for c in conv],
                    [c["rel_error_vs_ref"] for c in conv], "o-", lw=2,
                    color="tab:green")
        ax.axhline(args.rel_tol, color="tab:red", ls="--", lw=1.2,
                   label=f"tol {args.rel_tol}")
        ax.set_xlabel("n_steps")
        ax.set_ylabel("rel. error of steady-state stress")
        ax.set_title("convergence in time steps")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")

        ax = axes[2]
        rates = [s["eps_dot_s"] for s in sens]
        ax.semilogx(rates, [s["final_stress_Pa"] / 1e6 for s in sens], "o-",
                    lw=2, color="tab:blue", label="J2 return map")
        ax.semilogx(rates, [s["closed_form_Pa"] / 1e6 for s in sens], "s--",
                    lw=1.5, color="tab:red", label="closed form")
        ax.set_xlabel("strain rate [s$^{-1}$]")
        ax.set_ylabel("steady-state flow stress [MPa]")
        ax.set_title("rate sensitivity (D=40.4, p=5)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")

        fig.suptitle("TP-COWPER-SYM-AMP: Cowper-Symonds flow stress, J2 return map vs closed form",
                     fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(FIG, dpi=140)
        plt.close(fig)
    except Exception as exc:  # figure is not verdict-critical
        print(f"WARNING: figure generation failed: {exc!r}", file=sys.stderr)

    print(f"verdict: {verdict}")
    print(f"  got  = {r['got']:.6f} Pa")
    print(f"  ref  = {ref_spec:.6f} Pa")
    print(f"  rel  = {rel_error:.3e}  (tol {args.rel_tol})")
    print(f"  convergence rel_err: " +
          ", ".join(f"n={c['n_steps']}:{c['rel_error_vs_ref']:.2e}" for c in conv))
    print(f"artifacts: {RESULTS.name}, {VERDICT.name}, {FIG.name}")
    return 0 if verdict == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
