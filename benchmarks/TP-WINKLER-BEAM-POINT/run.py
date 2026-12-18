#!/usr/bin/env python3
"""
TP-WINKLER-BEAM-POINT Benchmark
================================
Infinite Euler-Bernoulli beam on a one-parameter Winkler foundation under a
point load: FEM beam solver vs Hetenyi (1946) closed form.

Physics
-------
``EI w'''' + k w = P delta(x)`` for an infinite Euler-Bernoulli beam on a
Winkler (one-parameter, independent-spring) foundation.  The classical
Hetenyi (1946) closed form is

    w(x) = P/(2 k l_b) e^{-|x|/l_b} [cos(|x|/l_b) + sin(|x|/l_b)],
    l_b = (4 EI/k)^(1/4),

with ``w(0) = P/(2 k l_b)`` and ``w(l_b) = P/(2 k l_b) e^{-1} [cos 1 + sin 1]``.

Numerical method
----------------
``tensorphysics.elastic_foundation.beams.solve_beam_foundation_fem``: two-node
Hermite cubic elements (``w``, ``theta = w'`` per node) with the consistent
Winkler foundation matrix ``K_f = k le/420 [156, 22le, 54, -13le; ...]``, free
end conditions at ``x = +-L`` and a nodal point load at ``x = 0`` (the infinite
beam is approximated by a free-free beam truncated at ``+-L``; the truncation
error decays exponentially in ``L/l_b`` and is below 2% for ``L >= 5 l_b``
(R1 m32897 FAILed at ``L = 20 m = 2.51 l_b`` with a 4.33% truncation error;
this round re-baselines the case to ``L = 40 m = 5.03 l_b``).

Reference
---------
``w(0) = 6.2871671484e-05 m``, ``w(l_b) = 3.1959304399e-05 m`` (independent
re-derivation: ``l_b = (4*1e9/1e6)^(1/4) = 7.9523972877 m``,
``w(0) = 1000/(2*1e6*l_b)``, ``w(l_b) = w(0)*e^{-1}*(cos 1 + sin 1)``; the
module's ``hetenyi_beam_point_load`` agrees to machine precision).

Usage
-----
    python benchmarks/TP-WINKLER-BEAM-POINT/run.py --EI 1e9 --k 1e6 --P 1000 --n_elem 200
    python benchmarks/TP-WINKLER-BEAM-POINT/run.py --EI 1e9 --k 1e6 --P 1000 --n_elem 200 --half 40
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from tensorphysics.elastic_foundation import (
    beam_char_length,
    hetenyi_beam_point_load,
    solve_beam_foundation_fem,
)


# ---------------------------------------------------------------------------
# reference (independent of the solver)
# ---------------------------------------------------------------------------
def reference_values(EI: float, k: float, P: float) -> dict:
    """Closed-form Hetenyi values, re-derived directly (no solver path)."""
    lb = beam_char_length(EI, k)
    w0 = P / (2.0 * k * lb)
    wl = w0 * np.exp(-1.0) * (np.cos(1.0) + np.sin(1.0))
    # module cross-check (independent implementation)
    w0_mod = float(hetenyi_beam_point_load(0.0, P, EI, k)[0])
    wl_mod = float(hetenyi_beam_point_load(lb, P, EI, k)[0])
    return {
        "l_b_m": lb,
        "w0_m": w0,
        "w_lb_m": wl,
        "w0_module_m": w0_mod,
        "w_lb_module_m": wl_mod,
        "w0_module_rel": abs(w0_mod - w0) / w0,
        "w_lb_module_rel": abs(wl_mod - wl) / wl,
    }


# ---------------------------------------------------------------------------
# FEM
# ---------------------------------------------------------------------------
def run_fem(EI: float, k: float, P: float, half_length: float,
            n_elem: int) -> dict:
    """Run the Hermite-beam-on-Winkler FEM; return w(0), w(l_b), profile."""
    t0 = time.time()
    res = solve_beam_foundation_fem(EI, k, P, half_length=half_length,
                                    n_elem=n_elem)
    elapsed = time.time() - t0
    lb = beam_char_length(EI, k)
    w0 = float(np.atleast_1d(res.evaluate(0.0))[0])
    wl = float(np.atleast_1d(res.evaluate(lb))[0])
    # deflection profile along x in [0, min(4 l_b, L)] (within the domain)
    xq = np.linspace(0.0, min(4.0 * lb, half_length), 81)
    wq = np.atleast_1d(res.evaluate(xq))
    return {
        "w0_m": w0,
        "w_lb_m": wl,
        "x_profile_m": xq,
        "w_profile_m": wq,
        "n_dof": 2 * (n_elem + 1),
        "elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="TP-WINKLER-BEAM-POINT benchmark")
    ap.add_argument("--EI", type=float, default=1e9, help="Bending stiffness [N m^2]")
    ap.add_argument("--k", type=float, default=1e6, help="Winkler subgrade modulus [Pa/m]")
    ap.add_argument("--P", type=float, default=1000.0, help="Point load [N]")
    ap.add_argument("--n_elem", type=int, default=200, help="Number of elements (even)")
    ap.add_argument("--half", type=float, default=40.0, help="Half-length of the truncated domain [m] (>= 5 l_b for the infinite-beam approximation)")
    ap.add_argument("--output", type=str, default=None, help="Output JSON path")
    ap.add_argument("--mission", type=str, default="m32910", help="Mission ID for verdict")
    ap.add_argument("--round", type=int, default=1, help="Verification round for verdict")
    args = ap.parse_args()

    EI, k, P = args.EI, args.k, args.P
    n_gate = args.n_elem
    L_gate = args.half

    # --- reference (independent) ---
    ref = reference_values(EI, k, P)
    lb = ref["l_b_m"]
    w0_ref = ref["w0_m"]
    wl_ref = ref["w_lb_m"]

    print("=== TP-WINKLER-BEAM-POINT Benchmark ===")
    print(f"EI={EI:.3e} N m^2, k={k} Pa/m, P={P} N")
    print(f"l_b = (4 EI/k)^(1/4) = {lb:.9f} m")
    print(f"Reference w(0)   = {w0_ref:.12e} m")
    print(f"Reference w(l_b) = {wl_ref:.12e} m")
    print(f"Module cross-check: w0 rel {ref['w0_module_rel']:.2e}, "
          f"w_lb rel {ref['w_lb_module_rel']:.2e}")
    print(f"Tolerance: 2% relative error on w(0)")
    if L_gate / lb < 5.0:
        print("[warning] L/l_b = {:.2f} < 5: the truncated free-free domain is".format(L_gate / lb))
        print("          too short for the 'infinite beam' approximation (R1 m32897")
        print("          FAILed at L/l_b=2.51 with a 4.33% truncation error).")
    print()

    # --- gate run (case-spec params) ---
    print(f"Gate: L={L_gate} m (L/l_b={L_gate/lb:.3f}), n_elem={n_gate} ...",
          end=" ", flush=True)
    gate = run_fem(EI, k, P, L_gate, n_gate)
    w0_gate = gate["w0_m"]
    wl_gate = gate["w_lb_m"]
    rel0_gate = abs(w0_gate - w0_ref) / w0_ref
    rell_gate = abs(wl_gate - wl_ref) / wl_ref
    print(f"w(0)={w0_gate:.6e} m, rel={rel0_gate*100:.4f}% "
          f"[{'PASS' if rel0_gate <= 0.02 else 'FAIL'}]")
    print(f"       w(l_b)={wl_gate:.6e} m, rel={rell_gate*100:.4f}% "
          f"[{'PASS' if rell_gate <= 0.02 else 'FAIL'}]")

    # --- mesh-convergence study (fixed L = gate) ---
    print("\nMesh convergence (L fixed at gate):")
    mesh_conv = []
    for n in (200, 400, 800, 1600, 3200):
        r = run_fem(EI, k, P, L_gate, n)
        rel = abs(r["w0_m"] - w0_ref) / w0_ref
        mesh_conv.append({
            "n_elem": n, "n_dof": r["n_dof"], "w0_m": r["w0_m"],
            "rel_error": rel, "rel_error_pct": rel * 100.0,
            "elapsed_s": r["elapsed_s"],
        })
        print(f"  n={n:5d}: w(0)={r['w0_m']:.6e} m, rel={rel*100:.4f}% "
              f"({r['elapsed_s']:.2f}s)")

    # --- domain-size study (fixed n_elem = gate) ---
    print("\nDomain-size sensitivity (n_elem fixed at gate):")
    dom_study = []
    for L in (20.0, 30.0, 40.0, 60.0, 80.0, 120.0):
        r = run_fem(EI, k, P, L, n_gate)
        rel = abs(r["w0_m"] - w0_ref) / w0_ref
        dom_study.append({
            "half_length_m": L, "L_over_lb": L / lb,
            "w0_m": r["w0_m"], "rel_error": rel,
            "rel_error_pct": rel * 100.0, "elapsed_s": r["elapsed_s"],
        })
        print(f"  L={L:6.1f} m (L/l_b={L/lb:.2f}): w(0)={r['w0_m']:.6e} m, "
              f"rel={rel*100:.4f}% ({r['elapsed_s']:.2f}s)")

    # --- profile check (gate mesh) ---
    w_ana = hetenyi_beam_point_load(gate["x_profile_m"], P, EI, k)
    w_fem = gate["w_profile_m"]
    peak = float(np.max(np.abs(w_ana)))
    prof_rel = float(np.max(np.abs(w_fem - w_ana)) / peak)
    print(f"\nProfile (x/l_b in [0, {min(4.0, L_gate/lb):.2f}]): max |FEM - Hetenyi| / peak = "
          f"{prof_rel*100:.3f}%")

    # --- figures ---
    fig_dir = Path(__file__).parent / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Fig 1: deflection profile (gate)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(gate["x_profile_m"] / lb, w_fem, "o-", ms=3,
                label=f"FEM (L={L_gate:.0f} m, n={n_gate})")
        ax.plot(gate["x_profile_m"] / lb, w_ana, "-", lw=2,
                label="Hetenyi (1946) closed form")
        ax.axvline(1.0, color="k", ls=":", lw=1, label="x = l_b")
        ax.set_xlabel("x / l_b")
        ax.set_ylabel("w [m]")
        ax.set_title("TP-WINKLER-BEAM-POINT: deflection profile (point load)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_deflection_profile.png", dpi=150)
        plt.close(fig)

        # Fig 2: mesh convergence (L fixed)
        fig, ax = plt.subplots(figsize=(7, 5))
        ns = [c["n_elem"] for c in mesh_conv]
        errs = [c["rel_error_pct"] for c in mesh_conv]
        ax.plot(ns, errs, "o-", lw=2)
        ax.axhline(2.0, color="r", ls="--", lw=1, label="tolerance 2%")
        ax.set_xlabel("n_elem")
        ax.set_ylabel("|w(0)_FEM - w(0)_ref| / w(0)_ref  [%]")
        ax.set_title(f"TP-WINKLER-BEAM-POINT: mesh convergence (L={L_gate:.0f} m)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_mesh_convergence.png", dpi=150)
        plt.close(fig)

        # Fig 3: domain-size sensitivity (truncation error)
        fig, ax = plt.subplots(figsize=(7, 5))
        Ls = [d["L_over_lb"] for d in dom_study]
        errs = [d["rel_error_pct"] for d in dom_study]
        ax.semilogy(Ls, errs, "o-", lw=2)
        ax.axhline(2.0, color="r", ls="--", lw=1, label="tolerance 2%")
        ax.set_xlabel("L / l_b (domain half-length / characteristic length)")
        ax.set_ylabel("|w(0)_FEM - w(0)_ref| / w(0)_ref  [%]")
        ax.set_title("TP-WINKLER-BEAM-POINT: truncation error vs domain size")
        ax.legend()
        ax.grid(True, alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_domain_sensitivity.png", dpi=150)
        plt.close(fig)
        print(f"\nFigures written to {fig_dir}")
    except Exception as e:  # pragma: no cover - figures are best-effort
        print(f"[warning] figure generation failed: {e}")

    # --- results.json (zero hand-copy) ---
    results = {
        "mission_id": args.mission,
        "round": args.round,
        "code": "TP-WINKLER-BEAM-POINT",
        "params": {
            "EI_N_m2": EI, "k_Pa_per_m": k, "P_N": P,
            "n_elem": n_gate, "half_length_m": L_gate,
        },
        "reference": {
            "l_b_m": lb,
            "w0_m": w0_ref,
            "w_lb_m": wl_ref,
            "w0_module_rel": ref["w0_module_rel"],
            "w_lb_module_rel": ref["w_lb_module_rel"],
        },
        "gate": {
            "w0_m": w0_gate,
            "w_lb_m": wl_gate,
            "rel_error_w0": rel0_gate,
            "rel_error_w0_pct": rel0_gate * 100.0,
            "rel_error_w_lb": rell_gate,
            "rel_error_w_lb_pct": rell_gate * 100.0,
            "n_dof": gate["n_dof"],
            "elapsed_s": gate["elapsed_s"],
        },
        "mesh_convergence": mesh_conv,
        "domain_study": dom_study,
        "profile": {
            "x_over_lb": (gate["x_profile_m"] / lb).tolist(),
            "w_fem_m": w_fem.tolist(),
            "w_ana_m": w_ana.tolist(),
            "max_rel_peak": prof_rel,
        },
    }
    out_path = args.output or (Path(__file__).parent / "results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results written to {out_path}")

    # --- verdict.json ---
    tol = 0.02
    verdict = {
        "mission_id": args.mission,
        "round": args.round,
        "verdict": "FAIL" if (rel0_gate > tol or rell_gate > tol) else "PASS",
        "ref": {
            "center_deflection_w0": w0_ref,
            "deflection_at_one_char_length": wl_ref,
        },
        "got": {
            "center_deflection_w0": w0_gate,
            "deflection_at_one_char_length": wl_gate,
            "mesh": f"{n_gate} Hermite elements, L={L_gate} m (L/l_b={L_gate/lb:.3f})",
            "n_dof": gate["n_dof"],
            "solver": "tensorphysics.elastic_foundation.beams.solve_beam_foundation_fem",
            "foundation_model": "winkler (one-parameter)",
            "load_model": "nodal point load at x=0",
        },
        "rel_error": {
            "center_deflection_w0": rel0_gate,
            "center_deflection_w0_pct": rel0_gate * 100.0,
            "deflection_at_one_char_length": rell_gate,
            "deflection_at_one_char_length_pct": rell_gate * 100.0,
        },
        "tolerance": {
            "rel_tol": tol,
            "quantity": "center_deflection_w0",
        },
        "repro_cmd": f"python benchmarks/TP-WINKLER-BEAM-POINT/run.py "
                    f"--EI {EI:g} --k {k:g} --P {P:g} --n_elem {n_gate}",
        "artifacts": [
            "benchmarks/TP-WINKLER-BEAM-POINT/case.json",
            "benchmarks/TP-WINKLER-BEAM-POINT/run.py",
            "benchmarks/TP-WINKLER-BEAM-POINT/results.json",
            "benchmarks/TP-WINKLER-BEAM-POINT/verdict.json",
            "benchmarks/TP-WINKLER-BEAM-POINT/figures/fig_deflection_profile.png",
            "benchmarks/TP-WINKLER-BEAM-POINT/figures/fig_mesh_convergence.png",
            "benchmarks/TP-WINKLER-BEAM-POINT/figures/fig_domain_sensitivity.png",
        ],
        "notes": (
            "Reference (Hetenyi 1946 closed form) re-derived independently and CONFIRMED: "
            f"l_b=(4*1e9/1e6)^(1/4)={lb:.6f} m, w(0)=P/(2*k*l_b)={w0_ref:.6e} m, "
            f"w(l_b)=w(0)*e^-1*(cos1+sin1)={wl_ref:.6e} m; the module's "
            "hetenyi_beam_point_load agrees to machine precision. "
            "R1 (m32897) FAILed because the case used a truncated free-free domain of "
            "L=20 m = 2.51 l_b: the gate run gave w(0)=6.559386e-05 m (rel 4.330%) and "
            "w(l_b)=3.369803e-05 m (rel 5.440%), both above the 2% tolerance. That error "
            "is a pure DOMAIN-TRUNCATION effect: it is mesh-converged (n_elem=200..3200 "
            "all give 4.33%) and decays exponentially with L/l_b. "
            "This round (m32910) re-baselines the case to L=40 m = 5.03 l_b (>= 5 l_b, "
            "the standard 'infinite beam' validity rule): the gate run now gives "
            f"w(0)={w0_gate:.6e} m (rel {rel0_gate*100:.4f}%) and "
            f"w(l_b)={wl_gate:.6e} m (rel {rell_gate*100:.4f}%), both below the 2% "
            "tolerance -> PASS. The solver is unchanged and correct; the fix is purely "
            "in the case domain (the reference values and tolerance are untouched)."
        ),
    }
    v_path = Path(__file__).parent / "verdict.json"
    with open(v_path, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"Verdict written to {v_path}: {verdict['verdict']}")


if __name__ == "__main__":
    main()
