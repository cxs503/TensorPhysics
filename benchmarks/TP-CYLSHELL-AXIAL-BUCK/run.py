"""TP-CYLSHELL-AXIAL-BUCK benchmark: thin cylindrical shell axial-compression buckling.

Benchmark R1 (owner 2026-12-02 benchmark line): verify that the TensorPhysics
``fem_classical.shell_cylindrical.CylindricalShellBuckling`` Donnell
semi-analytical eigenvalue, minimised over the axial half-wave number ``m``
and the circumferential wave number ``n``, approaches the classical
asymptotic buckling stress of a thin cylindrical shell under uniform axial
compression (Timoshenko & Gere, *Theory of Elastic Stability*, 2nd ed.,
Sec. 11.2)::

    sigma_cr = E / sqrt(3 (1 - nu^2)) * t / R

The "got" quantity is the discrete Donnell minimum
``analytical_min_buckling(m_max)["sigma_cr"]``; the reference is the
classical closed form recomputed independently as
``E / sqrt(3 (1 - nu^2)) * t / R``.

One-command reproduction::

    python benchmarks/TP-CYLSHELL-AXIAL-BUCK/run.py --R 0.5 --L 2.0 --t 0.002 \
        --E 2.06e11 --nu 0.3 --n-axial 32 --n-circ 100 --m-max 80

Writes ``benchmarks/TP-CYLSHELL-AXIAL-BUCK/verdict.json`` (machine-readable
PASS/FAIL) and ``artifacts/TP-CYLSHELL-AXIAL-BUCK/results.json`` + figure.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.fem_classical.shell_cylindrical import CylindricalShellBuckling

BENCH = _ROOT / "benchmarks" / "TP-CYLSHELL-AXIAL-BUCK"
ART = _ROOT / "artifacts" / "TP-CYLSHELL-AXIAL-BUCK"


def load_case() -> dict:
    with open(BENCH / "case.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def classical_ref(E: float, nu: float, t: float, R: float) -> float:
    """Independent recomputation of the Timoshenko-Gere classical stress."""
    return E / math.sqrt(3.0 * (1.0 - nu ** 2)) * t / R




def diagnose_membrane_term(R, L, t, E, nu, n_circ, m_max) -> dict:
    """Root-cause diagnostic for the discrete-vs-classical gap.

    The classical Timoshenko-Gere value is the minimum of the Donnell
    expression whose membrane (second) term carries the extensional
    stiffness ``E*t``.  The in-repo solver instead uses
    ``C = E*t/(1-nu^2)`` in that term, i.e. too large by ``1/(1-nu^2)``;
    the minimum buckling load then scales by ``sqrt(1/(1-nu^2))``.  This
    diagnostic recomputes the discrete minimum with the corrected membrane
    term to confirm the attribution (it does NOT alter the benchmark
    got/ref, which use the solver as-is).
    """
    D = E * t ** 3 / (12.0 * (1.0 - nu ** 2))
    C = E * t / (1.0 - nu ** 2)
    ref = classical_ref(E, nu, t, R)

    def scan(membrane):
        best = (float("inf"), -1, -1)
        for m in range(1, m_max + 1):
            a = m * math.pi / L
            for n in range(1, n_circ + 1):
                b = n / R
                N = D * (a * a + b * b) ** 2 / (a * a) +                     membrane * (a * a) / (R * R * (a * a + b * b) ** 2)
                if N < best[0]:
                    best = (N, m, n)
        return best

    as_is = scan(C)          # solver as-is (membrane = C = E t / (1-nu^2))
    fixed = scan(E * t)      # corrected (membrane = E t)
    return {
        "as_is_sigma_cr": as_is[0] / t,
        "as_is_mode": [as_is[1], as_is[2]],
        "fixed_sigma_cr": fixed[0] / t,
        "fixed_mode": [fixed[1], fixed[2]],
        "fixed_rel_vs_classical": abs(fixed[0] / t - ref) / ref,
        "as_is_rel_vs_classical": abs(as_is[0] / t - ref) / ref,
        "predicted_factor": math.sqrt(1.0 / (1.0 - nu ** 2)),
        "observed_factor": (as_is[0] / t) / (fixed[0] / t),
    }


def run(R, L, t, E, nu, n_axial, n_circ, m_max) -> dict:
    case = load_case()
    refs = {r["quantity"]: (float(r["value"]), r["source"]) for r in case["ref"]}
    rel_tol = float(case["tolerance"]["rel_tol"])

    # -- 1. build the solver and take the discrete Donnell minimum -----------
    shell = CylindricalShellBuckling(
        R=R, L=L, t=t, E=E, nu=nu, n_axial=n_axial, n_circ=n_circ
    )
    got = shell.analytical_min_buckling(m_max=m_max)
    sigma_got = float(got["sigma_cr"])
    m_crit = int(got["m_crit"])
    n_crit = int(got["n_crit"])

    # -- 2. reference: classical closed form (independent recomputation) ----
    ref_val = classical_ref(E, nu, t, R)
    # cross-check against the machine-inserted ref table
    table_ref, _ = refs["sigma_cr"]
    ref_table_err = abs(ref_val - table_ref) / abs(table_ref)

    rel_error = abs(sigma_got - ref_val) / abs(ref_val)

    # -- 3. convergence: discrete minimum vs m_max (approach from above) -----
    m_grid = [10, 20, 40, 60, 80]
    conv = []
    for mm in m_grid:
        r = shell.analytical_min_buckling(m_max=mm)
        conv.append({"m_max": mm, "sigma_cr": float(r["sigma_cr"]),
                     "m_crit": int(r["m_crit"]), "n_crit": int(r["n_crit"])})

    # -- 4. sensitivity: thickness (sigma_cr must scale linearly with t) ----
    t_sweep = []
    for tv in (0.001, 0.002, 0.003, 0.004):
        s2 = CylindricalShellBuckling(
            R=R, L=L, t=tv, E=E, nu=nu, n_axial=n_axial, n_circ=n_circ
        )
        r2 = s2.analytical_min_buckling(m_max=m_max)
        t_sweep.append({"t_m": tv, "sigma_cr": float(r2["sigma_cr"])})

    # -- 5. (m, n) landscape for the figure ----------------------------------
    m_ax = np.arange(1, m_max + 1)
    n_ax = np.arange(1, n_circ + 1)
    M, N = np.meshgrid(m_ax, n_ax, indexing="ij")
    Z = np.empty_like(M, dtype=float)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            Z[i, j] = shell.analytical_Ncr_for_mode(int(M[i, j]), int(N[i, j])) / t

    # -- 6. root-cause diagnostic (membrane-term coefficient) --------------
    diag = diagnose_membrane_term(R, L, t, E, nu, n_circ, m_max)

    # -- 7. verdict ----------------------------------------------------------
    all_pass = rel_error <= rel_tol
    verdict = "PASS" if all_pass else "FAIL"

    return {
        "case": case,
        "R": R, "L": L, "t": t, "E": E, "nu": nu,
        "n_axial": n_axial, "n_circ": n_circ, "m_max": m_max,
        "got": {"sigma_cr": sigma_got, "m_crit": m_crit, "n_crit": n_crit},
        "ref": {"sigma_cr": ref_val},
        "ref_table": {"sigma_cr": table_ref, "table_vs_recomputed_rel_err": ref_table_err},
        "rel_error": {"sigma_cr": rel_error},
        "tolerance": {"rel_tol": rel_tol, "quantity": "sigma_cr"},
        "verdict": verdict,
        "all_within_tol": all_pass,
        "max_rel_error": rel_error,
        "convergence_m_max": conv,
        "membrane_diagnostic": diag,
        "t_sensitivity": t_sweep,
        "landscape": {
            "m": [int(x) for x in m_ax],
            "n": [int(x) for x in n_ax],
            "sigma_cr": Z.tolist(),
        },
        "repro_cmd": (
            f"python benchmarks/TP-CYLSHELL-AXIAL-BUCK/run.py --R {R} --L {L} "
            f"--t {t} --E {E} --nu {nu} --n-axial {n_axial} --n-circ {n_circ} "
            f"--m-max {m_max}"
        ),
    }


def write_verdict(result: dict, mission_id: str) -> None:
    verdict = {
        "mission_id": mission_id,
        "round": 1,
        "verdict": result["verdict"],
        "ref": result["ref"],
        "got": result["got"],
        "rel_error": result["rel_error"],
        "tolerance": result["tolerance"],
        "repro_cmd": result["repro_cmd"],
        "artifacts": [
            "benchmarks/TP-CYLSHELL-AXIAL-BUCK/case.json",
            "benchmarks/TP-CYLSHELL-AXIAL-BUCK/run.py",
            "benchmarks/TP-CYLSHELL-AXIAL-BUCK/verdict.json",
            "artifacts/TP-CYLSHELL-AXIAL-BUCK/results.json",
            "artifacts/TP-CYLSHELL-AXIAL-BUCK/buckling_landscape.png",
        ],
        "notes": (
            f"Reference re-verified independently: sigma_cr = E/sqrt(3(1-nu^2))*t/R "
            f"= {result['ref']['sigma_cr']:.6f} Pa (machine table "
            f"{result['ref_table']['sigma_cr']:.6f} Pa, rel diff "
            f"{result['ref_table']['table_vs_recomputed_rel_err']:.2e}). "
            f"Got (Donnell discrete min over m<= {result['m_max']}, n<= "
            f"{result['n_circ']}, critical mode m={result['got']['m_crit']}, "
            f"n={result['got']['n_crit']}) = {result['got']['sigma_cr']:.6f} Pa, "
            f"rel_error={result['rel_error']['sigma_cr']:.2e} vs tol "
            f"{result['tolerance']['rel_tol']:.2f}. {result['verdict']}. "
            f"ROOT CAUSE of the gap (diagnostic, solver unchanged): the in-repo "
            f"Donnell membrane term uses C=E*t/(1-nu^2) where the classical "
            f"expression uses E*t, i.e. too large by 1/(1-nu^2); the minimum "
            f"buckling load is then high by sqrt(1/(1-nu^2))="
            f"{result['membrane_diagnostic']['predicted_factor']:.6f} "
            f"(observed {result['membrane_diagnostic']['observed_factor']:.6f}). "
            f"With the corrected membrane term the discrete minimum matches the "
            f"classical value to rel "
            f"{result['membrane_diagnostic']['fixed_rel_vs_classical']:.1e}. "
            f"Solver fix is out of scope for this verification round."
        ),
    }
    BENCH.mkdir(parents=True, exist_ok=True)
    with open(BENCH / "verdict.json", "w", encoding="utf-8") as fh:
        json.dump(verdict, fh, indent=2, ensure_ascii=False)


def write_results(result: dict) -> None:
    ART.mkdir(parents=True, exist_ok=True)
    with open(ART / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)


def make_figure(result: dict) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m_ax = np.asarray(result["landscape"]["m"])
    n_ax = np.asarray(result["landscape"]["n"])
    Z = np.asarray(result["landscape"]["sigma_cr"])
    ref = result["ref"]["sigma_cr"]
    got = result["got"]["sigma_cr"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: sigma_cr(m, n) landscape with the discrete minimum marked
    cs = ax1.contourf(m_ax, n_ax, Z.T, levels=24, cmap="viridis")
    fig.colorbar(cs, ax=ax1, label=r"$\sigma_{cr}(m,n)$ (Pa)")
    ax1.plot(result["got"]["m_crit"], result["got"]["n_crit"], "r*", ms=16,
             zorder=5, label=f"min  m={result['got']['m_crit']}, n={result['got']['n_crit']}")
    ax1.set_xlabel("axial half-wave m")
    ax1.set_ylabel("circumferential wave n")
    ax1.set_title("TP-CYLSHELL-AXIAL-BUCK: Donnell $\\sigma_{cr}(m,n)$ landscape")
    ax1.legend(loc="upper right")

    # Right: convergence of the discrete minimum vs m_max vs classical ref
    conv = result["convergence_m_max"]
    mm = [c["m_max"] for c in conv]
    ss = [c["sigma_cr"] for c in conv]
    ax2.plot(mm, ss, "o-", lw=1.8, color="#1f77b4", label="discrete Donnell min")
    ax2.axhline(ref, color="red", ls="--", lw=1.2,
                label=f"classical T&G = {ref:.3e} Pa")
    ax2.axhline(got, color="gray", ls=":", lw=1.0,
                label=f"got (m_max={result['m_max']}) = {got:.3e} Pa")
    ax2.set_xlabel("m_max (axial scan limit)")
    ax2.set_ylabel(r"minimum $\sigma_{cr}$ (Pa)")
    ax2.set_title("Convergence of discrete minimum to classical value")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out = ART / "buckling_landscape.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--R", type=float, default=0.5)
    ap.add_argument("--L", type=float, default=2.0)
    ap.add_argument("--t", type=float, default=0.002)
    ap.add_argument("--E", type=float, default=2.06e11)
    ap.add_argument("--nu", type=float, default=0.3)
    ap.add_argument("--n-axial", type=int, default=32)
    ap.add_argument("--n-circ", type=int, default=100)
    ap.add_argument("--m-max", type=int, default=80)
    ap.add_argument("--mission-id", default="m33328")
    args = ap.parse_args()

    result = run(args.R, args.L, args.t, args.E, args.nu,
                 args.n_axial, args.n_circ, args.m_max)
    write_verdict(result, args.mission_id)
    write_results(result)
    fig = make_figure(result)

    print("=" * 64)
    print(f"TP-CYLSHELL-AXIAL-BUCK  verdict: {result['verdict']}")
    print("=" * 64)
    q = "sigma_cr"
    print(f"  {q:12s}  ref={result['ref'][q]:.6f}  got={result['got'][q]:.6f}  "
          f"rel_err={result['rel_error'][q]:.2e}  "
          f"{'OK' if result['rel_error'][q] <= result['tolerance']['rel_tol'] else 'FAIL'}")
    print(f"  critical mode: m={result['got']['m_crit']}, n={result['got']['n_crit']}")
    print(f"  ref table vs recomputed rel diff = "
          f"{result['ref_table']['table_vs_recomputed_rel_err']:.2e}")
    print(f"  max rel_error = {result['max_rel_error']:.2e}  "
          f"(tolerance {result['tolerance']['rel_tol']:.2%})")
    print(f"  figure: {fig}")


if __name__ == "__main__":
    main()
