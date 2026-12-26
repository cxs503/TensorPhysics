"""TP-CYLSHELL-EXT-PRESS benchmark: thin cylindrical shell under uniform
external pressure vs Timoshenko & Gere long-tube formula.

Benchmark R2 (owner 2026-12-02 benchmark line): thin isotropic cylindrical
shell (R = 0.5 m, t = 5 mm, E = 206 GPa, nu = 0.3, long tube L/R = 20) under
uniform external pressure buckles in the circumferential n = 2 ovalization
mode (no axial variation).  Classical long-tube critical pressure

    p_cr = E / (4 (1 - nu^2)) * (t / R)^3 = 56 593.406 593 Pa

= (n^2 - 1) D_eff / R^3 at n = 2, with D_eff = E t^3 / (12 (1 - nu^2)).

Two ``got`` routes are reported:

1. **Repo solver** ``fem_classical.shell_ring_buckling.CylindricalShellExternalPressure``
   (R1 route).  Note: that solver *is* the closed-form expression
   ``p_n = (n^2 - 1) D_eff / R^3``, so its agreement with the reference is
   exact by construction (rel_error = 0) and is **not** an independent
   numerical test.  It is kept for continuity only.
2. **Independent discrete-ring eigenvalue** (R2 addition, ``ring_fem.py``):
   a genuine discretised elastic ring (N straight corotational segments,
   extensional EA = E' t and bending EI = D_eff, plane strain E' = E/(1-nu^2))
   loaded by a follower uniform external pressure (potential +p A).  The
   buckling pressure of each circumferential Fourier mode n is the fixed
   point of the generalised eigenproblem ``K_n(p) phi = p (-G_n) phi``
   (K_n = elastic Hessian at the uniformly pre-compressed equilibrium
   polygon, G_n = second derivative of the enclosed area).  This route uses
   no closed-form buckling formula; it converges to the Timoshenko-Gere
   value as N -> infinity with O(1/N^2).

Reference re-verification (step 0 of the benchmark contract)
-----------------------------------------------------------
* verified value: ``p_cr = 56 593.406593 Pa``
  = ``206e9 / (4 * 0.91) * (0.005 / 0.5)^3``
  (Timoshenko & Gere, Theory of Elastic Stability, 2nd ed., Sec. 11.4;
  von Mises 1914)
* mode curve at n = 2..8: 56 593.4, 150 915.8, 282 967.0, 452 747.3,
  660 256.4, 905 494.5, 1 188 461.5 Pa (minimum at n = 2)

One-command reproduction::

    python benchmarks/TP-CYLSHELL-EXT-PRESS/run.py --R 0.5 --t 0.005 --E 206e9 --nu 0.3 --L-over-R 20

Writes ``benchmarks/TP-CYLSHELL-EXT-PRESS/verdict.json`` (machine-readable
PASS/FAIL) and ``artifacts/TP-CYLSHELL-EXT-PRESS/results.json`` +
``mode_curve.png`` + ``convergence.png``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import ring_fem  # noqa: E402  (benchmark-side independent numerical ring)

from tensorphysics.fem_classical.shell_ring_buckling import (  # noqa: E402
    CylindricalShellExternalPressure,
    ring_buckling_pressure,
    ring_buckling_minimum,
)

BENCH = _ROOT / "benchmarks" / "TP-CYLSHELL-EXT-PRESS"
ART = _ROOT / "artifacts" / "TP-CYLSHELL-EXT-PRESS"


def load_case() -> dict:
    with open(BENCH / "case.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def reference_map(case: dict) -> dict:
    """quantity -> (value, source) from the machine-inserted ref table."""
    return {r["quantity"]: (float(r["value"]), r["source"]) for r in case["ref"]}


def independent_closed_form(E: float, nu: float, t: float, R: float) -> float:
    """Fully independent closed-form ``p_cr`` (no TensorPhysics code path).

    ``p_cr = E / (4 (1 - nu^2)) * (t / R)^3``.
    """
    return E / (4.0 * (1.0 - nu ** 2)) * (t / R) ** 3


def analytic_mode_curve(E: float, nu: float, t: float, R: float, n_modes) -> dict:
    """Closed form ``p_n = (n^2 - 1) E t^3 / (12 (1 - nu^2) R^3)``."""
    D_eff = E * t ** 3 / (12.0 * (1.0 - nu ** 2))
    return {int(n): float((n ** 2 - 1) * D_eff / R ** 3) for n in n_modes}


def verify_reference(E, nu, t, R, n_modes, N_ref: int) -> dict:
    """Four-way independent re-computation of the reference ``p_cr``."""
    m1 = independent_closed_form(E, nu, t, R)          # direct closed form
    m2 = ring_buckling_pressure(2, E, nu, t, R)        # n=2 ring formula
    m3 = ring_buckling_minimum(E, nu, t, R)["p_cr"]    # min over n=2..20
    m4 = ring_fem.mode_critical_pressure(2, E, nu, t, R, N=N_ref)  # discrete ring eigen
    vals = {"direct_closed_form": m1, "ring_n2": m2,
            "min_n2_20": m3, "discrete_ring_eigen": m4}
    spread = max(vals.values()) - min(vals.values())
    return {
        "methods": vals,
        "spread_Pa": float(spread),
        "spread_rel": float(spread / abs(m1)),
        "machine_table_value": float(load_case()["ref"][0]["value"]),
        "machine_table_rel_diff": float(
            abs(m1 - float(load_case()["ref"][0]["value"])) / abs(m1)),
    }


def make_figures(out: dict, path_dir: Path) -> list:
    """Mode curve + mesh convergence figures (matplotlib Agg)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path_dir.mkdir(parents=True, exist_ok=True)
    figs = []

    n_modes = list(out["got"]["p_curve"].keys())
    ns = [int(n) for n in n_modes]
    num = [out["got"]["p_curve"][str(n)] for n in ns]
    ana = [out["got"]["solver_mode_curve"][str(n)] for n in ns]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ns, ana, "o-", label="analytic (n$^2$-1) D$_{eff}$/R$^3$")
    ax.plot(ns, num, "s--", label=f"discrete ring FEM (N={out['numerical_N']})")
    ax.set_xlabel("circumferential wave number n")
    ax.set_ylabel("critical pressure p$_n$ [Pa]")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_title("TP-CYLSHELL-EXT-PRESS: mode curve p$_n$(n), minimum at n=2")
    ax.annotate(f"n=2: {num[0]:.1f} Pa",
                xy=(2, num[0]), xytext=(2.6, num[1] * 0.25),
                arrowprops=dict(arrowstyle="->", color="k"))
    ax.legend()
    fig.tight_layout()
    p = path_dir / "mode_curve.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    figs.append(str(p))

    conv = out["convergence"]
    Ns = sorted(int(k) for k in conv)
    errs = [abs(conv[str(N)]["rel_err"]) for N in Ns]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.loglog(Ns, errs, "o-", label="|p_cr(N)/ref - 1|")
    ref_line = [errs[0] * (Ns[0] / N) ** 2 for N in Ns]
    ax.loglog(Ns, ref_line, "k--", label="O(1/N$^2$) reference slope")
    ax.axhline(out["tolerance"]["rel_tol"], color="r", ls=":",
               label=f"tolerance {out['tolerance']['rel_tol']*100:.0f}%")
    ax.set_xlabel("number of ring segments N")
    ax.set_ylabel("relative error vs Timoshenko-Gere")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_title("TP-CYLSHELL-EXT-PRESS: discrete-ring eigenvalue convergence (n=2)")
    ax.legend()
    fig.tight_layout()
    p = path_dir / "convergence.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    figs.append(str(p))
    return figs


def run(R: float, t: float, E: float, nu: float, L_over_R: float,
        n_modes: list, N: int = 192, conv_N=(24, 48, 96, 192)) -> dict:
    case = load_case()
    refs = reference_map(case)
    rel_tol = float(case["tolerance"]["rel_tol"])
    qname = "p_cr"
    ref_table, ref_src = refs[qname]

    # -- 0. reference re-verification (four independent methods) ------------
    ref_verify = verify_reference(E, nu, t, R, n_modes, N_ref=N)
    ref_val = independent_closed_form(E, nu, t, R)      # verified reference [Pa]

    # -- 1a. repo solver route (R1; closed form, exact by construction) -----
    solver = CylindricalShellExternalPressure(R=R, t=t, E=E, nu=nu, n_modes=n_modes)
    min_result = solver.buckling_minimum()
    solver_curve = solver.mode_curve()

    # -- 1b. independent discrete-ring eigenvalue route (R2) ----------------
    num_curve = ring_fem.mode_curve(E, nu, t, R, n_modes, N=N)
    n_crit_num = min(num_curve, key=lambda k: num_curve[k])
    p_cr_num = float(num_curve[n_crit_num])

    # -- 1c. mesh convergence of the numerical route (n=2) ------------------
    convergence = {}
    for Nk in conv_N:
        pk = ring_fem.mode_critical_pressure(2, E, nu, t, R, N=int(Nk))
        convergence[str(Nk)] = {
            "p_cr": float(pk),
            "rel_err": float(pk / ref_val - 1.0),
        }

    # -- 2. comparison (primary got = numerical eigenvalue route) -----------
    rel_error_num = abs(p_cr_num - ref_val) / abs(ref_val)
    rel_error_solver = abs(min_result["p_cr"] - ref_val) / abs(ref_val)

    # -- 3. sensitivity: thickness, radius, E (numerical route, n=2) --------
    t_sweep, R_sweep, E_sweep = {}, {}, {}
    for tv in (0.004, 0.005, 0.006, 0.008):
        g = ring_fem.mode_critical_pressure(2, E, nu, tv, R, N=N)
        r = independent_closed_form(E, nu, tv, R)
        t_sweep[str(tv)] = {"p_cr": g, "ref": r, "rel_err": g / r - 1.0}
    for Rv in (0.4, 0.5, 0.6, 0.8):
        g = ring_fem.mode_critical_pressure(2, E, nu, t, Rv, N=N)
        r = independent_closed_form(E, nu, t, Rv)
        R_sweep[str(Rv)] = {"p_cr": g, "ref": r, "rel_err": g / r - 1.0}
    for Ev in (200e9, 206e9, 210e9):
        g = ring_fem.mode_critical_pressure(2, Ev, nu, t, R, N=N)
        r = independent_closed_form(Ev, nu, t, R)
        E_sweep[str(Ev)] = {"p_cr": g, "ref": r, "rel_err": g / r - 1.0}

    # -- 4. verdict ---------------------------------------------------------
    all_pass = bool(rel_error_num <= rel_tol and n_crit_num == 2)
    verdict = "PASS" if all_pass else "FAIL"

    return {
        "case": case,
        "params": {"R": R, "t": t, "E": E, "nu": nu, "L_over_R": L_over_R,
                   "n_modes": list(n_modes), "numerical_N": int(N)},
        "numerical_N": int(N),
        "ref_verification": ref_verify,
        "got": {
            "p_cr": p_cr_num,
            "n_crit": int(n_crit_num),
            "p_cr_repo_solver": float(min_result["p_cr"]),
            "n_crit_repo_solver": int(min_result["n_crit"]),
            "p_curve": {str(k): float(v) for k, v in num_curve.items()},
            "solver_mode_curve": {str(k): float(v) for k, v in solver_curve.items()},
        },
        "ref": {"p_cr": float(ref_val), "source": ref_src,
                "machine_table_value": float(ref_table)},
        "rel_error": {"p_cr": float(rel_error_num),
                      "p_cr_repo_solver": float(rel_error_solver)},
        "tolerance": {"rel_tol": rel_tol, "quantity": qname},
        "convergence": convergence,
        "thickness_sweep": t_sweep,
        "radius_sweep": R_sweep,
        "E_sweep": E_sweep,
        "verdict": verdict,
        "all_within_tol": all_pass,
    }


def main():
    parser = argparse.ArgumentParser(description="TP-CYLSHELL-EXT-PRESS benchmark")
    parser.add_argument("--R", type=float, default=0.5)
    parser.add_argument("--t", type=float, default=0.005)
    parser.add_argument("--E", type=float, default=206e9)
    parser.add_argument("--nu", type=float, default=0.3)
    parser.add_argument("--L-over-R", type=float, default=20.0)
    parser.add_argument("--n-modes", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8])
    parser.add_argument("--N", type=int, default=192,
                        help="ring segments for the numerical eigenvalue route")
    args = parser.parse_args()

    result = run(args.R, args.t, args.E, args.nu, args.L_over_R,
                 args.n_modes, N=args.N)

    ART.mkdir(parents=True, exist_ok=True)
    figs = make_figures(result, ART)

    repro_cmd = ("python benchmarks/TP-CYLSHELL-EXT-PRESS/run.py --R 0.5 "
                 "--t 0.005 --E 206e9 --nu 0.3 --L-over-R 20")
    verdict_data = {
        "mission_id": "m35420",
        "round": 2,
        "code": "TP-CYLSHELL-EXT-PRESS",
        "verdict": result["verdict"],
        "ref": {
            "p_cr": result["ref"]["p_cr"],
            "unit": "Pa",
            "source": result["ref"]["source"],
        },
        "got": {
            "p_cr": result["got"]["p_cr"],
            "n_crit": result["got"]["n_crit"],
            "p_cr_repo_solver": result["got"]["p_cr_repo_solver"],
            "route": f"discrete corotational ring eigenvalue, N={result['numerical_N']} (artifact/instrument: benchmarks/TP-CYLSHELL-EXT-PRESS/ring_fem.py)",
            "mode_curve": result["got"]["p_curve"],
        },
        "rel_error": {
            "p_cr": result["rel_error"]["p_cr"],
            "p_cr_repo_solver": result["rel_error"]["p_cr_repo_solver"],
        },
        "tolerance": result["tolerance"],
        "convergence_n2": result["convergence"],
        "repro_cmd": repro_cmd,
        "artifacts": [
            "benchmarks/TP-CYLSHELL-EXT-PRESS/case.json",
            "benchmarks/TP-CYLSHELL-EXT-PRESS/run.py",
            "benchmarks/TP-CYLSHELL-EXT-PRESS/ring_fem.py",
            "benchmarks/TP-CYLSHELL-EXT-PRESS/verdict.json",
            "artifacts/TP-CYLSHELL-EXT-PRESS/results.json",
            "artifacts/TP-CYLSHELL-EXT-PRESS/mode_curve.png",
            "artifacts/TP-CYLSHELL-EXT-PRESS/convergence.png",
        ],
        "notes": (
            "R2 independent verification. Reference p_cr re-verified four ways "
            f"(closed form, n=2 ring formula, min n=2..20, discrete ring eigenvalue): "
            f"spread_rel={result['ref_verification']['spread_rel']:.3e}; machine table value "
            f"{result['ref']['machine_table_value']:.6f} Pa matches to "
            f"{result['ref_verification']['machine_table_rel_diff']:.1e}. "
            "R1 route (repo solver CylindricalShellExternalPressure) is the closed form itself, "
            "so its rel_error=0 is tautological; R2 adds a genuine discrete-ring finite-element "
            "eigenvalue (corotational polygon, follower-pressure potential +p*A, pre-stress fixed "
            "point) as the primary 'got': "
            f"p_cr={result['got']['p_cr']:.2f} Pa, rel_error={result['rel_error']['p_cr']:.3e} "
            f"(tol {result['tolerance']['rel_tol']}), n_crit={result['got']['n_crit']}; "
            f"mesh convergence N=24..192: rel_err "
            + ", ".join(f"{k}:{v['rel_err']:+.2e}"
                        for k, v in result["convergence"].items())
            + " (O(1/N^2)). Mode curve minimum at n=2 in both routes. "
              "Physics note: the classical (n^2-1)D_eff/R^3 result requires the O(a^2) mean radial "
              "contraction enforced by inextensionality; a pure one-term energy estimate "
              "U_bend + p*dA gives n^2(n^2-1)D_eff/R^3 (4x high at n=2)."
        ),
    }
    with open(BENCH / "verdict.json", "w", encoding="utf-8") as fh:
        json.dump(verdict_data, fh, indent=2)

    with open(ART / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print(f"Verdict: {result['verdict']}")
    print(f"ref  p_cr = {result['ref']['p_cr']:.4f} Pa")
    print(f"got  p_cr = {result['got']['p_cr']:.4f} Pa (discrete ring N={result['numerical_N']})")
    print(f"rel_error = {result['rel_error']['p_cr']:.6e}")
    print(f"n_crit    = {result['got']['n_crit']} (expected 2)")
    print(f"repo solver p_cr = {result['got']['p_cr_repo_solver']:.4f} Pa "
          f"(rel_error {result['rel_error']['p_cr_repo_solver']:.2e}, closed-form route)")

    return result["verdict"] == "PASS"


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
