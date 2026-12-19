"""m33361 independent audit recomputation for TP-CYLSHELL-AXIAL-BUCK.

Does NOT import the m33328 benchmark helper logic; re-derives the classical
Timoshenko-Gere value and an independent Donnell eigenvalue scan from
first principles, then writes ``docs/m33361/audit_evidence.json`` and the
audit figure ``docs/m33361/audit_evidence.png``.

Run:  python docs/m33361/audit_recompute.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

R, L, t, E, nu = 0.5, 2.0, 0.002, 2.06e11, 0.3
REF_TABLE = 498707486.9190932
GOT_TABLE = 522788060.1363566
TOL = 0.06
D = E * t ** 3 / (12.0 * (1.0 - nu ** 2))
C_BUG = E * t / (1.0 - nu ** 2)   # what the in-repo solver uses
C_OK = E * t                       # classical Donnell membrane stiffness


def classical_ref(_E=E, _nu=nu, _t=t, _R=R) -> float:
    return _E / math.sqrt(3.0 * (1.0 - _nu ** 2)) * _t / _R


def scan(C, mmax, ncirc, _R=R, _L=L, _D=D, _t=t):
    best = (float("inf"), -1, -1)
    for m in range(1, mmax + 1):
        a = m * math.pi / _L
        for n in range(1, ncirc + 1):
            b = n / _R
            N = _D * (a * a + b * b) ** 2 / (a * a) + \
                C * a * a / (_R * _R * (a * a + b * b) ** 2)
            if N < best[0]:
                best = (N, m, n)
    return best[0] / _t, best[1], best[2]


def main() -> None:
    ref = classical_ref()
    cont_bug = 2.0 * math.sqrt(D * C_BUG / R ** 2) / t
    cont_ok = 2.0 * math.sqrt(D * C_OK / R ** 2) / t

    got, m_crit, n_crit = scan(C_BUG, 80, 100)
    fixed, m_fix, n_fix = scan(C_OK, 80, 100)

    conv_m = [{"m_max": mm, "sigma_cr": scan(C_BUG, mm, 100)[0],
               "mode": list(scan(C_BUG, mm, 100)[1:])}
              for mm in (8, 10, 12, 13, 20, 40, 80, 160)]
    conv_n = [{"n_circ": nn, "sigma_cr": scan(C_BUG, 80, nn)[0],
               "mode": list(scan(C_BUG, 80, nn)[1:])}
              for nn in (10, 12, 14, 20, 50, 100, 200)]

    t_sens = []
    for tt in (0.001, 0.002, 0.003, 0.004):
        D2 = E * tt ** 3 / (12.0 * (1.0 - nu ** 2))
        C2 = E * tt / (1.0 - nu ** 2)
        s, m2, n2 = scan(C2, 80, 100, _D=D2)
        t_sens.append({"t_m": tt, "sigma_cr_Pa": s, "sigma_over_t_Pa_per_m": s / tt,
                       "mode": [m2, n2]})

    ev = {
        "mission_id": 33361,
        "params": {"R_m": R, "L_m": L, "t_m": t, "E_Pa": E, "nu": nu,
                   "m_max": 80, "n_circ": 100},
        "ref_independent_Pa": ref,
        "ref_table_Pa": REF_TABLE,
        "ref_table_vs_indep_rel": abs(ref - REF_TABLE) / REF_TABLE,
        "got_reported_Pa": GOT_TABLE,
        "got_independent_Pa": got,
        "got_independent_diff_Pa": abs(got - GOT_TABLE),
        "got_mode": [m_crit, n_crit],
        "rel_error": abs(got - ref) / ref,
        "tolerance": TOL,
        "pass_gate": bool(abs(got - ref) / ref <= TOL),
        "continuous_min_buggy_membrane_Pa": cont_bug,
        "continuous_min_corrected_membrane_Pa": cont_ok,
        "ratio_cont_buggy_over_ref": cont_bug / ref,
        "predicted_factor_sqrt_inv_1_minus_nu2": math.sqrt(1.0 / (1.0 - nu ** 2)),
        "grid_truncation_rel": abs(got - cont_bug) / cont_bug,
        "corrected_membrane_discrete_Pa": fixed,
        "corrected_membrane_mode": [m_fix, n_fix],
        "corrected_membrane_rel_vs_ref": abs(fixed - ref) / ref,
        "convergence_m_max": conv_m,
        "convergence_n_circ": conv_n,
        "thickness_sensitivity": t_sens,
    }

    with open(OUT / "audit_evidence.json", "w", encoding="utf-8") as fh:
        json.dump(ev, fh, indent=2, ensure_ascii=False)

    # ---------------- figure ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    ax = axes[0]
    mm = [c["m_max"] for c in conv_m]
    ax.plot(mm, [c["sigma_cr"] / 1e8 for c in conv_m], "o-", color="#1f77b4",
            label="discrete Donnell min (solver as-is)")
    ax.axhline(ref / 1e8, color="red", ls="--", label="classical $\\sigma_{cl}$")
    ax.axhline(fixed / 1e8, color="green", ls=":", label="discrete min, C=Et")
    ax.set_xscale("log")
    ax.set_xlabel("axial scan limit $m_{max}$")
    ax.set_ylabel("min $\\sigma_{cr}$ (100 MPa)")
    ax.set_title("(a) convergence vs $m_{max}$ (mode (13,14))")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = axes[1]
    labels = ["as-is solver", "corrected C=Et", "tol 6%", "3% line"]
    vals = [abs(got - ref) / ref, abs(fixed - ref) / ref, TOL, 0.03]
    bars = ax.bar(labels, [v * 100 for v in vals],
                  color=["#d62728", "#2ca02c", "#7f7f7f", "#ff7f0e"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 100 + 0.1,
                f"{v * 100:.3f}%", ha="center", fontsize=8)
    ax.set_ylabel("relative error vs classical (%)")
    ax.set_title("(b) rel error: gap is coefficient defect")
    ax.tick_params(axis="x", labelsize=7)

    ax = axes[2]
    ax.plot([c["n_circ"] for c in conv_n], [c["sigma_cr"] / 1e8 for c in conv_n],
            "s-", color="#9467bd", label="min over n<=n_circ (m<=80)")
    ax.axhline(ref / 1e8, color="red", ls="--", label="classical $\\sigma_{cl}$")
    ax.set_xscale("log")
    ax.set_xlabel("circumferential scan limit $n_{circ}$")
    ax.set_ylabel("min $\\sigma_{cr}$ (100 MPa)")
    ax.set_title("(c) convergence vs $n_{circ}$ (mode (13,14))")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / "audit_evidence.png", dpi=150)
    plt.close(fig)

    print(json.dumps({k: ev[k] for k in (
        "ref_independent_Pa", "got_independent_Pa", "rel_error", "pass_gate",
        "ratio_cont_buggy_over_ref", "grid_truncation_rel",
        "corrected_membrane_rel_vs_ref")}, indent=2))


if __name__ == "__main__":
    main()
