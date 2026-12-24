#!/usr/bin/env python
"""TP-FEM-STRUCTURAL-ANCHORS — one-click reproduction.

Runs the five classical FEM acceptance checks and writes:
    artifacts/TP-FEM-STRUCTURAL-ANCHORS/results.json   (zero-hand-copy source)
    artifacts/TP-FEM-STRUCTURAL-ANCHORS/fig_*.png      (figures)
    benchmarks/TP-FEM-STRUCTURAL-ANCHORS/verdict.json  (PASS/FAIL)

All reference values are recomputed here from their independent closed forms
(never imported from the solver) and cross-checked against the case.json table.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.fem_classical import (
    EulerBernoulliBeam2D,
    KirchhoffPlateSSSS,
    CylindricalShellBuckling,
    cantilever_tip_deflection_point_load,
    cantilever_tip_rotation_point_load,
    cantilever_tip_deflection_udl,
    cantilever_tip_rotation_udl,
    classical_cylindrical_shell_buckling_stress,
)

BENCH = _ROOT / "benchmarks" / "TP-FEM-STRUCTURAL-ANCHORS"
ART = _ROOT / "artifacts" / "TP-FEM-STRUCTURAL-ANCHORS"


def load_case() -> dict:
    with open(BENCH / "case.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# independent closed-form references (never taken from the module)
# ---------------------------------------------------------------------------
def navier_square_plate_center(a: float, t: float, E: float, nu: float, q: float,
                               n_terms: int = 41) -> float:
    """Navier double series, summed independently of the solver."""
    D = E * t ** 3 / (12.0 * (1.0 - nu ** 2))
    s = 0.0
    for i in range(n_terms):
        m = 2 * i + 1
        for j in range(n_terms):
            n = 2 * j + 1
            s += (-1.0) ** ((m + n - 2) // 2) / (m * n * (m * m + n * n) ** 2)
    return 16.0 * q * a ** 4 / (math.pi ** 6 * D) * s


def classical_shell_stress(E: float, nu: float, t: float, R: float) -> float:
    return E / math.sqrt(3.0 * (1.0 - nu ** 2)) * t / R


def moment_l2_error(beam: EulerBernoulliBeam2D, u: np.ndarray, q: float) -> float:
    L_e = beam.le
    gp = np.array([0.5 - math.sqrt(3.0 / 5.0) / 2, 0.5, 0.5 + math.sqrt(3.0 / 5.0) / 2])
    gw = np.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0])
    err_sq = 0.0
    for e in range(beam.n_elem):
        x0 = e * L_e
        w0, t0 = u[2 * e], u[2 * e + 1]
        w1, t1 = u[2 * e + 2], u[2 * e + 3]
        wpp0 = 6 * (w1 - w0) / L_e ** 2 - 2 * (2 * t0 + t1) / L_e
        wpp1 = 6 * (w0 - w1) / L_e ** 2 + 2 * (t0 + 2 * t1) / L_e
        for i in range(3):
            xi = gp[i]
            x = x0 + xi * L_e
            wpp = wpp0 + (wpp1 - wpp0) * xi
            M_fem = beam.E * beam.I * wpp
            M_ex = q * (beam.L - x) ** 2 / 2.0
            err_sq += gw[i] * L_e * (M_fem - M_ex) ** 2
    return float(math.sqrt(err_sq))


# ---------------------------------------------------------------------------
def run() -> dict:
    case = load_case()
    P = case["params"]
    beam_p, plate_p, shell_p = P["beam"], P["plate"], P["shell"]
    refs = {r["quantity"]: float(r["value"]) for r in case["ref"]}

    # ---------------- C1: cantilever tip deflection & rotation -------------
    L, E, I = beam_p["L_m"], beam_p["E_Pa"], beam_p["I_m4"]
    Pn, q = beam_p["P_N"], beam_p["q_N_per_m"]
    n_c1 = int(beam_p["n_elem_criterion"])
    beam = EulerBernoulliBeam2D(L, E, I, n_c1)
    u_pl = beam.solve_point_load(Pn)
    u_udl = beam.solve_udl(q)
    w_pl = float(beam.tip_deflection(u_pl))
    w_udl = float(beam.tip_deflection(u_udl))
    th_pl = float(beam.tip_rotation(u_pl))
    th_udl = float(beam.tip_rotation(u_udl))

    ref_w_pl = Pn * L ** 3 / (3.0 * E * I)
    ref_th_pl = Pn * L ** 2 / (2.0 * E * I)
    ref_w_udl = q * L ** 4 / (8.0 * E * I)
    ref_th_udl = q * L ** 3 / (6.0 * E * I)
    # independent cross-check against the module helper (must agree)
    assert abs(ref_w_pl / cantilever_tip_deflection_point_load(Pn, L, E, I) - 1) < 1e-14
    assert abs(ref_w_udl / cantilever_tip_deflection_udl(q, L, E, I) - 1) < 1e-14
    assert abs(ref_th_pl / cantilever_tip_rotation_point_load(Pn, L, E, I) - 1) < 1e-14
    assert abs(ref_th_udl / cantilever_tip_rotation_udl(q, L, E, I) - 1) < 1e-14

    c1_pl_err = abs(w_pl / ref_w_pl - 1.0)
    c1_udl_err = abs(w_udl / ref_w_udl - 1.0)
    c1_rot_err = max(abs(th_pl / ref_th_pl - 1.0), abs(th_udl / ref_th_udl - 1.0))

    # ---------------- C2: bending-moment convergence order -----------------
    n_list = list(beam_p["n_elem_convergence"])
    errs = []
    for n in n_list:
        b = EulerBernoulliBeam2D(L, E, I, n)
        errs.append(moment_l2_error(b, b.solve_udl(q), q))
    h = np.array([L / n for n in n_list])
    slope = float(np.polyfit(np.log(h), np.log(errs), 1)[0])
    c2_ok = 1.9 <= slope <= 2.1

    # ---------------- C3: simply-supported plate centre deflection ----------
    a, tp, Ep, nu_p, qp = (plate_p["a_m"], plate_p["t_m"], plate_p["E_Pa"],
                           plate_p["nu"], plate_p["q_Pa"])
    n_plate = int(plate_p["n_elem_per_side"])
    plate = KirchhoffPlateSSSS(a, tp, Ep, nu_p, n_plate)
    w_plate = float(plate.center_deflection(qp))
    ref_plate = navier_square_plate_center(a, tp, Ep, nu_p, qp)
    c3_err = abs(w_plate / ref_plate - 1.0)
    plate_conv = []
    for n in (4, 8, 12, 16, 20, 24, 32):
        pl = KirchhoffPlateSSSS(a, tp, Ep, nu_p, n)
        wv = pl.center_deflection(qp)
        plate_conv.append({"n_elem_per_side": n,
                           "center_deflection_m": float(wv),
                           "rel_error": float(abs(wv / ref_plate - 1.0))})

    # ---------------- C4: cylindrical shell FEM buckling --------------------
    R, Ls, ts, Es, nus = (shell_p["R_m"], shell_p["L_m"], shell_p["t_m"],
                          shell_p["E_Pa"], shell_p["nu"])
    n_ax = int(shell_p["n_axial"])
    n_theta = int(shell_p["n_circ_elements"])
    shell = CylindricalShellBuckling(R, Ls, ts, Es, nus,
                                     n_axial=n_ax, n_circ=100,
                                     n_circ_elements=n_theta)
    fem = shell.fem_buckling_analysis()
    ref_shell = classical_shell_stress(Es, nus, ts, R)
    c4_err = abs(fem["sigma_cr"] / ref_shell - 1.0)
    ring_sweep = []
    for nth in shell_p["ring_size_sweep"]:
        s2 = CylindricalShellBuckling(R, Ls, ts, Es, nus, n_axial=n_ax,
                                      n_circ=100, n_circ_elements=int(nth))
        r2 = s2.fem_buckling_analysis()
        ring_sweep.append({"n_theta_elements": int(nth),
                           "sigma_cr_Pa": float(r2["sigma_cr"]),
                           "n_crit": int(r2["n_crit"]),
                           "nyquist_n": int(r2["nyquist_n"])})
    axial_sweep = []
    for nax in (8, 16, 32, 48):
        s3 = CylindricalShellBuckling(R, Ls, ts, Es, nus, n_axial=int(nax),
                                      n_circ=100, n_circ_elements=n_theta)
        r3 = s3.fem_buckling_analysis()
        axial_sweep.append({"n_axial": int(nax),
                            "sigma_cr_Pa": float(r3["sigma_cr"]),
                            "n_crit": int(r3["n_crit"]),
                            "rel_error": float(abs(r3["sigma_cr"] / ref_shell - 1.0))})
    # closed-form Donnell minimum (corrected C = E t) for cross-check
    donnell_min = shell.analytical_min_buckling(m_max=80)
    per_n = [{"n": int(r["n"]), "sigma_cr_Pa": float(r["sigma_cr"]),
              "N_cr_N_per_m": float(r["N_cr"]), "m_crit": int(r["m_crit"])}
             for r in fem["per_n"]]

    # ---------------- C5: negative control (no BCs) -------------------------
    cond_beam = float(EulerBernoulliBeam2D(L, E, I, 8).condition_number_no_bc())
    cond_plate = float(KirchhoffPlateSSSS(a, tp, Ep, nu_p, 4).condition_number_no_bc())
    shell_nc = CylindricalShellBuckling(R, Ls, ts, Es, nus, n_axial=8,
                                        n_circ=100, n_circ_elements=n_theta)
    cond_shell = float(shell_nc.condition_number_no_bc())
    c5_min = float(case["tolerance"]["C5_no_bc_condition_number_min"]["min"])
    c5_ok = cond_beam > c5_min and cond_plate > c5_min and cond_shell > c5_min

    # ---------------- verdict table -----------------------------------------
    checks = {
        "C1_cantilever_tip_deflection_point_load_m": {
            "ref": ref_w_pl, "got": w_pl, "rel_error": c1_pl_err,
            "tol_rel": case["tolerance"]["C1_cantilever_tip_deflection_point_load_m"]["rel_tol"],
            "pass": bool(c1_pl_err <= case["tolerance"]["C1_cantilever_tip_deflection_point_load_m"]["rel_tol"]),
        },
        "C1_cantilever_tip_deflection_udl_m": {
            "ref": ref_w_udl, "got": w_udl, "rel_error": c1_udl_err,
            "tol_rel": case["tolerance"]["C1_cantilever_tip_deflection_udl_m"]["rel_tol"],
            "pass": bool(c1_udl_err <= case["tolerance"]["C1_cantilever_tip_deflection_udl_m"]["rel_tol"]),
        },
        "C2_convergence_slope": {
            "ref": 2.0, "got": slope, "abs_error": abs(slope - 2.0),
            "window": case["tolerance"]["C2_convergence_slope"]["abs_range"],
            "pass": bool(c2_ok),
        },
        "C3_plate_center_deflection_navier_m": {
            "ref": ref_plate, "got": w_plate, "rel_error": c3_err,
            "tol_rel": case["tolerance"]["C3_plate_center_deflection_navier_m"]["rel_tol"],
            "pass": bool(c3_err <= case["tolerance"]["C3_plate_center_deflection_navier_m"]["rel_tol"]),
        },
        "C4_shell_buckling_stress_classical_Pa": {
            "ref": ref_shell, "got": float(fem["sigma_cr"]), "rel_error": c4_err,
            "tol_rel": case["tolerance"]["C4_shell_buckling_stress_classical_Pa"]["rel_tol"],
            "n_theta_elements": int(fem["n_theta_elements"]),
            "n_crit": int(fem["n_crit"]),
            "pass": bool(c4_err <= case["tolerance"]["C4_shell_buckling_stress_classical_Pa"]["rel_tol"]
                         and fem["n_theta_elements"] >= 64),
        },
        "C5_no_bc_condition_number_min": {
            "ref": c5_min, "got": min(cond_beam, cond_plate, cond_shell),
            "beam_cond": cond_beam, "plate_cond": cond_plate, "shell_cond": cond_shell,
            "pass": bool(c5_ok),
        },
    }
    verdict_str = "PASS" if all(c["pass"] for c in checks.values()) else "FAIL"

    # ref table vs independent recomputation
    ref_table_check = {
        "C1_cantilever_tip_deflection_point_load_m": abs(ref_w_pl / refs["C1_cantilever_tip_deflection_point_load_m"] - 1),
        "C1_cantilever_tip_deflection_udl_m": abs(ref_w_udl / refs["C1_cantilever_tip_deflection_udl_m"] - 1),
        "C3_plate_center_deflection_navier_m": abs(ref_plate / refs["C3_plate_center_deflection_navier_m"] - 1),
        "C4_shell_buckling_stress_classical_Pa": abs(ref_shell / refs["C4_shell_buckling_stress_classical_Pa"] - 1),
    }

    results = {
        "code": case["code"],
        "mission_id": 34216,
        "params": P,
        "criteria": checks,
        "verdict": verdict_str,
        "beam": {
            "n_elem_criterion": n_c1,
            "tip_deflection_point_load_m": w_pl,
            "tip_rotation_point_load_rad": th_pl,
            "tip_deflection_udl_m": w_udl,
            "tip_rotation_udl_rad": th_udl,
            "ref_tip_deflection_point_load_m": ref_w_pl,
            "ref_tip_rotation_point_load_rad": ref_th_pl,
            "ref_tip_deflection_udl_m": ref_w_udl,
            "ref_tip_rotation_udl_rad": ref_th_udl,
            "rotation_rel_error": c1_rot_err,
            "convergence": {"n_elem": n_list,
                            "moment_l2_error": [float(e) for e in errs],
                            "h_m": [float(v) for v in h],
                            "loglog_slope": slope},
        },
        "plate": {
            "n_elem_per_side": n_plate,
            "center_deflection_m": w_plate,
            "navier_reference_m": ref_plate,
            "convergence": plate_conv,
        },
        "shell": {
            "n_axial": n_ax,
            "n_theta_elements": n_theta,
            "nyquist_n": int(fem["nyquist_n"]),
            "sigma_fem_Pa": float(fem["sigma_cr"]),
            "N_cr_fem_N_per_m": float(fem["N_cr"]),
            "n_crit": int(fem["n_crit"]),
            "m_crit_sign_count": int(fem["m_crit"]),
            "critical_wave_resolved": bool(fem["critical_wave_resolved"]),
            "w_nodes_crit": [float(v) for v in fem["w_nodes_crit"]],
            "sigma_classical_Pa": ref_shell,
            "sigma_donnell_closed_form_Pa": float(donnell_min["sigma_cr"]),
            "ring_sweep": ring_sweep,
            "axial_sweep": axial_sweep,
            "per_n": per_n,
        },
        "negative_control": {
            "beam_cond": cond_beam,
            "plate_cond": cond_plate,
            "shell_cond": cond_shell,
            "threshold": c5_min,
        },
        "ref_table_vs_recomputed_rel_diff": ref_table_check,
        "all_pass": verdict_str == "PASS",
    }
    return results


# ---------------------------------------------------------------------------
def make_figures(results: dict) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ART.mkdir(parents=True, exist_ok=True)
    figs = []

    # ---- fig 1: beam convergence + moment error -----------------------------
    conv = results["beam"]["convergence"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    n = np.array(conv["n_elem"])
    err = np.array(conv["moment_l2_error"])
    ax1.loglog(n, err, "o-", label="bending-moment $L_2$ error [N m]")
    ax1.loglog(n, err[0] * (n[0] / n) ** 2.0, "k--", lw=1,
               label=r"reference slope $-2$ ($O(h^2)$)")
    ax1.set_xlabel("number of beam elements $N$")
    ax1.set_ylabel(r"$\|M_h - M_{ex}\|_{L_2}$ [N m]")
    ax1.set_title(f"(a) Cantilever UDL convergence, slope={conv['loglog_slope']:.4f}")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=8)

    n_e = np.array([4, 8, 16, 32])
    beams = [EulerBernoulliBeam2D(2.0, 2.06e11, 4.1666666666666665e-09, int(k))
             for k in n_e]
    w_fem = [b.tip_deflection(b.solve_udl(500.0)) for b in beams]
    w_ref = 500.0 * 2.0 ** 4 / (8 * 2.06e11 * 4.1666666666666665e-09)
    ax2.plot(n_e, [abs(w / w_ref - 1) for w in w_fem], "s-", color="tab:orange")
    ax2.set_xscale("log"); ax2.set_yscale("log")
    ax2.set_xlabel("number of beam elements $N$")
    ax2.set_ylabel("relative tip-deflection error")
    ax2.set_title("(b) Cantilever tip deflection vs $qL^4/(8EI)$")
    ax2.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    p = ART / "fig1_beam_convergence.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    figs.append(str(p))

    # ---- fig 2: plate centre deflection convergence -------------------------
    pc = results["plate"]["convergence"]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ne = np.array([r["n_elem_per_side"] for r in pc])
    rel = np.array([r["rel_error"] for r in pc])
    ax.loglog(ne, 100 * rel, "o-", label="bicubic Hermite FEM")
    ax.loglog(ne, 100 * rel[0] * (ne[0] / ne) ** 2.0, "k--", lw=1, label=r"$O(h^2)$")
    ax.axhline(2.0, color="red", ls=":", lw=1.2, label="C3 criterion 2%")
    ax.axvline(16, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("elements per side $N$")
    ax.set_ylabel("centre-deflection error [%]")
    ax.set_title("Kirchhoff SSSS plate: centre deflection vs Navier series")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = ART / "fig2_plate_convergence.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    figs.append(str(p))

    # ---- fig 3: shell buckling sigma_cr vs circumferential wave number ------
    per_n = results["shell"]["per_n"]
    nn = np.array([r["n"] for r in per_n])
    sg = np.array([r["sigma_cr_Pa"] for r in per_n]) / 1e6
    ref = results["shell"]["sigma_classical_Pa"] / 1e6
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.plot(nn, sg, "o-", ms=3, label="mixed $(w,\\Phi)$ strip FEM, $N_\\theta=64$")
    ax.axhline(ref, color="red", ls="--", lw=1.2,
               label=f"classical T&G {ref:.2f} MPa")
    ax.axhline(results["shell"]["sigma_donnell_closed_form_Pa"] / 1e6,
               color="green", ls=":", lw=1.0, label="Donnell closed-form minimum")
    ax.axvline(results["shell"]["n_crit"], color="gray", ls="--", lw=0.8)
    ax.set_xlabel("circumferential wave number $n$")
    ax.set_ylabel(r"critical stress $\sigma_{cr}$ [MPa]")
    ax.set_ylim(0, min(6 * ref, max(sg) * 1.05))
    ax.set_title("Cylindrical shell axial buckling: FEM vs closed forms")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = ART / "fig3_shell_buckling_vs_n.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    figs.append(str(p))

    # ---- fig 4: shell mesh convergence + negative control -------------------
    ax_sw = results["shell"]["axial_sweep"]
    rs = results["shell"]["ring_sweep"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    nax = np.array([r["n_axial"] for r in ax_sw])
    rel_ax = np.array([r["rel_error"] for r in ax_sw])
    ax1.semilogy(nax, np.maximum(rel_ax, 1e-12), "o-")
    ax1.axhline(0.05, color="red", ls=":", label="C4 criterion 5%")
    ax1.set_xlabel("axial elements $N_x$")
    ax1.set_ylabel("rel. error vs classical $\\sigma_{cr}$")
    ax1.set_title("(a) Shell FEM axial convergence ($N_\\theta=64$)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    labels = ["beam", "plate", "shell"]
    conds = [results["negative_control"]["beam_cond"],
             results["negative_control"]["plate_cond"],
             results["negative_control"]["shell_cond"]]
    ax2.bar(labels, conds, color=["tab:blue", "tab:orange", "tab:green"])
    ax2.axhline(1e14, color="red", ls="--", lw=1.2, label=r"threshold $10^{14}$")
    ax2.set_yscale("log")
    ax2.set_ylabel("SVD condition number (no BCs)")
    ax2.set_title("(b) Negative control: unrestrained stiffness is singular")
    ax2.grid(alpha=0.3, axis="y")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    p = ART / "fig4_mesh_and_negative_control.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    figs.append(str(p))
    return figs


def write_verdict(results: dict, figs: list) -> None:
    crit = results["criteria"]
    verdict = {
        "mission_id": 34216,
        "anchor": "BENCH-TP-FEM-STRUCTURAL-ANCHORS",
        "campaign": "P147-W2-N02-FEM-STRUCTURAL",
        "verdict": results["verdict"],
        "ref": {"C1_tip_deflection_point_load_m": crit["C1_cantilever_tip_deflection_point_load_m"]["ref"],
                "C1_tip_deflection_udl_m": crit["C1_cantilever_tip_deflection_udl_m"]["ref"],
                "C2_slope": 2.0,
                "C3_plate_center_deflection_m": crit["C3_plate_center_deflection_navier_m"]["ref"],
                "C4_shell_buckling_stress_Pa": crit["C4_shell_buckling_stress_classical_Pa"]["ref"],
                "C5_cond_min": crit["C5_no_bc_condition_number_min"]["ref"]},
        "got": {"C1_tip_deflection_point_load_m": crit["C1_cantilever_tip_deflection_point_load_m"]["got"],
                "C1_tip_deflection_udl_m": crit["C1_cantilever_tip_deflection_udl_m"]["got"],
                "C2_slope": crit["C2_convergence_slope"]["got"],
                "C3_plate_center_deflection_m": crit["C3_plate_center_deflection_navier_m"]["got"],
                "C4_shell_buckling_stress_Pa": crit["C4_shell_buckling_stress_classical_Pa"]["got"],
                "C5_beam_cond": results["negative_control"]["beam_cond"],
                "C5_plate_cond": results["negative_control"]["plate_cond"],
                "C5_shell_cond": results["negative_control"]["shell_cond"]},
        "rel_error": {"C1_point_load": crit["C1_cantilever_tip_deflection_point_load_m"]["rel_error"],
                      "C1_udl": crit["C1_cantilever_tip_deflection_udl_m"]["rel_error"],
                      "C2_slope_abs": crit["C2_convergence_slope"]["abs_error"],
                      "C3_plate": crit["C3_plate_center_deflection_navier_m"]["rel_error"],
                      "C4_shell": crit["C4_shell_buckling_stress_classical_Pa"]["rel_error"]},
        "criteria": {k: c["pass"] for k, c in crit.items()},
        "repro_cmd": "python benchmarks/TP-FEM-STRUCTURAL-ANCHORS/run.py",
        "artifacts": [
            "benchmarks/TP-FEM-STRUCTURAL-ANCHORS/case.json",
            "benchmarks/TP-FEM-STRUCTURAL-ANCHORS/run.py",
            "benchmarks/TP-FEM-STRUCTURAL-ANCHORS/verdict.json",
            "artifacts/TP-FEM-STRUCTURAL-ANCHORS/results.json",
        ] + [str(pathlib.Path(f).relative_to(_ROOT)) for f in figs],
        "notes": (
            "Reference values recomputed independently in run.py from closed forms "
            "(Euler-Bernoulli delta=PL^3/3EI and qL^4/8EI; Navier double series; "
            "Sigma_cr=E/sqrt(3(1-nu^2)) t/R) and cross-checked against case.json "
            f"(max rel diff {max(results['ref_table_vs_recomputed_rel_diff'].values()):.2e}). "
            "C4 uses the mixed (w,Phi) cubic-Hermite strip FEM with a ring of 64 "
            "circumferential elements (Nyquist n=32, critical n=14 < 32). "
            "The Donnell membrane stiffness was corrected to C=E*t in this mission "
            "(previously E*t/(1-nu^2), which inflated the closed-form minimum by "
            "sqrt(1/(1-nu^2))=1.0483, i.e. 4.83% for nu=0.3)."
        ),
    }
    with open(BENCH / "verdict.json", "w", encoding="utf-8") as fh:
        json.dump(verdict, fh, indent=2)
        fh.write("\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mission-id", default="m34216")
    args = ap.parse_args()

    ART.mkdir(parents=True, exist_ok=True)
    results = run()
    with open(ART / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=float)
        fh.write("\n")
    figs = make_figures(results)
    results["figures"] = [str(pathlib.Path(f).relative_to(_ROOT)) for f in figs]
    write_verdict(results, figs)
    with open(ART / "results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=float)
        fh.write("\n")

    print("=" * 72)
    print(f"TP-FEM-STRUCTURAL-ANCHORS  verdict: {results['verdict']}")
    print("=" * 72)
    for k, c in results["criteria"].items():
        tgt = c.get("ref")
        extra = f"ref={tgt:.6g} got={c['got']:.6g}" if isinstance(tgt, (int, float)) and not isinstance(tgt, bool) else ""
        err = c.get("rel_error", c.get("abs_error"))
        err_s = f"{err:.3e}" if isinstance(err, (int, float)) and not isinstance(err, bool) else "-"
        print(f"  {k:42s} {'OK' if c['pass'] else 'FAIL'}  {extra}  err={err_s}")
    print(f"  shell n_crit={results['shell']['n_crit']} "
          f"(N_theta={results['shell']['n_theta_elements']}, nyquist={results['shell']['nyquist_n']})")
    print(f"  negative control conds: beam={results['negative_control']['beam_cond']:.2e} "
          f"plate={results['negative_control']['plate_cond']:.2e} "
          f"shell={results['negative_control']['shell_cond']:.2e}")
    print(f"  artifacts: {ART}/results.json")


if __name__ == "__main__":
    main()
