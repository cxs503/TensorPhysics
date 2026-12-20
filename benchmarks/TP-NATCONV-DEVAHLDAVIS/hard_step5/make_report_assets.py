"""Build zero-hand-copy summary tables and figures for Hard H7 step-5."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "artifacts" / "agentbench" / "TP-NATCONV-DEVAHLDAVIS" / "step5"
REF = {1.0e4: 2.243, 1.0e5: 4.519, 1.0e6: 8.800}


def load(name: str) -> dict:
    return json.loads((ART / name).read_text())


def diagnostics(rec: dict) -> dict:
    """Recompute secondary quantities from saved primitive arrays."""
    u = np.asarray(rec["u"], dtype=float)
    v = np.asarray(rec["v"], dtype=float)
    T = np.asarray(rec["T"], dtype=float)
    nx, ny = rec["nx"], rec["ny"]
    uc = 0.5 * (u[:-1, :] + u[1:, :])
    vc = 0.5 * (v[:, :-1] + v[:, 1:])
    imid, jmid = nx // 2, ny // 2
    h = 1.0 / nx
    psi_line = np.concatenate(([0.0], np.cumsum(uc[imid, :]) * h))
    q_hot = (8.0 / 3.0 - 3.0 * T[0, :] + (1.0 / 3.0) * T[1, :]) / h
    q_cold = (3.0 * T[-1, :] - (1.0 / 3.0) * T[-2, :]) / h
    return {
        "u_max_vertical_midline": float(np.max(np.abs(uc[imid, :]))),
        "v_max_horizontal_midline": float(np.max(np.abs(vc[:, jmid]))),
        "u_max_component": float(np.max(np.abs(uc))),
        "v_max_component": float(np.max(np.abs(vc))),
        "max_speed": float(np.max(np.hypot(uc, vc))),
        "psi_max_abs_vertical_midline": float(np.max(np.abs(psi_line))),
        "hot_cold_flux_mean_mismatch": float(abs(float(q_hot.mean() - q_cold.mean()))),
        "hot_cold_flux_max_mismatch": float(np.max(np.abs(q_hot - q_cold))),
    }


def build_summary() -> dict:
    rows = []
    for Ra, tag in ((1.0e4, "1e4"), (1.0e5, "1e5")):
        for n in (32, 64, 128):
            path = ART / f"corrected4_Ra{tag}_n{n}.json"
            if not path.exists():
                continue
            rec = load(path.name)
            row = {
                "Ra": Ra, "n": n, "nu": rec["nu"],
                "nu_order1": rec["nu_order1"], "ref_nu": REF[Ra],
                "rel_error": abs(rec["nu"] - REF[Ra]) / REF[Ra],
                "within_3pct": abs(rec["nu"] - REF[Ra]) / REF[Ra] <= 0.03,
                "dt": rec["dt"], "t_final": rec["t_final"], "steps": rec["steps"],
                "elapsed_s": rec["elapsed_s"], "steady": rec["steady"],
                "max_divergence": rec["max_divergence"],
                **diagnostics(rec),
            }
            rows.append(row)
    # Richardson extrapolation from the two finest available grids (p=2).
    extrap = {}
    for Ra in (1.0e4, 1.0e5):
        rr = [r for r in rows if r["Ra"] == Ra]
        if len(rr) >= 2:
            coarse, fine = rr[-2], rr[-1]
            ex = fine["nu"] + (fine["nu"] - coarse["nu"]) / 3.0
            extrap[str(int(Ra))] = {
                "coarse_n": coarse["n"], "fine_n": fine["n"],
                "nu_extrapolated": float(ex),
                "rel_error_vs_reference": float(abs(ex - REF[Ra]) / REF[Ra]),
            }
    legacy = load("legacy_Ra1e4_n64.json")
    legacy5 = load("legacy_Ra1e5_n64.json")
    diagnosis = load("diagnosis4_Ra1e4_n32.json")
    case_path = ROOT / "benchmarks" / "TP-NATCONV-DEVAHLDAVIS" / "case.json"
    case = json.loads(case_path.read_text())
    case_refs = {}
    for item in case["ref"]:
        q = item["quantity"]
        for token, key in (("1e4", 10000), ("1e5", 100000), ("1e6", 1000000)):
            if token in q:
                case_refs[key] = float(item["value"])
    tree = ast.parse((ROOT / "benchmarks" / "TP-NATCONV-DEVAHLDAVIS" / "run.py").read_text())
    runner_refs = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DEVAHLDAVIS_REF" for t in node.targets):
            runner_refs = {int(k): float(v) for k, v in ast.literal_eval(node.value).items()}
            break
    reference_audit = {
        "primary_source": "de Vahl Davis (1983), Int. J. Numer. Methods Fluids 3:249-264, Table 1",
        "case_json_values": case_refs,
        "runner_values": runner_refs,
        "all_three_sources_agree": case_refs == runner_refs == {10000: 2.243, 100000: 4.519, 1000000: 8.8},
        "independent_numerical_reproduction": extrap,
        "note": "No closed-form solution exists; the second audit path is a grid-refined numerical reproduction that never uses the reference values in the solver.",
    }
    (ART / "reference_audit.json").write_text(json.dumps(reference_audit, indent=2))
    return {
        "predeclared_gate": {"quantity": "hot-wall mean Nu relative error", "threshold": 0.03},
        "reference_audit": reference_audit,
        "reference": {str(int(k)): v for k, v in REF.items()},
        "rows": rows,
        "richardson_p2": extrap,
        "legacy_Ra1e4_n64": {
            "nu": legacy["got_nu"], "rel_error": legacy["rel_error"],
            "steps": legacy["run"]["steps"], "t_final": legacy["run"]["t_final"],
            "max_divergence": legacy["run"]["max_divergence"],
        },
        "legacy_Ra1e5_n64": {
            "nu": legacy5["got_nu"], "rel_error": legacy5["rel_error"],
            "steps": legacy5["run"]["steps"], "t_final": legacy5["run"]["t_final"],
            "max_divergence": legacy5["run"]["max_divergence"],
        },
        "diagnosis_Ra1e4_n32": diagnosis,
    }


def plot_grid(summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, Ra in zip(axes, (1.0e4, 1.0e5)):
        rr = [r for r in summary["rows"] if r["Ra"] == Ra]
        ns = [r["n"] for r in rr]
        nus = [r["nu"] for r in rr]
        ref = REF[Ra]
        ax.axhspan(0.97 * ref, 1.03 * ref, color="tab:green", alpha=0.15, label="±3% gate")
        ax.axhline(ref, color="black", ls="--", lw=1, label=f"de Vahl Davis {ref:.3f}")
        ax.plot(ns, nus, "o-", color="tab:blue", label="corrected MAC")
        if Ra == 1.0e4:
            ax.scatter([64], [summary["legacy_Ra1e4_n64"]["nu"]], marker="x", s=80,
                       color="tab:red", label="legacy 64²")
        for n, nu in zip(ns, nus):
            ax.annotate(f"{nu:.4f}", (n, nu), textcoords="offset points", xytext=(0, 7), ha="center")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.set_xlabel("cells per side")
        ax.set_ylabel("hot-wall mean Nu")
        ax.set_title(f"Ra={Ra:.0e}, Pr=0.71")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.savefig(ART / "nu_grid_convergence.png", dpi=160)
    plt.close(fig)


def plot_fields(Ra: int, n: int, tag: str) -> None:
    rec = load(f"corrected4_Ra{tag}_n{n}.json")
    u = np.asarray(rec["u"])
    v = np.asarray(rec["v"])
    uc = 0.5 * (u[:-1, :] + u[1:, :])
    vc = 0.5 * (v[:, :-1] + v[:, 1:])
    x = (np.arange(n) + 0.5) / n
    y = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(x, y)
    speed = np.hypot(uc, vc)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    im0 = axes[0].pcolormesh(X, Y, np.asarray(rec["T"]).T, shading="auto", cmap="coolwarm")
    axes[0].contour(X, Y, np.asarray(rec["T"]).T, levels=8, colors="k", linewidths=0.4)
    axes[0].set_title("temperature")
    fig.colorbar(im0, ax=axes[0], shrink=0.8)
    im1 = axes[1].pcolormesh(X, Y, speed.T, shading="auto", cmap="viridis")
    axes[1].set_title("speed")
    fig.colorbar(im1, ax=axes[1], shrink=0.8)
    skip = max(1, n // 16)
    axes[2].quiver(X[::skip, ::skip], Y[::skip, ::skip], uc[::skip, ::skip].T,
                   vc[::skip, ::skip].T, scale=None, width=0.004)
    axes[2].set_title("velocity vectors")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.suptitle(f"Corrected MAC, Ra={Ra:.0e}, Pr=0.71, {n}×{n}")
    fig.savefig(ART / f"fields_Ra{Ra}_n{n}.png", dpi=160)
    plt.close(fig)


def plot_history() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, Ra in zip(axes, (1.0e4, 1.0e5)):
        for n in (32, 64, 128):
            path = ART / f"corrected4_Ra{int(Ra)}_n{n}.json"
            if not path.exists():
                continue
            rec = load(path.name)
            t = np.arange(1, len(rec["nu_history"]) + 1) * rec["dt"]
            ax.plot(t, rec["nu_history"], label=f"{n}²")
        ax.axhline(REF[Ra], color="k", ls="--", label="reference")
        ax.set_xlabel("dimensionless time")
        ax.set_ylabel("hot-wall mean Nu")
        ax.set_title(f"Ra={Ra:.0e}")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(ART / "nu_history.png", dpi=160)
    plt.close(fig)


def plot_diagnosis(summary: dict) -> None:
    rows = summary["diagnosis_Ra1e4_n32"]
    labels = [r["name"] for r in rows]
    nus = [r["nu"] for r in rows]
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    ax.bar(np.arange(len(rows)), nus, color=["tab:red"] + ["tab:gray"] * 5 + ["tab:blue"])
    ax.axhline(REF[1.0e4], color="k", ls="--", label="reference 2.243")
    ax.axhspan(0.97 * REF[1.0e4], 1.03 * REF[1.0e4], color="tab:green", alpha=0.15)
    ax.set_xticks(np.arange(len(rows)), labels, rotation=25, ha="right")
    ax.set_ylabel("hot-wall mean Nu")
    ax.set_title("One-factor diagnosis, Ra=1e4, 32²")
    ax.legend()
    fig.savefig(ART / "diagnosis_one_factor.png", dpi=160)
    plt.close(fig)


def main() -> None:
    summary = build_summary()
    (ART / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_grid(summary)
    plot_fields(10000, 64, "1e4")
    plot_fields(100000, 64, "1e5")
    plot_history()
    plot_diagnosis(summary)
    print(json.dumps({"rows": summary["rows"], "richardson_p2": summary["richardson_p2"]}, indent=2))


if __name__ == "__main__":
    main()
