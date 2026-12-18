"""TP-CLAPEYRON-MELT benchmark: pressure melting of ice Ih vs Clausius-Clapeyron.

Benchmark R1 (owner 2026-12-02 benchmark line): verify that the TensorPhysics
ice-contact pressure-melting capability
``tensorphysics.ice_contact.pressure_melting`` reproduces the textbook
Clausius-Clapeyron physics for ice Ih:

* the local slope ``dT_melt/dp = T_melt (v_water - v_ice) / L_f`` is negative
  (melting contracts specific volume) and equals -0.07415332 K/MPa at the
  triple point (Hobbs 1974, *Ice Physics*; standard value ~ -0.074 K/MPa);
* the exact integral ``T(p) = T_ref exp(Delta_v (p - p_ref) / L_f)`` gives
  ``T(100 MPa) = 265.834417 K`` (depression 7.3156 K), and an *independent*
  classical RK4 march of the Clapeyron ODE ``dT/dp = T Delta_v / L_f``
  (200 steps) reproduces it to machine precision.

The reference values are re-derived inside this script from the raw physical
parameters (rho_ice, rho_water, L_f, T_ref) in ``case.json`` -- they are not
copied from the module under test, so the check is not circular.

One-command reproduction::

    python benchmarks/TP-CLAPEYRON-MELT/run.py --p_end 1e8 --n_steps 200

Writes ``benchmarks/TP-CLAPEYRON-MELT/verdict.json`` (machine-readable
PASS/FAIL) and ``artifacts/TP-CLAPEYRON-MELT/results.json`` +
``artifacts/TP-CLAPEYRON-MELT/melt_curve.png`` (full numeric surface + figure).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:  # prefer the work-tree package over any installed copy
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.ice_contact.pressure_melting import (  # noqa: E402
    clapeyron_slope,
    integrate_melt_temperature,
    melt_temperature,
)
from tensorphysics.ice_contact.properties import IceWaterProperties  # noqa: E402

BENCH = _ROOT / "benchmarks" / "TP-CLAPEYRON-MELT"
ART = _ROOT / "artifacts" / "TP-CLAPEYRON-MELT"


def independent_reference(params: dict) -> dict:
    """Re-derive both reference quantities from raw physical parameters only.

    Uses no TensorPhysics code: pure arithmetic on rho_ice / rho_water / L_f /
    T_ref plus a hand-rolled RK4, so it is independent of the module under
    test.
    """
    t_ref = float(params["T_ref_K"])
    l_f = float(params["L_fusion_J_kg"])
    rho_i = float(params["rho_ice_kg_m3"])
    rho_w = float(params["rho_water_kg_m3"])
    p_end = float(params["p_end_Pa"])
    n_steps = int(params["n_steps_rk4"])

    dv = 1.0 / rho_w - 1.0 / rho_i  # m^3/kg, negative for ice Ih
    slope_k_pa = t_ref * dv / l_f  # K/Pa at the reference point
    t_closed = t_ref * math.exp(dv * p_end / l_f)

    # hand-rolled classical RK4 on dT/dp = T * dv / L_f
    dp = p_end / n_steps
    t = t_ref
    for _ in range(n_steps):
        k1 = dv / l_f * t
        k2 = dv / l_f * (t + 0.5 * dp * k1)
        k3 = dv / l_f * (t + 0.5 * dp * k2)
        k4 = dv / l_f * (t + dp * k3)
        t += (dp / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return {
        "clapeyron_slope_dT_dp": slope_k_pa * 1.0e6,  # K/MPa
        "melt_temperature_at_100MPa": t_closed,
        "rk4_melt_temperature_at_100MPa": t,
        "delta_v_m3_kg": dv,
        "exponent": dv * p_end / l_f,
        "depression_K": t_ref - t_closed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p_end", type=float, default=1.0e8, help="end pressure [Pa]")
    ap.add_argument("--n_steps", type=int, default=200, help="RK4 steps")
    args = ap.parse_args()

    case = json.loads((BENCH / "case.json").read_text())
    params = dict(case["params"])
    params["p_end_Pa"] = args.p_end
    params["n_steps_rk4"] = args.n_steps

    t0 = time.time()
    props = IceWaterProperties(
        melting_temperature=params["T_ref_K"],
        latent_heat_fusion=params["L_fusion_J_kg"],
        rho_ice=params["rho_ice_kg_m3"],
        rho_water=params["rho_water_kg_m3"],
    )

    # --- implementation under test (TensorPhysics module) ---
    got_slope = clapeyron_slope(props) * 1.0e6  # K/MPa
    got_closed = melt_temperature(args.p_end, props)
    p_grid, t_grid = integrate_melt_temperature(args.p_end, args.n_steps, props)
    got_rk4 = t_grid[-1]

    # --- independent reference (raw parameters, no module code) ---
    ref = independent_reference(params)
    ref_slope = ref["clapeyron_slope_dT_dp"]
    ref_closed = ref["melt_temperature_at_100MPa"]
    ref_rk4 = ref["rk4_melt_temperature_at_100MPa"]

    # --- verdict quantities (machine-inserted ref table) ---
    ref_table = {r["quantity"]: r["value"] for r in case["ref"]}
    tol = case["tolerance"]
    got = {
        "clapeyron_slope_dT_dp": got_slope,
        "melt_temperature_at_100MPa": got_closed,
    }
    rel_error = {
        q: abs(got[q] - ref_table[q]) / abs(ref_table[q]) for q in ref_table
    }
    verdict = "PASS" if all(
        rel_error[q] <= tol["rel_tol"] for q in ref_table
    ) else "FAIL"

    # --- convergence / sensitivity surface ---
    conv = []
    for n in (10, 20, 50, 100, 200, 400):
        _, tg = integrate_melt_temperature(args.p_end, n, props)
        conv.append(
            {
                "n_steps": n,
                "rk4_T_end_K": tg[-1],
                "rel_error_vs_closed_form": abs(tg[-1] - got_closed) / abs(got_closed),
            }
        )
    # linear (tangent) approximation error at 100 MPa, for context
    from tensorphysics.ice_contact.pressure_melting import melt_temperature_linear

    lin_err = abs(melt_temperature_linear(args.p_end, props) - got_closed) / abs(got_closed)

    elapsed = time.time() - t0
    results = {
        "case": case["code"],
        "params": params,
        "ref": {
            "clapeyron_slope_dT_dp_K_per_MPa": ref_slope,
            "melt_temperature_at_100MPa_K": ref_closed,
            "rk4_melt_temperature_at_100MPa_K": ref_rk4,
            "delta_v_m3_kg": ref["delta_v_m3_kg"],
            "exponent": ref["exponent"],
            "depression_K": ref["depression_K"],
        },
        "got": {
            "clapeyron_slope_dT_dp_K_per_MPa": got_slope,
            "melt_temperature_at_100MPa_K": got_closed,
            "rk4_melt_temperature_at_100MPa_K": got_rk4,
        },
        "rel_error": {
            "clapeyron_slope_dT_dp": rel_error["clapeyron_slope_dT_dp"],
            "melt_temperature_at_100MPa": rel_error["melt_temperature_at_100MPa"],
            "rk4_vs_closed_form": abs(got_rk4 - got_closed) / abs(got_closed),
            "independent_rk4_vs_module_rk4": abs(ref_rk4 - got_rk4) / abs(got_rk4),
        },
        "tolerance": tol,
        "verdict": verdict,
        "rk4_convergence": conv,
        "linear_tangent_rel_error_at_100MPa": lin_err,
        "elapsed_s": elapsed,
        "curve": {"p_MPa": [p / 1e6 for p in p_grid], "T_K": list(t_grid)},
    }

    ART.mkdir(parents=True, exist_ok=True)
    (ART / "results.json").write_text(json.dumps(results, indent=2))

    # --- figure: melting curve closed form vs RK4 + slope inset ---
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        p_mpa = [p / 1e6 for p in p_grid]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        ax1.plot(p_mpa, t_grid, "o", ms=3, label="RK4 march (200 steps)")
        import numpy as np

        p_fine = np.linspace(0.0, args.p_end, 400)
        t_fine = [melt_temperature(float(p), props) for p in p_fine]
        ax1.plot(p_fine / 1e6, t_fine, "-", lw=1.5, label="closed form T(p)")
        ax1.axhline(273.15, color="grey", ls=":", lw=0.8)
        ax1.set_xlabel("pressure [MPa]")
        ax1.set_ylabel("melting temperature [K]")
        ax1.set_title("Ice Ih melting line (Clapeyron, constant dv, Lf)")
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.3)

        ax2.plot(p_mpa, [273.15 - t for t in t_grid], "o", ms=3, label="RK4 depression")
        ax2.plot(p_fine / 1e6, [273.15 - t for t in t_fine], "-", lw=1.5, label="closed form")
        ax2.set_xlabel("pressure [MPa]")
        ax2.set_ylabel("melting-point depression [K]")
        ax2.set_title(f"depression at 100 MPa = {ref['depression_K']:.4f} K")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(ART / "melt_curve.png", dpi=140)
        plt.close(fig)
        results["figure"] = "artifacts/TP-CLAPEYRON-MELT/melt_curve.png"
    except Exception as exc:  # figure is not the verdict path
        results["figure_error"] = repr(exc)

    (ART / "results.json").write_text(json.dumps(results, indent=2))

    verdict_doc = {
        "mission_id": "m32896",
        "round": 1,
        "verdict": verdict,
        "ref": {
            "clapeyron_slope_dT_dp": ref_table["clapeyron_slope_dT_dp"],
            "melt_temperature_at_100MPa": ref_table["melt_temperature_at_100MPa"],
        },
        "got": got,
        "rel_error": {
            "clapeyron_slope_dT_dp": rel_error["clapeyron_slope_dT_dp"],
            "melt_temperature_at_100MPa": rel_error["melt_temperature_at_100MPa"],
        },
        "tolerance": tol,
        "repro_cmd": f"python benchmarks/TP-CLAPEYRON-MELT/run.py --p_end {args.p_end:g} --n_steps {args.n_steps}",
        "artifacts": [
            "benchmarks/TP-CLAPEYRON-MELT/case.json",
            "benchmarks/TP-CLAPEYRON-MELT/run.py",
            "benchmarks/TP-CLAPEYRON-MELT/verdict.json",
            "artifacts/TP-CLAPEYRON-MELT/results.json",
            "artifacts/TP-CLAPEYRON-MELT/melt_curve.png",
        ],
        "notes": (
            "Reference values re-derived inside run.py from raw parameters "
            "(rho_ice=916.8, rho_water=999.8, L_f=333550 J/kg, T_ref=273.15 K) "
            "with no module code: slope = 273.15*(1/999.8-1/916.8)/333550 = "
            f"{ref_slope:.8f} K/MPa (spec -0.07415332, rel "
            f"{abs(ref_slope - ref_table['clapeyron_slope_dT_dp'])/abs(ref_table['clapeyron_slope_dT_dp']):.2e}); "
            f"T(100 MPa) = 273.15*exp(dv*1e8/L_f) = {ref_closed:.6f} K (spec 265.834417, rel "
            f"{abs(ref_closed - ref_table['melt_temperature_at_100MPa'])/abs(ref_table['melt_temperature_at_100MPa']):.2e}). "
            f"Module under test (tensorphysics.ice_contact.pressure_melting): slope rel_error "
            f"{rel_error['clapeyron_slope_dT_dp']:.2e}, T(100 MPa) rel_error "
            f"{rel_error['melt_temperature_at_100MPa']:.2e} (tolerance 2%). "
            f"Independent hand-rolled RK4 (200 steps) vs module RK4: rel "
            f"{abs(ref_rk4 - got_rk4)/abs(got_rk4):.2e}; module RK4 vs closed form: rel "
            f"{abs(got_rk4 - got_closed)/abs(got_closed):.2e}. "
            f"RK4 convergence: n=10 rel {conv[0]['rel_error_vs_closed_form']:.1e} -> n=400 rel "
            f"{conv[-1]['rel_error_vs_closed_form']:.1e} (4th-order decay). "
            f"Linear tangent approximation error at 100 MPa = {lin_err:.2e} (context only). "
            + ("PASS." if verdict == "PASS" else "FAIL.")
        ),
    }
    (BENCH / "verdict.json").write_text(json.dumps(verdict_doc, indent=2))

    print(json.dumps({"verdict": verdict, "rel_error": rel_error, "elapsed_s": elapsed}, indent=2))
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
