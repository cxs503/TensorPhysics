"""TP-BOUSSINESQ-POINT benchmark: Boussinesq point load on an elastic half-space.

Benchmark R1 (owner 2026-12-02 benchmark line): verify that the TensorPhysics
spectral (Hankel-transform) plate-on-half-space solver, in the **D -> 0
plate-free limit**, reproduces the classical Boussinesq point-load surface
deflection

    w(r) = P (1 - nu_s^2) / (pi E_s r)          (Boussinesq 1885;
                                                 Timoshenko & Goodier 1951)

for a point load P = 1e5 N on a half-space (E_s = 100 MPa, nu_s = 0.35) at
r = 1 m.  The reference value is the textbook closed form, independently
recomputed from first principles (zero hand-copy); the implementation under
test is the point-load branch (``a = 0``) of
:func:`tensorphysics.elastic_foundation.halfspace.halfspace_plate_spectral_integrand`
integrated with the panelled oscillatory quadrature
:func:`tensorphysics.elastic_foundation.hankel.oscillatory_quad`.

The D -> 0 limit is represented numerically by the small-but-nonzero plate
stiffness ``D = D_small = 0.001 N m`` named in the case spec.  The D -> 0
correction at the relevant wavenumber (``alpha ~ 1/r = 1``) is
``O(D / (C r^3)) = 1.75e-11`` relative, i.e. nine orders of magnitude below
the 2 % tolerance, so the D = 0.001 result is the D -> 0 limit to working
precision.  (D = 0 exactly would make the integrand non-decaying and the
tail quadrature ill-posed; a small D regularises the tail without moving the
answer.)

The point load has a singularity at r = 0 (the "point-load divergence" of the
continuum foundation); the verdict quantity is therefore evaluated at
r = 1 m, away from the singularity.  The far-field 1/r decay and the D -> 0
convergence are reported as secondary (convergence / sensitivity) checks.

One-command reproduction::

    python benchmarks/TP-BOUSSINESQ-POINT/run.py --P 1e5 --Es 100e6 --nu 0.35 --r 1.0

Writes ``benchmarks/TP-BOUSSINESQ-POINT/verdict.json`` (machine-readable
PASS/FAIL) and ``artifacts/TP-BOUSSINESQ-POINT/results.json`` (full numeric
surface + figure).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:  # prefer the work-tree package over any installed copy
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.elastic_foundation.halfspace import (
    boussinesq_point_deflection,
    halfspace_foundation_modulus,
    halfspace_plate_char_length,
    halfspace_plate_spectral_integrand,
)
from tensorphysics.elastic_foundation.hankel import oscillatory_quad

BENCH = _ROOT / "benchmarks" / "TP-BOUSSINESQ-POINT"
ART = _ROOT / "artifacts" / "TP-BOUSSINESQ-POINT"

# The point-load oscillatory range (alpha_max = 100/l_hs) needs more panels
# than the 2e5 default of oscillatory_quad; raise the cap, do not change the
# quadrature rule.
N_PANEL_MAX = 2_000_000


def load_case() -> dict:
    with open(BENCH / "case.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def ref_closed_form(P: float, r: float, E_s: float, nu_s: float) -> float:
    """Boussinesq point-load deflection from first principles [m]."""
    return P * (1.0 - nu_s ** 2) / (np.pi * E_s * r)


def spectral_point_load(P: float, r: float, D: float, E_s: float,
                        nu_s: float) -> tuple[float, dict]:
    """Spectral (Hankel) plate-on-half-space deflection at radius r [m].

    Point-load branch (a = 0) of the documented spectral integrand, integrated
    with the panelled oscillatory quadrature over [0, 100/l_hs] (+ tail).
    Returns (w, meta).
    """
    C = halfspace_foundation_modulus(E_s, nu_s)
    l_hs = halfspace_plate_char_length(D, C)
    alpha_max = 100.0 / l_hs

    def integrand(alpha: float) -> float:
        return halfspace_plate_spectral_integrand(alpha, r, 0.0, D, C)

    t0 = time.time()
    res = oscillatory_quad(integrand, alpha_max, r, n_panel_max=N_PANEL_MAX)
    dt = time.time() - t0
    w = float(P) * float(res)
    meta = {
        "D_Nm": D,
        "r_m": r,
        "C_Pa_per_m": C,
        "l_hs_m": l_hs,
        "alpha_max": alpha_max,
        "n_panel": int(res.n_panel),
        "tail": float(res.tail),
        "wall_s": dt,
    }
    return w, meta


def run(P: float, E_s: float, nu_s: float, r: float, D: float) -> dict:
    # --- reference (independent, first principles) -------------------------
    w_ref = ref_closed_form(P, r, E_s, nu_s)
    w_ref_lib = boussinesq_point_deflection(P, r, E_s, nu_s)  # library cross-check
    C = halfspace_foundation_modulus(E_s, nu_s)

    # --- primary: spectral solver at the verdict radius --------------------
    w_got, meta = spectral_point_load(P, r, D, E_s, nu_s)
    rel_err = abs(w_got - w_ref) / abs(w_ref)

    # --- secondary 1: far-field 1/r decay (r -> 2 r) -----------------------
    w_far, meta_far = spectral_point_load(P, 2.0 * r, D, E_s, nu_s)
    w_far_ref = ref_closed_form(P, 2.0 * r, E_s, nu_s)
    rel_err_far = abs(w_far - w_far_ref) / abs(w_far_ref)
    ratio = w_far / w_got  # 1/r decay -> ratio ~ 1/2

    # --- secondary 2: D -> 0 convergence (D / 10) --------------------------
    D2 = D / 10.0
    w_d2, meta_d2 = spectral_point_load(P, r, D2, E_s, nu_s)
    rel_err_d2 = abs(w_d2 - w_ref) / abs(w_ref)
    # analytic D -> 0 correction at alpha ~ 1/r
    d0_correction = D / (C * r ** 3)

    verdict = "PASS" if (rel_err <= 0.02 and rel_err_far <= 0.02) else "FAIL"

    return {
        "code": "TP-BOUSSINESQ-POINT",
        "params": {"P_N": P, "E_s_Pa": E_s, "nu_s": nu_s, "r_m": r,
                   "D_Nm": D, "C_HS_Pa_per_m": C},
        "ref": {"surface_deflection_w": w_ref},
        "ref_lib_crosscheck": {"surface_deflection_w": w_ref_lib,
                               "rel_diff_vs_first_principles":
                                   abs(w_ref_lib - w_ref) / abs(w_ref)},
        "got": {"surface_deflection_w": w_got},
        "rel_error": {"surface_deflection_w": rel_err},
        "tolerance": {"rel_tol": 0.02, "quantity": "surface_deflection_w"},
        "verdict": verdict,
        "primary_meta": meta,
        "far_field": {
            "r_m": 2.0 * r,
            "got": w_far,
            "ref": w_far_ref,
            "rel_error": rel_err_far,
            "ratio_w2r_over_wr": ratio,
            "meta": meta_far,
        },
        "d_convergence": {
            "D_Nm": D2,
            "got": w_d2,
            "ref": w_ref,
            "rel_error": rel_err_d2,
            "analytic_d0_correction_rel": d0_correction,
            "meta": meta_d2,
        },
    }


def write_verdict(result: dict, mission_id: str, round_no: int) -> None:
    BENCH.mkdir(parents=True, exist_ok=True)
    verdict = {
        "mission_id": mission_id,
        "round": round_no,
        "verdict": result["verdict"],
        "ref": result["ref"],
        "got": result["got"],
        "rel_error": result["rel_error"],
        "tolerance": result["tolerance"],
        "repro_cmd": ("python benchmarks/TP-BOUSSINESQ-POINT/run.py "
                      f"--P {result['params']['P_N']:.6e} "
                      f"--Es {result['params']['E_s_Pa']:.6e} "
                      f"--nu {result['params']['nu_s']:.6e} "
                      f"--r {result['params']['r_m']:.6e} "
                      f"--D {result['params']['D_Nm']:.6e}"),
        "artifacts": [
            "benchmarks/TP-BOUSSINESQ-POINT/case.json",
            "benchmarks/TP-BOUSSINESQ-POINT/run.py",
            "benchmarks/TP-BOUSSINESQ-POINT/verdict.json",
            "artifacts/TP-BOUSSINESQ-POINT/results.json",
            "artifacts/TP-BOUSSINESQ-POINT/boussinesq_point.png",
        ],
        "notes": (
            f"Reference re-verified from first principles w = P(1-nu^2)/(pi E r) "
            f"= {result['ref']['surface_deflection_w']:.6e} m (library "
            f"boussinesq_point_deflection agrees to "
            f"{result['ref_lib_crosscheck']['rel_diff_vs_first_principles']:.1e} rel). "
            f"Spectral point-load solver (D->0 limit, D={result['params']['D_Nm']} N m, "
            f"alpha_max=100/l_hs, {result['primary_meta']['n_panel']} panels) gives "
            f"w = {result['got']['surface_deflection_w']:.6e} m, rel_error = "
            f"{result['rel_error']['surface_deflection_w']:.2e} <= 2% tolerance. "
            f"Far-field r=2r: rel_error = {result['far_field']['rel_error']:.2e}, "
            f"w(2r)/w(r) = {result['far_field']['ratio_w2r_over_wr']:.4f} (~1/2, 1/r decay). "
            f"D->0 convergence (D/10): rel_error = {result['d_convergence']['rel_error']:.2e}; "
            f"analytic D->0 correction O(D/(C r^3)) = "
            f"{result['d_convergence']['analytic_d0_correction_rel']:.1e} rel (negligible). "
            f"{'PASS' if result['verdict']=='PASS' else 'FAIL'}."
        ),
    }
    with open(BENCH / "verdict.json", "w", encoding="utf-8") as fh:
        json.dump(verdict, fh, indent=2, ensure_ascii=False)


def write_results(result: dict) -> None:
    ART.mkdir(parents=True, exist_ok=True)
    with open(ART / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    with open(BENCH / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)


def make_figure(result: dict) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = result["params"]["P_N"]
    E_s = result["params"]["E_s_Pa"]
    nu_s = result["params"]["nu_s"]
    r0 = result["params"]["r_m"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # --- panel 1: 1/r decay, solver points on the closed-form curve --------
    ax = axes[0]
    rr = np.linspace(0.4, 5.0, 200)
    w_curve = ref_closed_form(P, rr, E_s, nu_s)
    ax.plot(rr, w_curve * 1e4, "-", color="tab:blue", lw=2.0,
            label="Boussinesq closed form $P(1-\\nu^2)/(\\pi E r)$")
    ax.plot([r0, 2 * r0],
            [result["got"]["surface_deflection_w"] * 1e4,
             result["far_field"]["got"] * 1e4],
            "o", color="tab:red", ms=9, zorder=6,
            label="spectral solver (D$\\to$0)")
    ax.annotate(f"r={r0:g} m\nrel err {result['rel_error']['surface_deflection_w']:.1e}",
                (r0, result["got"]["surface_deflection_w"] * 1e4),
                textcoords="offset points", xytext=(18, -6), fontsize=8,
                arrowprops=dict(arrowstyle="-", color="gray", lw=0.8))
    ax.annotate(f"r={2*r0:g} m\nrel err {result['far_field']['rel_error']:.1e}",
                (2 * r0, result["far_field"]["got"] * 1e4),
                textcoords="offset points", xytext=(-70, 14), fontsize=8,
                arrowprops=dict(arrowstyle="-", color="gray", lw=0.8))
    ax.set_xlabel("radius r [m]")
    ax.set_ylabel("surface deflection w [$10^{-4}$ m]")
    ax.set_title("TP-BOUSSINESQ-POINT: 1/r point-load decay")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # --- panel 2: D -> 0 convergence ---------------------------------------
    ax = axes[1]
    Ds = [result["d_convergence"]["D_Nm"], result["params"]["D_Nm"]]
    errs = [result["d_convergence"]["rel_error"],
            result["rel_error"]["surface_deflection_w"]]
    ax.semilogy(Ds, errs, "o-", color="tab:purple", lw=2.0, ms=9)
    for d, e in zip(Ds, errs):
        ax.annotate(f"{e:.1e}", (d, e), textcoords="offset points",
                    xytext=(0, 9), fontsize=9, ha="center")
    ax.axhline(0.02, ls="--", color="k", label="benchmark 2 % gate")
    ax.axhline(0.15, ls=":", color="gray", label="AC3 15 % gate")
    ax.set_xlabel("plate stiffness D [N m]  (D $\\to$ 0 limit)")
    ax.set_ylabel("rel. error vs Boussinesq closed form")
    ax.set_title("D $\\to$ 0 plate-free convergence")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = ART / "boussinesq_point.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--P", type=float, default=1.0e5)
    ap.add_argument("--Es", type=float, default=1.0e8)
    ap.add_argument("--nu", type=float, default=0.35)
    ap.add_argument("--r", type=float, default=1.0)
    ap.add_argument("--D", type=float, default=1.0e-3)
    ap.add_argument("--mission-id", default="m35253")
    ap.add_argument("--round", type=int, default=1)
    args = ap.parse_args()

    t0 = time.time()
    result = run(args.P, args.Es, args.nu, args.r, args.D)
    result["wall_s_total"] = time.time() - t0
    write_verdict(result, args.mission_id, args.round)
    write_results(result)
    fig = make_figure(result)

    print("=" * 64)
    print(f"TP-BOUSSINESQ-POINT  verdict: {result['verdict']}")
    print("=" * 64)
    print(f"  C = {result['params']['C_HS_Pa_per_m']:.6e} Pa/m   "
          f"l_hs = {result['primary_meta']['l_hs_m']:.4e} m")
    print(f"  surface_deflection_w  ref={result['ref']['surface_deflection_w']:.6e}  "
          f"got={result['got']['surface_deflection_w']:.6e}  "
          f"rel_err={result['rel_error']['surface_deflection_w']:.2e}  "
          f"{'OK' if result['rel_error']['surface_deflection_w'] <= 0.02 else 'FAIL'}")
    print(f"  far-field r=2r: rel_err={result['far_field']['rel_error']:.2e}  "
          f"w(2r)/w(r)={result['far_field']['ratio_w2r_over_wr']:.4f} (~0.5)")
    print(f"  D->0 (D/10): rel_err={result['d_convergence']['rel_error']:.2e}  "
          f"(analytic D->0 corr {result['d_convergence']['analytic_d0_correction_rel']:.1e})")
    print(f"  panels: primary={result['primary_meta']['n_panel']}  "
          f"far={result['far_field']['meta']['n_panel']}  "
          f"d2={result['d_convergence']['meta']['n_panel']}")
    print(f"  wall time: {result['wall_s_total']:.1f} s   figure: {fig}")


if __name__ == "__main__":
    main()
