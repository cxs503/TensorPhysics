"""TP-PLATE-BUCKLING-ULS benchmark: ULS check for a simply supported
rectangular plate under uniform load vs Timoshenko & Gere closed form.

Benchmark R1 (owner 2026-12-02 benchmark line): verify that the TensorPhysics
``plate_buckling`` capability reproduces the Timoshenko & Gere closed form for
the critical buckling load of a simply supported (SSSS) rectangular plate under
uniform longitudinal compression,

    N_cr = k pi^2 D / b^2,   D = E t^3 / (12 (1 - nu^2)),   k = 4.0 (SSSS, a/b >= 1)

and perform the ultimate limit state (ULS) check: the plate's ultimate capacity
in uniform compression is the *buckling* limit ``N_cr``, which governs over the
yield capacity ``N_yield = sigma_y * t`` for this geometry (sigma_cr = 72.3 MPa
<< sigma_y = 355 MPa).

Reference re-verification (step 0 of the benchmark contract)
-----------------------------------------------------------
* design value (machine-inserted): ``N_cr = 1,000,000 N/m``
* verified value: ``N_cr = 723,047.94 N/m``
  = ``4 * pi^2 * [2e11 * 0.01^3 / (12 * (1 - 0.3^2))] / 1.0^2``
  (Timoshenko & Gere, Theory of Elastic Stability, Sec. 9.2 / Table 9.1,
  ``k = 4.0`` for a simply supported plate, ``a/b >= 1``)
* the design value is 38.3 % above the closed form and is inconsistent with the
  specified geometry (``a=2, b=1, t=0.01, E=2e11, nu=0.3``: it would require
  ``k = 5.532``, which is not a half-wave count of the SSSS plate); the verified
  value is used as the reference (see ``verdict.notes``).

One-command reproduction::

    python benchmarks/TP-PLATE-BUCKLING-ULS/run.py

Writes ``benchmarks/TP-PLATE-BUCKLING-ULS/verdict.json`` (machine-readable
PASS/FAIL) and ``artifacts/TP-PLATE-BUCKLING-ULS/results.json`` (full numeric
results + figure).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.plate_buckling.benchmarks import (
    dnv_rp_c201_elastic_buckling,
    euler_buckling_stress,
    ritz_buckling_stress,
)
from tensorphysics.plate_buckling.core import PlateGeometry

BENCH = _ROOT / "benchmarks" / "TP-PLATE-BUCKLING-ULS"
ART = _ROOT / "artifacts" / "TP-PLATE-BUCKLING-ULS"


def load_case() -> dict:
    with open(BENCH / "case.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def reference_map(case: dict) -> dict:
    """quantity -> (value, source) from the machine-inserted ref table."""
    return {r["quantity"]: (float(r["value"]), r["source"]) for r in case["ref"]}


# ---------------------------------------------------------------------------
# Reference re-verification: four independent closed-form evaluations
# ---------------------------------------------------------------------------
def independent_closed_form(a: float, b: float, t: float, E: float,
                            nu: float) -> float:
    """Fully independent closed-form ``N_cr`` (no TensorPhysics code path).

    ``N_cr = k pi^2 D / b^2`` with ``k = 4.0`` (SSSS, ``a/b >= 1``) and
    ``D = E t^3 / (12 (1 - nu^2))``.
    """
    D = E * t**3 / (12.0 * (1.0 - nu**2))
    return 4.0 * np.pi**2 * D / b**2


def verify_reference(a: float, b: float, t: float, E: float, nu: float,
                     design_value: float) -> dict:
    """Four-way independent re-computation of the reference ``N_cr``.

    Returns the four evaluations, their spread and the verdict on the design
    value (``design_value`` is the machine-inserted 1e6 N/m).
    """
    geom = PlateGeometry(a=a, b=b, t=t, E=E, nu=nu)
    m1 = independent_closed_form(a, b, t, E, nu)          # direct closed form
    m2 = euler_buckling_stress(geom, bc="SSSS")["sigma_cr"] * t   # Euler k=4.0
    m3 = ritz_buckling_stress(geom, bc="SSSS")["n_cr"]     # Rayleigh-Ritz
    m4 = dnv_rp_c201_elastic_buckling(geom, bc="SSSS")["sigma_cr"] * t  # DNV C=4
    vals = {"direct_closed_form": m1, "euler_k4": m2,
            "ritz_rayleigh": m3, "dnv_rp_c201": m4}
    spread = max(vals.values()) - min(vals.values())
    design_err = abs(design_value - m1) / abs(m1)
    return {
        "methods": vals,
        "spread_N_m": float(spread),
        "spread_rel": float(spread / abs(m1)),
        "design_value_N_m": float(design_value),
        "design_rel_error_vs_closed": float(design_err),
        "design_consistent": bool(design_err <= 0.001),
    }


# ---------------------------------------------------------------------------
# Ritz buckling mode (for the field figure)
# ---------------------------------------------------------------------------
def ritz_mode_field(geom: PlateGeometry, n_terms: int = 8,
                    n_gauss: int = 32, n_xy: int = 61) -> dict:
    """First SSSS Ritz buckling mode ``w(x, y)`` (sine double series).

    Re-solves the same generalised eigenproblem as
    :func:`ritz_buckling_stress` and returns the eigenvector of the smallest
    eigenvalue as the mode coefficients ``c_{ij}`` plus the field on a grid.
    """
    xg, wg = np.polynomial.legendre.leggauss(n_gauss)
    x = 0.5 * geom.a * (xg + 1.0)
    wx = 0.5 * geom.a * wg
    y = 0.5 * geom.b * (xg + 1.0)
    wy = 0.5 * geom.b * wg
    XX, YY = np.meshgrid(x, y, indexing="ij")
    WGT = np.outer(wx, wy)

    basis = [(i, j) for i in range(1, n_terms + 1)
             for j in range(1, n_terms + 1)]
    nb = len(basis)
    D = geom.flexural_rigidity
    nu = geom.nu

    def sinx(m, X):
        return np.sin(m * np.pi * X / geom.a)

    def siny(n, Y):
        return np.sin(n * np.pi * Y / geom.b)

    phi = np.stack([sinx(i, XX) * siny(j, YY) for (i, j) in basis], axis=-1)
    phi_xx = np.stack([-(i * np.pi / geom.a) ** 2 * sinx(i, XX) * siny(j, YY)
                       for (i, j) in basis], axis=-1)
    phi_yy = np.stack([-(j * np.pi / geom.b) ** 2 * sinx(i, XX) * siny(j, YY)
                       for (i, j) in basis], axis=-1)
    phi_xy = np.stack([(i * np.pi / geom.a) * (j * np.pi / geom.b)
                       * np.cos(i * np.pi * XX / geom.a)
                       * np.cos(j * np.pi * YY / geom.b)
                       for (i, j) in basis], axis=-1)
    phi_x = np.stack([(i * np.pi / geom.a) * np.cos(i * np.pi * XX / geom.a)
                      * siny(j, YY) for (i, j) in basis], axis=-1)

    def integrate(a_field, b_field):
        return np.einsum("ijp,ij,ijq->pq", a_field, WGT, b_field)

    Kb = D * (integrate(phi_xx, phi_xx) + integrate(phi_yy, phi_yy)
              + nu * (integrate(phi_xx, phi_yy) + integrate(phi_yy, phi_xx))
              + 2.0 * (1.0 - nu) * integrate(phi_xy, phi_xy))
    Kg = integrate(phi_x, phi_x)          # unit axial membrane force N_x = 1 N/m

    from scipy.linalg import eig
    w, v = eig(Kb, Kg)
    w = np.real(w)
    idx = np.argsort(w)
    w = w[idx]
    v = v[:, idx]
    n_cr = float(w[0])
    c = np.real(v[:, 0])
    c = c / np.max(np.abs(c))             # normalise to unit peak

    # field on a fine grid
    gx = np.linspace(0.0, geom.a, n_xy)
    gy = np.linspace(0.0, geom.b, n_xy)
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    field = np.zeros_like(GX)
    for k, (i, j) in enumerate(basis):
        field += c[k] * np.sin(i * np.pi * GX / geom.a) * np.sin(j * np.pi * GY / geom.b)
    return {
        "n_cr": n_cr,
        "k": float(n_cr * geom.b**2 / (np.pi**2 * D)),
        "coeffs": [float(x) for x in c],
        "basis": [(i, j) for (i, j) in basis],
        "x": [float(x) for x in gx],
        "y": [float(x) for x in gy],
        "field": field.tolist(),
    }


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------
def run(a: float, b: float, t: float, E: float, nu: float,
        sigma_y: float) -> dict:
    case = load_case()
    refs = reference_map(case)
    rel_tol = float(case["tolerance"]["rel_tol"])
    qname = "N_cr"
    design_value = 1_000_000.0   # machine-inserted design reference (N/m)

    # -- 0. reference re-verification (four independent methods) ------------
    ref_verify = verify_reference(a, b, t, E, nu, design_value)
    ref_val, _ = refs[qname]      # corrected reference (N/m)

    # -- 1. build geometry and call the solver -------------------------------
    geom = PlateGeometry(a=a, b=b, t=t, E=E, nu=nu, sigma_y=sigma_y)
    euler = euler_buckling_stress(geom, bc="SSSS")
    ritz = ritz_buckling_stress(geom, bc="SSSS")
    dnv = dnv_rp_c201_elastic_buckling(geom, bc="SSSS")

    N_cr_euler = euler["sigma_cr"] * t      # N/m
    N_cr_ritz = ritz["n_cr"]                # N/m
    N_cr_dnv = dnv["sigma_cr"] * t          # N/m
    sigma_cr_MPa = euler["sigma_cr"] / 1e6

    # -- 2. ULS check ---------------------------------------------------------
    # ultimate capacity in uniform compression = min(buckling, yield)
    N_yield = sigma_y * t                   # N/m
    N_ult = min(N_cr_euler, N_yield)        # governing ULS capacity
    buckling_governs = bool(N_cr_euler < N_yield)
    # utilisation at the limit state (capacity = demand at N_cr)
    utilisation_limit = N_cr_euler / N_ult
    # if the (wrong) design value were treated as an applied load:
    utilisation_design = design_value / N_cr_euler

    # -- 3. compare with reference -------------------------------------------
    rel_error = abs(N_cr_euler - ref_val) / abs(ref_val)
    rel_error_ritz = abs(N_cr_ritz - ref_val) / abs(ref_val)
    rel_error_dnv = abs(N_cr_dnv - ref_val) / abs(ref_val)

    # -- 4. sensitivity: aspect ratio, thickness, Ritz convergence -----------
    a_grid = np.linspace(1.0, 4.0, 61)
    k_curve, ncr_curve = [], []
    for a_val in a_grid:
        g = PlateGeometry(a=a_val, b=b, t=t, E=E, nu=nu, sigma_y=sigma_y)
        r = euler_buckling_stress(g, bc="SSSS")
        k_curve.append(r["k"])
        ncr_curve.append(r["sigma_cr"] * t)

    t_sweep = {}
    for t_val in (0.008, 0.010, 0.012, 0.015):
        g = PlateGeometry(a=a, b=b, t=t_val, E=E, nu=nu, sigma_y=sigma_y)
        r = euler_buckling_stress(g, bc="SSSS")
        t_sweep[str(t_val)] = {"N_cr_N_m": r["sigma_cr"] * t_val,
                               "sigma_cr_MPa": r["sigma_cr"] / 1e6}

    ritz_conv = {}
    for n_terms in (2, 4, 6, 8, 12):
        g = PlateGeometry(a=a, b=b, t=t, E=E, nu=nu, sigma_y=sigma_y)
        r = ritz_buckling_stress(g, bc="SSSS", n_terms=n_terms)
        ritz_conv[str(n_terms)] = {"N_cr_N_m": r["n_cr"],
                                   "rel_err_vs_ref": abs(r["n_cr"] - ref_val) / abs(ref_val)}

    # -- 5. mode shape (for the field figure) --------------------------------
    mode = ritz_mode_field(geom, n_terms=8)

    # -- 6. verdict -----------------------------------------------------------
    all_pass = (rel_error <= rel_tol and rel_error_ritz <= rel_tol
                and rel_error_dnv <= rel_tol)
    verdict = "PASS" if all_pass else "FAIL"

    return {
        "case": case,
        "a": a, "b": b, "t": t, "E": E, "nu": nu, "sigma_y": sigma_y,
        "ref_verification": ref_verify,
        "got": {qname: N_cr_euler, "N_cr_ritz": N_cr_ritz, "N_cr_dnv": N_cr_dnv},
        "ref": {qname: ref_val},
        "rel_error": {qname: rel_error, "N_cr_ritz": rel_error_ritz,
                      "N_cr_dnv": rel_error_dnv},
        "tolerance": {"rel_tol": rel_tol, "quantity": qname},
        "verdict": verdict,
        "all_within_tol": all_pass,
        "max_rel_error": max(rel_error, rel_error_ritz, rel_error_dnv),
        "k_factor": euler["k"],
        "sigma_cr_MPa": sigma_cr_MPa,
        "uls": {
            "N_cr_N_m": N_cr_euler,
            "N_yield_N_m": N_yield,
            "N_ult_N_m": N_ult,
            "buckling_governs": buckling_governs,
            "utilisation_at_limit": utilisation_limit,
            "utilisation_if_design_load": utilisation_design,
            "sigma_cr_over_sigma_y": sigma_cr_MPa / (sigma_y / 1e6),
        },
        "aspect_ratio_sweep": {
            "a_over_b": [float(x) for x in a_grid],
            "N_cr_N_m": ncr_curve,
            "k": k_curve,
        },
        "t_sensitivity": t_sweep,
        "ritz_convergence": ritz_conv,
        "mode": mode,
        "repro_cmd": "python benchmarks/TP-PLATE-BUCKLING-ULS/run.py",
    }


def write_verdict(result: dict, mission_id: str) -> None:
    """Machine-readable verdict per the benchmark contract (overwrite-safe)."""
    q = "N_cr"
    verdict = {
        "mission_id": mission_id,
        "round": 1,
        "verdict": result["verdict"],
        "ref": result["ref"],
        "got": {q: result["got"][q]},
        "rel_error": {q: result["rel_error"][q]},
        "tolerance": result["tolerance"],
        "repro_cmd": result["repro_cmd"],
        "artifacts": [
            "benchmarks/TP-PLATE-BUCKLING-ULS/case.json",
            "benchmarks/TP-PLATE-BUCKLING-ULS/run.py",
            "benchmarks/TP-PLATE-BUCKLING-ULS/verdict.json",
            "artifacts/TP-PLATE-BUCKLING-ULS/results.json",
            "artifacts/TP-PLATE-BUCKLING-ULS/buckling_uls.png",
        ],
        "notes": (
            f"Reference re-verified (step 0): design value N_cr=1,000,000 N/m "
            f"-> verified value {result['ref'][q]:.6f} N/m "
            f"(Timoshenko & Gere, Theory of Elastic Stability, Sec. 9.2 / "
            f"Table 9.1: N_cr = k pi^2 D / b^2, k=4.0 for SSSS, a/b>=1; "
            f"D = E t^3/(12(1-nu^2))). The design value is "
            f"{result['ref_verification']['design_rel_error_vs_closed']*100:.1f}% "
            f"above the closed form and is inconsistent with the specified "
            f"geometry (a=2, b=1, t=0.01, E=2e11, nu=0.3); it would require "
            f"k=5.532, which is not a half-wave count of the SSSS plate. "
            f"Four independent methods agree to "
            f"{result['ref_verification']['spread_rel']:.1e} relative spread "
            f"(direct closed form / Euler k=4 / Rayleigh-Ritz / DNV-RP-C201). "
            f"Got {result['got'][q]:.6f} N/m vs ref {result['ref'][q]:.6f} N/m, "
            f"rel_error={result['rel_error'][q]:.2e} (tolerance "
            f"{result['tolerance']['rel_tol']:.1%}). ULS: buckling governs "
            f"(N_cr={result['uls']['N_cr_N_m']:.0f} N/m < "
            f"N_yield={result['uls']['N_yield_N_m']:.0f} N/m), "
            f"sigma_cr/sigma_y={result['uls']['sigma_cr_over_sigma_y']:.3f}. "
            f"{'PASS' if result['verdict'] == 'PASS' else 'FAIL'}."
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
    """Buckling/ULS figure: N_cr vs aspect ratio, k factor, ULS margin, mode."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ar = np.asarray(result["aspect_ratio_sweep"]["a_over_b"])
    ncr = np.asarray(result["aspect_ratio_sweep"]["N_cr_N_m"]) / 1e3   # kN/m
    k = np.asarray(result["aspect_ratio_sweep"]["k"])
    mode = result["mode"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # (a) N_cr vs aspect ratio with the reference point
    ax = axes[0, 0]
    ax.plot(ar, ncr, lw=1.8, color="#1f77b4", label="N_cr(a/b)")
    ax.axvline(result["a"] / result["b"], color="gray", ls="--", lw=0.8)
    ax.plot(result["a"] / result["b"], result["ref"]["N_cr"] / 1e3,
            "o", ms=9, color="#d62728", zorder=5, label="ref (T&G, k=4)")
    ax.axhline(1e6 / 1e3, color="orange", ls=":", lw=1.2,
               label="design value 1e6 N/m (rejected)")
    ax.set_xlabel("aspect ratio a/b")
    ax.set_ylabel("$N_{cr}$ (kN/m)")
    ax.set_title("TP-PLATE-BUCKLING-ULS: $N_{cr}$ vs aspect ratio")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    # (b) k factor vs aspect ratio (flat at 4.0 for a/b >= 1)
    ax = axes[0, 1]
    ax.plot(ar, k, lw=1.8, color="#2ca02c", label="k(a/b)")
    ax.axhline(4.0, color="red", ls="--", lw=0.8, label="k=4.0 (SSSS)")
    ax.axvline(result["a"] / result["b"], color="gray", ls="--", lw=0.8)
    ax.set_xlabel("aspect ratio a/b")
    ax.set_ylabel("buckling coefficient k")
    ax.set_title("k factor vs aspect ratio")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    # (c) ULS margin: N_cr vs N_yield vs thickness
    ax = axes[1, 0]
    ts = sorted(float(x) for x in result["t_sensitivity"])
    ncr_t = [result["t_sensitivity"][str(x)]["N_cr_N_m"] / 1e3 for x in ts]
    ny_t = [result["sigma_y"] * x / 1e3 for x in ts]
    ax.plot(ts, ncr_t, "o-", lw=1.8, color="#1f77b4", label="N_cr(t) ~ t^3")
    ax.plot(ts, ny_t, "s--", lw=1.8, color="#ff7f0e", label="N_yield(t) ~ t")
    ax.axvline(result["t"], color="gray", ls="--", lw=0.8)
    ax.set_xlabel("thickness t (m)")
    ax.set_ylabel("capacity (kN/m)")
    ax.set_title("ULS: buckling vs yield capacity")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)

    # (d) first Ritz buckling mode w(x, y)
    ax = axes[1, 1]
    X, Y = np.meshgrid(mode["x"], mode["y"], indexing="ij")
    cf = ax.contourf(X, Y, mode["field"], levels=21, cmap="RdBu_r")
    ax.contour(X, Y, mode["field"], levels=11, colors="k", linewidths=0.4)
    fig.colorbar(cf, ax=ax, label="w (normalised)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("First Ritz buckling mode (SSSS, a/b=2)")
    ax.set_aspect("equal")

    fig.tight_layout()
    out = ART / "buckling_uls.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", type=float, default=2.0)
    ap.add_argument("--b", type=float, default=1.0)
    ap.add_argument("--t", type=float, default=0.01)
    ap.add_argument("--E", type=float, default=2e11)
    ap.add_argument("--nu", type=float, default=0.3)
    ap.add_argument("--sigma-y", type=float, default=355e6)
    ap.add_argument("--mission-id", default="m35057")
    args = ap.parse_args()

    result = run(args.a, args.b, args.t, args.E, args.nu, args.sigma_y)
    write_verdict(result, args.mission_id)
    write_results(result)
    fig = make_figure(result)

    print("=" * 72)
    print(f"TP-PLATE-BUCKLING-ULS  verdict: {result['verdict']}")
    print("=" * 72)
    q = "N_cr"
    print(f"  {q:30s}  ref={result['ref'][q]:.6f}  got={result['got'][q]:.6f}  "
          f"rel_err={result['rel_error'][q]:.2e}  "
          f"{'OK' if result['rel_error'][q] <= result['tolerance']['rel_tol'] else 'FAIL'}")
    print(f"  N_cr (Ritz)   = {result['got']['N_cr_ritz']:.6f}  "
          f"rel_err={result['rel_error']['N_cr_ritz']:.2e}")
    print(f"  N_cr (DNV)    = {result['got']['N_cr_dnv']:.6f}  "
          f"rel_err={result['rel_error']['N_cr_dnv']:.2e}")
    print(f"  k factor      = {result['k_factor']:.4f}")
    print(f"  reference spread (4 methods) = {result['ref_verification']['spread_rel']:.1e}")
    print(f"  ULS: N_cr={result['uls']['N_cr_N_m']:.0f} N/m, "
          f"N_yield={result['uls']['N_yield_N_m']:.0f} N/m, "
          f"buckling_governs={result['uls']['buckling_governs']}, "
          f"sigma_cr/sigma_y={result['uls']['sigma_cr_over_sigma_y']:.3f}")
    print(f"  max rel_error = {result['max_rel_error']:.2e}  "
          f"(tolerance {result['tolerance']['rel_tol']:.1%})")
    print(f"  figure: {fig}")


if __name__ == "__main__":
    main()
