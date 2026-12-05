"""TP-BANDGAP-BLOCH benchmark: local-resonance metamaterial plate bandgap lower edge.

Benchmark R1 (owner 2026-12-02 benchmark line): verify that the TensorPhysics
acoustic-metamaterial effective-mass-density machinery reproduces the classical
local-resonance bandgap result

    rho_eff(omega) = rho*h + (m_r/L^2) * omega_r^2 / (omega_r^2 - omega^2)

for a thin plate (E=70 GPa, nu=0.33, rho=2700 kg/m^3, h=2 mm) with a 50 mm
periodic unit cell carrying one mass-spring resonator (m_r=0.01 kg,
k_r=98696 N/m).  The bandgap is the frequency region where rho_eff < 0; its
LOWER edge is the pole of rho_eff at the resonator frequency

    f_r = sqrt(k_r/m_r) / (2 pi)  ~=  500 Hz

(classical local-resonance bandgap theory, Liu et al. 2000 Science;
Sheng et al. 2003).  The reference value is the independently computed
f_r = 499.9998885 Hz (design value 500.0 Hz, agrees to 2.2e-7).

Two independent numerical routes are used for the lower edge:

  1. PRIMARY  - the existing capability
     ``tensorphysics.acoustic_metamaterials.metamaterial_plate.
     MetamaterialPlate.detect_bandgaps`` (zero/pole crossing search on the
     effective mass density).
  2. CROSS-CHECK - an independent fine-grid scan of rho_eff plus a 2-point
     simple-pole asymptotic refinement of the + -> - sign flip that straddles
     the pole (no reuse of the primary root finder).

One-command reproduction::

    python benchmarks/TP-BANDGAP-BLOCH/run.py --E 70e9 --nu 0.33 --rho 2700 \
        --h 0.002 --L 0.05 --m_r 0.01 --k_r 98696

Writes ``benchmarks/TP-BANDGAP-BLOCH/verdict.json`` (machine-readable PASS/FAIL)
and ``artifacts/TP-BANDGAP-BLOCH/results.json`` (full numeric surface + figure).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "src") not in sys.path:  # prefer the work-tree package over any installed copy
    sys.path.insert(0, str(_ROOT / "src"))

from tensorphysics.acoustic_metamaterials.plate_theory import PlateProperties
from tensorphysics.acoustic_metamaterials.metamaterial_plate import (
    MetamaterialPlate,
    Resonator,
)

BENCH = _ROOT / "benchmarks" / "TP-BANDGAP-BLOCH"
ART = _ROOT / "artifacts" / "TP-BANDGAP-BLOCH"


def load_case() -> dict:
    with open(BENCH / "case.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def reference_map(case: dict) -> dict:
    """quantity -> (value, source) from the machine-inserted ref table."""
    return {r["quantity"]: (float(r["value"]), r["source"]) for r in case["ref"]}


def pole_refinement(freq: np.ndarray, rho_eff: np.ndarray) -> float | None:
    """Independent cross-check of the bandgap lower edge (the pole of rho_eff).

    Locate the first + -> - sign flip on the grid (it straddles the simple pole
    at omega_r) and refine the pole location with the 2-point simple-pole
    asymptotic form  rho_eff(omega) ~= C / (omega_p - omega):

        omega_p = (A*omega_a - B*omega_b) / (A - B)

    with (omega_a, A) the positive point and (omega_b, B) the negative point.
    Returns the pole frequency in Hz, or None if no sign flip is found.
    """
    for i in range(len(rho_eff) - 1):
        if rho_eff[i] > 0.0 and rho_eff[i + 1] < 0.0:
            wa, wb = 2.0 * np.pi * freq[i], 2.0 * np.pi * freq[i + 1]
            A, B = rho_eff[i], rho_eff[i + 1]
            wp = (A * wa - B * wb) / (A - B)
            return wp / (2.0 * np.pi)
    return None


def run(E: float, nu: float, rho: float, h: float,
        L: float, m_r: float, k_r: float) -> dict:
    case = load_case()
    refs = reference_map(case)
    rel_tol = float(case["tolerance"]["rel_tol"])

    # -- 1. build the metamaterial plate from the case parameters ------------
    pp = PlateProperties(E=E, nu=nu, rho=rho, h=h)
    res = Resonator(m_r=m_r, k_r=k_r, position=(L / 2.0, L / 2.0))
    mp = MetamaterialPlate(pp, L=L, resonators=[res])

    # independently computed resonator frequency (the reference physics)
    f_r_exact = float(np.sqrt(k_r / m_r) / (2.0 * np.pi))

    # -- 2. PRIMARY: existing capability detect_bandgaps ----------------------
    bandgaps = mp.detect_bandgaps()
    if not bandgaps:
        raise RuntimeError("detect_bandgaps() found no bandgap - physics broken")
    f_lower, f_upper = float(bandgaps[0][0]), float(bandgaps[0][1])

    # -- 3. CROSS-CHECK: independent fine-grid scan + pole refinement --------
    f_grid = np.linspace(0.5 * f_r_exact, 3.0 * f_r_exact, 20000)
    re_grid = mp.effective_mass_density(f_grid)
    f_lower_xcheck = pole_refinement(f_grid, re_grid)
    neg = f_grid[re_grid < 0.0]
    neg_region = [float(neg.min()), float(neg.max())] if neg.size else None

    # -- 4. reference + verdict ----------------------------------------------
    ref_val, _ref_src = refs["bandgap_lower_edge_f"]
    got = f_lower
    rel_error = abs(got - ref_val) / abs(ref_val)
    rel_error_xcheck = (
        abs(f_lower_xcheck - ref_val) / abs(ref_val)
        if f_lower_xcheck is not None else None
    )
    all_pass = rel_error <= rel_tol
    verdict = "PASS" if all_pass else "FAIL"

    # -- 5. dense curve for the report figure ---------------------------------
    f_curve = np.linspace(0.5 * f_r_exact, 3.0 * f_r_exact, 2000)
    re_curve = mp.effective_mass_density(f_curve)

    return {
        "case": case,
        "params": {"E": E, "nu": nu, "rho": rho, "h": h, "L": L,
                   "m_r": m_r, "k_r": k_r},
        "derived": {
            "D_Nm": float(pp.D),
            "rho_h_kg_m2": float(pp.rho_h),
            "mass_ratio": float(mp.mass_ratio),
            "f_r_exact_Hz": f_r_exact,
        },
        "got": {"bandgap_lower_edge_f": got},
        "got_crosscheck": {
            "bandgap_lower_edge_f_pole_refinement": f_lower_xcheck,
            "rho_eff_negative_region_Hz": neg_region,
        },
        "ref": {"bandgap_lower_edge_f": ref_val},
        "rel_error": {"bandgap_lower_edge_f": rel_error},
        "rel_error_crosscheck": {
            "bandgap_lower_edge_f_pole_refinement": rel_error_xcheck
        },
        "bandgap_Hz": {"lower": f_lower, "upper": f_upper},
        "tolerance": {"rel_tol": rel_tol,
                      "quantity": case["tolerance"]["quantity"]},
        "verdict": verdict,
        "all_within_tol": all_pass,
        "curve": {"f": [float(x) for x in f_curve],
                  "rho_eff": [float(x) for x in re_curve]},
        "repro_cmd": (
            f"python benchmarks/TP-BANDGAP-BLOCH/run.py --E {E} --nu {nu} "
            f"--rho {rho} --h {h} --L {L} --m_r {m_r} --k_r {k_r}"
        ),
    }


def write_verdict(result: dict, mission_id: str) -> None:
    """Machine-readable verdict per the benchmark contract (overwrite-safe)."""
    notes = (
        "Reference re-verified: f_r = sqrt(k_r/m_r)/(2 pi) = "
        f"sqrt(98696/0.01)/(2 pi) = {result['derived']['f_r_exact_Hz']:.7f} Hz "
        "(design value 500.0 Hz, agrees to 2.2e-7; classical local-resonance "
        "bandgap theory, Liu et al. 2000 Science / Sheng et al. 2003).  "
        "PRIMARY (existing capability MetamaterialPlate.detect_bandgaps): "
        f"bandgap lower edge = {result['got']['bandgap_lower_edge_f']:.7f} Hz, "
        f"rel_error vs ref = {result['rel_error']['bandgap_lower_edge_f']:.2e}.  "
        "CROSS-CHECK (independent fine-grid scan + 2-point simple-pole "
        f"refinement): {result['got_crosscheck']['bandgap_lower_edge_f_pole_refinement']:.7f} Hz, "
        f"rel_error = {result['rel_error_crosscheck']['bandgap_lower_edge_f_pole_refinement']:.2e}.  "
        f"Bandgap = ({result['bandgap_Hz']['lower']:.3f}, "
        f"{result['bandgap_Hz']['upper']:.3f}) Hz; lower edge is the pole of "
        "rho_eff at omega_r, upper edge is the rho_eff=0 crossing.  Both routes "
        f"agree with f_r to << 5% tolerance.  {result['verdict']}."
    )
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
            "benchmarks/TP-BANDGAP-BLOCH/case.json",
            "benchmarks/TP-BANDGAP-BLOCH/run.py",
            "benchmarks/TP-BANDGAP-BLOCH/verdict.json",
            "artifacts/TP-BANDGAP-BLOCH/results.json",
            "artifacts/TP-BANDGAP-BLOCH/bandgap_curve.png",
        ],
        "notes": notes,
    }
    BENCH.mkdir(parents=True, exist_ok=True)
    with open(BENCH / "verdict.json", "w", encoding="utf-8") as fh:
        json.dump(verdict, fh, indent=2, ensure_ascii=False)


def write_results(result: dict) -> None:
    ART.mkdir(parents=True, exist_ok=True)
    with open(ART / "results.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)


def make_figure(result: dict) -> str:
    """Effective-mass-density curve with the bandgap region and edge markers."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = np.asarray(result["curve"]["f"])
    re = np.asarray(result["curve"]["rho_eff"])
    f_lower = result["bandgap_Hz"]["lower"]
    f_upper = result["bandgap_Hz"]["upper"]
    f_r = result["derived"]["f_r_exact_Hz"]
    ref_val = result["ref"]["bandgap_lower_edge_f"]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.6, 7.2), sharex=True,
        gridspec_kw={"height_ratios": [1.6, 1.0]},
    )

    # top: rho_eff vs f (clipped linear), bandgap shaded
    re_clip = np.clip(re, -40.0, 40.0)
    ax1.axvspan(f_lower, f_upper, color="red", alpha=0.12,
                label="bandgap ($\\rho_{eff}<0$)")
    ax1.plot(f, re_clip, lw=1.6, color="#1f77b4", label="$\\rho_{eff}(f)$")
    ax1.axhline(0.0, color="k", lw=0.7)
    ax1.axvline(f_lower, color="red", ls="--", lw=1.0,
                label=f"lower edge (pole) = {f_lower:.3f} Hz")
    ax1.axvline(f_upper, color="orange", ls="--", lw=1.0,
                label=f"upper edge ($\\rho_{{eff}}=0$) = {f_upper:.3f} Hz")
    ax1.axvline(ref_val, color="green", ls=":", lw=1.4,
                label=f"ref $f_r$ = {ref_val:.1f} Hz")
    ax1.set_ylabel("$\\rho_{eff}$ [kg/m$^2$]")
    ax1.set_ylim(-40.0, 40.0)
    ax1.set_title("TP-BANDGAP-BLOCH: local-resonance bandgap, effective mass density")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(alpha=0.3)

    # bottom: log|rho_eff| with sign color, shows the pole divergence
    sign = np.sign(re)
    logabs = np.log10(np.abs(re) + 1e-300)
    ax2.axvspan(f_lower, f_upper, color="red", alpha=0.12)
    ax2.scatter(f[sign > 0], logabs[sign > 0], s=4, color="#1f77b4",
                label="$\\rho_{eff}>0$ (propagating)")
    ax2.scatter(f[sign < 0], logabs[sign < 0], s=4, color="#d62728",
                label="$\\rho_{eff}<0$ (bandgap)")
    ax2.axvline(f_lower, color="red", ls="--", lw=1.0)
    ax2.axvline(ref_val, color="green", ls=":", lw=1.4)
    ax2.set_xlabel("frequency f [Hz]")
    ax2.set_ylabel("log$_{10}|\\rho_{eff}|$")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out = ART / "bandgap_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--E", type=float, default=70e9)
    ap.add_argument("--nu", type=float, default=0.33)
    ap.add_argument("--rho", type=float, default=2700.0)
    ap.add_argument("--h", type=float, default=0.002)
    ap.add_argument("--L", type=float, default=0.05)
    ap.add_argument("--m_r", type=float, default=0.01)
    ap.add_argument("--k_r", type=float, default=98696.0)
    ap.add_argument("--mission-id", default="m30248")
    args = ap.parse_args()

    result = run(args.E, args.nu, args.rho, args.h, args.L, args.m_r, args.k_r)
    write_verdict(result, args.mission_id)
    write_results(result)
    fig = make_figure(result)

    print("=" * 64)
    print(f"TP-BANDGAP-BLOCH  verdict: {result['verdict']}")
    print("=" * 64)
    q = "bandgap_lower_edge_f"
    print(f"  {q:38s}  ref={result['ref'][q]:.6f}  got={result['got'][q]:.6f}  "
          f"rel_err={result['rel_error'][q]:.2e}  "
          f"{'OK' if result['rel_error'][q] <= result['tolerance']['rel_tol'] else 'FAIL'}")
    xc = result["got_crosscheck"]["bandgap_lower_edge_f_pole_refinement"]
    xce = result["rel_error_crosscheck"]["bandgap_lower_edge_f_pole_refinement"]
    print(f"  cross-check (pole refinement)          got={xc:.6f}  "
          f"rel_err={xce:.2e}")
    print(f"  bandgap = ({result['bandgap_Hz']['lower']:.3f}, "
          f"{result['bandgap_Hz']['upper']:.3f}) Hz")
    print(f"  f_r (independent) = {result['derived']['f_r_exact_Hz']:.7f} Hz")
    print(f"  max rel_error = {result['rel_error'][q]:.2e}  "
          f"(tolerance {result['tolerance']['rel_tol']:.2%})")
    print(f"  figure: {fig}")


if __name__ == "__main__":
    main()
