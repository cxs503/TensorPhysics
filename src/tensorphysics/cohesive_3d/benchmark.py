"""Machine-checkable acceptance driver for the 3-D cohesive benchmarks.

Runs the DCB / ENF / MMB delamination benchmarks and evaluates the
campaign acceptance criteria:

* **C1** -- mode purity: DCB ``G_I/G_T > 0.95``, ENF ``G_II/G_T > 0.95``;
* **C2** -- B-K law: MMB at ``G_I/G_T = 0.3, 0.5, 0.7`` reproduces the
  B-K toughness ``G_c(psi)`` within 5%;
* **C3** -- load-displacement: the three peak loads agree with the
  closed-form / literature anchors within 10%;
* **C4** -- mesh convergence: halving the load-step size changes the peak
  load by < 5%;
* **C5** -- regression protection: the existing beam / shell / solid3d
  test suite is unchanged (checked by the caller running the full suite).

The report is a JSON payload with every number programmatically injected
(no hand transcription).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np

from .dcb import DCBBenchmark, dcb_peak_load, simulate_dcb
from .enf import ENFBenchmark, enf_peak_load, simulate_enf
from .mmb import MMBBenchmark, mmb_mode_mixity, mmb_peak_load, simulate_mmb

__all__ = ["CohesiveBenchmarkReport", "run_cohesive_benchmarks"]


def _lever_arm_for_mixity(psi: float, L: float) -> float:
    """Lever arm ``c`` that produces the target mode mixity ``psi``.

    ``psi = r^2 / (r^2 + 64/3)`` with ``r = (c + L) / (3c - L)``, so
    ``c = L (1 + r) / (3r - 1)``.
    """
    if psi <= 0 or psi >= 1:
        raise ValueError(f"psi must be in (0, 1), got {psi}")
    r = np.sqrt(64.0 * psi / (3.0 * (1.0 - psi)))
    return float(L * (1.0 + r) / (3.0 * r - 1.0))


@dataclass
class CohesiveBenchmarkReport:
    """Full acceptance report for the 3-D cohesive benchmarks."""
    # material / geometry
    E: float
    G_Ic: float
    G_IIc: float
    eta: float
    B: float
    h: float
    a_0: float
    L: float
    # per-benchmark results
    dcb: Dict
    enf: Dict
    mmb: Dict
    # B-K sweep (C2)
    bk_sweep: List[Dict]
    # mesh convergence (C4)
    convergence: Dict
    # acceptance
    C1_mode_purity: bool
    C2_bk_law: bool
    C3_peak_load: bool
    C4_mesh_convergence: bool
    all_pass: bool

    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


def run_cohesive_benchmarks(
    E: float = 135e9,
    G_Ic: float = 280.0,
    G_IIc: float = 790.0,
    eta: float = 1.75,
    B: float = 0.025,
    h: float = 0.003,
    a_0: float = 0.05,
    L: float = 0.10,
    n_steps: int = 400,
) -> CohesiveBenchmarkReport:
    """Run all three benchmarks and evaluate C1..C4.

    Args:
        E / G_Ic / G_IIc / eta: CFRP-like material (Ast et al. 2020 range)
        B / h / a_0 / L: specimen geometry (SI)
        n_steps: load increments for the fine run

    Returns:
        CohesiveBenchmarkReport with all acceptance fields.
    """
    # ------------------------------------------------------------------ #
    # C1: DCB and ENF (pure modes)
    # ------------------------------------------------------------------ #
    dcb = DCBBenchmark(E=E, G_Ic=G_Ic, a_0=a_0, B=B, h=h, n_steps=n_steps).run()
    enf = ENFBenchmark(E=E, G_IIc=G_IIc, a_0=a_0, L=L, B=B, h=h, n_steps=n_steps).run()

    C1_dcb = dcb.mode_purity() > 0.95
    C1_enf = enf.mode_purity() > 0.95
    C1 = C1_dcb and C1_enf
    C1 = C1_dcb and C1_enf

    # ------------------------------------------------------------------ #
    # C2: B-K sweep at G_I/G_T = 0.3, 0.5, 0.7  (psi = 0.7, 0.5, 0.3)
    # ------------------------------------------------------------------ #
    bk_sweep = []
    for gI_over_gT in (0.3, 0.5, 0.7):
        psi = 1.0 - gI_over_gT
        c = _lever_arm_for_mixity(psi, L)
        mmb = MMBBenchmark(
            E=E, G_Ic=G_Ic, G_IIc=G_IIc, eta=eta, c=c, L=L,
            a_0=a_0, B=B, h=h, n_steps=n_steps,
        ).run()
        # B-K prediction for the *target* mixity
        G_c_bk = G_Ic + (G_IIc - G_Ic) * (psi ** eta)
        # computed toughness = total ERR at the peak (G_T = G_c at onset)
        G_c_computed = float(mmb.result.G_T[int(np.argmax(mmb.result.loads))])
        rel = abs(G_c_computed - G_c_bk) / G_c_bk
        bk_sweep.append({
            "G_I_over_G_T": gI_over_gT,
            "psi": psi,
            "c": c,
            "G_c_BK": G_c_bk,
            "G_c_computed": G_c_computed,
            "rel_error": rel,
        })
    C2 = all(s["rel_error"] < 0.05 for s in bk_sweep)

    # ------------------------------------------------------------------ #
    # C3: peak loads vs closed-form anchors (< 10%)
    # ------------------------------------------------------------------ #
    C3 = (dcb.rel_error < 0.10 and enf.rel_error < 0.10
          and all(s["rel_error"] < 0.10 for s in bk_sweep))

    # ------------------------------------------------------------------ #
    # C4: mesh convergence -- halve the load-step size, peak-load change
    #     (same mode mixity for the fine / coarse MMB pair)
    # ------------------------------------------------------------------ #
    c_mid = _lever_arm_for_mixity(0.5, L)
    mmb_ref = MMBBenchmark(
        E=E, G_Ic=G_Ic, G_IIc=G_IIc, eta=eta, c=c_mid, L=L,
        a_0=a_0, B=B, h=h, n_steps=n_steps,
    ).run()
    dcb_coarse = DCBBenchmark(
        E=E, G_Ic=G_Ic, a_0=a_0, B=B, h=h, n_steps=max(n_steps // 2, 50),
    ).run()
    enf_coarse = ENFBenchmark(
        E=E, G_IIc=G_IIc, a_0=a_0, L=L, B=B, h=h, n_steps=max(n_steps // 2, 50),
    ).run()
    mmb_coarse = MMBBenchmark(
        E=E, G_Ic=G_Ic, G_IIc=G_IIc, eta=eta, c=c_mid, L=L,
        a_0=a_0, B=B, h=h, n_steps=max(n_steps // 2, 50),
    ).run()

    conv = {
        "dcb": {
            "P_fine": dcb.P_c_sim, "P_coarse": dcb_coarse.P_c_sim,
            "rel_change": abs(dcb.P_c_sim - dcb_coarse.P_c_sim) / dcb_coarse.P_c_sim,
        },
        "enf": {
            "P_fine": enf.P_c_sim, "P_coarse": enf_coarse.P_c_sim,
            "rel_change": abs(enf.P_c_sim - enf_coarse.P_c_sim) / enf_coarse.P_c_sim,
        },
        "mmb": {
            "P_fine": mmb_ref.P_c_sim, "P_coarse": mmb_coarse.P_c_sim,
            "rel_change": abs(mmb_ref.P_c_sim - mmb_coarse.P_c_sim) / mmb_coarse.P_c_sim,
        },
    }
    C4 = all(v["rel_change"] < 0.05 for v in conv.values())

    return CohesiveBenchmarkReport(
        E=E, G_Ic=G_Ic, G_IIc=G_IIc, eta=eta, B=B, h=h, a_0=a_0, L=L,
        dcb=dcb.to_dict(),
        enf=enf.to_dict(),
        mmb={
            "psi": mmb_ref.mode_mixity(),
            "P_c_analytical": mmb_ref.P_c_analytical,
            "P_c_sim": mmb_ref.P_c_sim,
            "rel_error": mmb_ref.rel_error,
        },
        bk_sweep=bk_sweep,
        convergence=conv,
        C1_mode_purity=C1,
        C2_bk_law=C2,
        C3_peak_load=C3,
        C4_mesh_convergence=C4,
        all_pass=C1 and C2 and C3 and C4,
    )
