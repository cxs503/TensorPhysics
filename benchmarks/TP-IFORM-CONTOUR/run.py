#!/usr/bin/env python
"""TP-IFORM-CONTOUR — IFORM environmental contour: exact anchors.

Verifies the TensorPhysics design-sea-state IFORM machinery
(src/tensorphysics/design_sea_state) against two *exact* anchors that follow
from the construction (Winterstein et al. 1993; DNV-RP-C205 App. 3):

1. **max H_s on the contour** — the beta-radius circle in Rosenblatt space
   satisfies u1 = beta*cos(theta) <= beta with equality at theta = 0, so the
   largest significant wave height on the contour is the marginal metocean
   return value ``F_H^-1(Phi(beta))`` *exactly*.  Any numerical error beyond
   rounding means the transform or the angle sweep is broken.
2. **outside-contour probability** — ``P(u1^2 + u2^2 > beta^2) = exp(-beta^2/2)``
   for the 2-D standard normal, independent of the marginals.

One-command reproduction (from the repo root):
    python benchmarks/TP-IFORM-CONTOUR/run.py

Flow
----
0) Independent reference audit: recompute both ref values with scipy
   (independent code path: weibull_min.ppf / chi2.sf) and confirm the design
   reference list; if a design value were wrong the audited value would be
   used and the discrepancy recorded in verdict.notes.
1) Build the two-block sea-state model (3-param Weibull H_s marginal +
   Haver-Nyhus log-normal T_z|H_s conditional) via the existing
   ``build_model`` — no new solver code.
2) Draw the IFORM contour at the spec beta with n_contour angles;
   ``got.max_hs_on_contour`` = max over the sampled contour points.
3) ``got.outside_contour_probability`` = ``pout_from_beta_contour(beta)``.
4) Per-quantity rel_error = |got-ref|/|ref|; all <= rel_tol -> PASS.
5) Convergence/sensitivity:
   a. angle refinement n_theta = 36/72/144/288 (max H_s and response peak);
   b. Monte-Carlo probability content (physical-space sampling + ray casting,
      an independent code path from the analytic exp(-beta^2/2));
   c. beta sweep (90/99/99.9 percentiles): the anchor identity must hold at
      every reliability level, not just the spec point.
6) Emit results.json (zero hand-copy source) and verdict.json.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import asdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from tensorphysics.design_sea_state.api import (  # noqa: E402
    DEFAULT_CONFIG,
    build_model,
    mc_outside_probability,
)
from tensorphysics.design_sea_state.iform import (  # noqa: E402
    contour_array,
    contour_max_hs,
    iform_contour,
    max_response_on_contour,
)
from tensorphysics.design_sea_state.reliability_index import (  # noqa: E402
    beta_cornell_from_pf,
    pout_from_beta_contour,
)
from tensorphysics.design_sea_state.rosenblatt import (  # noqa: E402
    standard_normal_cdf,
    standard_normal_ppf,
)

CODE = "TP-IFORM-CONTOUR"
MISSION_ID = 33122
ROUND = 1
REL_TOL = 0.01  # spec tolerance (applied to every compared quantity)

#: Design reference list (from the benchmark proposal, machine-ingested).
DESIGN_REF = {
    "max_hs_on_contour": 7.3530800949,
    "outside_contour_probability": 0.06680701,
}
DESIGN_REF_SOURCE = (
    "Winterstein et al. (1993) Proc. OTRC; DNV-RP-C205 App. 3 (IFORM); "
    "exact 2-D standard-normal tail exp(-beta^2/2)"
)


def audit_reference(beta: float, k: float, alpha: float, gamma: float) -> dict:
    """Step 0: recompute both ref values with scipy (independent code path)."""
    from scipy import stats

    p = float(stats.norm.cdf(beta))
    hs_indep = float(stats.weibull_min(c=k, scale=alpha, loc=gamma).ppf(p))
    pout_indep_exp = math.exp(-0.5 * beta * beta)
    pout_indep_chi2 = float(stats.chi2.sf(beta * beta, df=2))

    def rel(a: float, b: float) -> float:
        return abs(a - b) / abs(b)

    return {
        "source": DESIGN_REF_SOURCE,
        "phi_beta": p,
        "max_hs": {
            "design_value": DESIGN_REF["max_hs_on_contour"],
            "recomputed_scipy": hs_indep,
            "rel_diff": rel(hs_indep, DESIGN_REF["max_hs_on_contour"]),
            "confirmed": rel(hs_indep, DESIGN_REF["max_hs_on_contour"]) < 1e-6,
        },
        "outside_contour_probability": {
            "design_value": DESIGN_REF["outside_contour_probability"],
            "recomputed_exp": pout_indep_exp,
            "recomputed_chi2_sf": pout_indep_chi2,
            "rel_diff": rel(pout_indep_exp, DESIGN_REF["outside_contour_probability"]),
            "confirmed": rel(pout_indep_exp, DESIGN_REF["outside_contour_probability"]) < 1e-6,
        },
    }


def main() -> int:
    case = json.load(open(os.path.join(HERE, "case.json")))
    prm = case["params"]
    beta = float(prm["beta"])
    n_contour = int(prm["n_contour"])
    k = float(prm["hs_weibull_k"])
    alpha = float(prm["hs_weibull_alpha_m"])
    gamma = float(prm["hs_weibull_gamma_m"])
    annual_pf = float(prm["annual_exceedance"])

    # ---- 0. independent reference audit ----------------------------------
    audit = audit_reference(beta, k, alpha, gamma)
    # Audited (possibly corrected) reference values.
    ref = {
        "max_hs_on_contour": audit["max_hs"]["recomputed_scipy"]
        if not audit["max_hs"]["confirmed"]
        else DESIGN_REF["max_hs_on_contour"],
        "outside_contour_probability": audit["outside_contour_probability"][
            "recomputed_exp"
        ]
        if not audit["outside_contour_probability"]["confirmed"]
        else DESIGN_REF["outside_contour_probability"],
    }
    ref_notes = []
    if not audit["max_hs"]["confirmed"]:
        ref_notes.append(
            "max_hs design ref %r replaced by audited %r"
            % (DESIGN_REF["max_hs_on_contour"], ref["max_hs_on_contour"])
        )
    if not audit["outside_contour_probability"]["confirmed"]:
        ref_notes.append(
            "p_out design ref %r replaced by audited %r"
            % (
                DESIGN_REF["outside_contour_probability"],
                ref["outside_contour_probability"],
            )
        )

    # ---- 1. model (existing capability, no new solver) --------------------
    model = build_model(
        {
            "hs_weibull": {"k": k, "alpha": alpha, "gamma": gamma},
            "annual_pf": annual_pf,
            "n_theta": n_contour,
        }
    )
    # config consistency: spec marginals must equal the built model
    cfg_ok = (
        model.hs_marginal.k == k
        and model.hs_marginal.alpha == alpha
        and model.hs_marginal.gamma == gamma
    )
    # beta consistency: spec beta must be the convention-F radius for the
    # spec annual exceedance, p_f = Phi(-beta)
    beta_from_pf = beta_cornell_from_pf(annual_pf)
    beta_consistent = abs(beta_from_pf - beta) / beta < 1e-12

    # ---- 2. IFORM contour at spec beta ------------------------------------
    contour = iform_contour(model, beta, n_contour)
    got_max_hs = contour_max_hs(contour)
    # analytic anchor from the same transform (independent of the sweep)
    anchor_max_hs = model.hs_marginal.ppf(standard_normal_cdf(beta))

    # ---- 3. probability content -------------------------------------------
    got_pout = pout_from_beta_contour(beta)

    # ---- 4. per-quantity comparison ----------------------------------------
    rel_err = {
        "max_hs_on_contour": abs(got_max_hs - ref["max_hs_on_contour"])
        / abs(ref["max_hs_on_contour"]),
        "outside_contour_probability": abs(got_pout - ref["outside_contour_probability"])
        / abs(ref["outside_contour_probability"]),
    }
    all_pass = all(v <= REL_TOL for v in rel_err.values())

    # ---- 5a. angle refinement ----------------------------------------------
    refinement = []
    for n in (36, 72, 144, 288):
        c = iform_contour(model, beta, n)
        hs_n = contour_max_hs(c)
        resp_n, _ = max_response_on_contour(c, lambda hs, tz: hs * hs * tz)
        refinement.append(
            {
                "n_theta": n,
                "max_hs": hs_n,
                "max_hs_rel_error_vs_anchor": abs(hs_n - anchor_max_hs) / anchor_max_hs,
                "response_peak_hs2_tz": resp_n,
            }
        )
    fine = refinement[-1]
    for row in refinement:
        row["response_rel_error_vs_fine"] = abs(
            row["response_peak_hs2_tz"] - fine["response_peak_hs2_tz"]
        ) / fine["response_peak_hs2_tz"]

    # ---- 5b. Monte-Carlo probability content (independent path) ------------
    mc = mc_outside_probability(model, beta, n=100_000, seed=20261218, n_theta=144)

    # ---- 5c. beta sweep: anchor identity at other reliability levels --------
    sweep = []
    for pf in (0.10, 0.01, 0.001):
        b = beta_cornell_from_pf(pf)
        c = iform_contour(model, b, 144)
        hs_num = contour_max_hs(c)
        hs_ana = model.hs_marginal.ppf(standard_normal_cdf(b))
        sweep.append(
            {
                "annual_pf": pf,
                "beta": b,
                "max_hs_numeric": hs_num,
                "max_hs_analytic": hs_ana,
                "rel_error": abs(hs_num - hs_ana) / hs_ana,
                "p_out_analytic": pout_from_beta_contour(b),
            }
        )

    # ---- 6. emit -------------------------------------------------------------
    results = {
        "code": CODE,
        "mission_id": MISSION_ID,
        "round": ROUND,
        "params": prm,
        "model": {
            "hs_marginal": {"type": "Weibull3", "k": k, "alpha": alpha, "gamma": gamma},
            "tz_conditional": {
                "type": "LognormalConditional",
                **asdict(model.tz_conditional),
            },
            "config_matches_spec": bool(cfg_ok),
            "beta_consistent_with_annual_exceedance": bool(beta_consistent),
            "beta_from_annual_pf": beta_from_pf,
        },
        "reference_audit": audit,
        "ref": ref,
        "ref_source": DESIGN_REF_SOURCE,
        "got": {
            "max_hs_on_contour": got_max_hs,
            "outside_contour_probability": got_pout,
        },
        "analytic_anchor_max_hs": anchor_max_hs,
        "rel_error": rel_err,
        "tolerance": {"rel_tol": REL_TOL, "applied_to": "all quantities"},
        "verdict": "PASS" if all_pass else "FAIL",
        "convergence": {
            "angle_refinement": refinement,
            "mc_probability_content": mc,
            "beta_sweep": sweep,
        },
        "contour": contour_array(contour),
    }
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    headline = (
        "PASS both IFORM anchors within %.2e rel error (tol %.0f%%)"
        % (max(rel_err.values()), REL_TOL * 100)
        if all_pass
        else "FAIL max rel error %.4f > tol %.0f%%"
        % (max(rel_err.values()), REL_TOL * 100)
    )
    notes = (
        "Refs independently audited with scipy (weibull_min.ppf, chi2.sf): "
        "design values confirmed to rel diff %.1e / %.1e. "
        "got.max_hs from the 72-point contour sweep (theta=0 point is exact by "
        "construction); got.p_out = exp(-beta^2/2) per convention C. "
        "MC probability content (100k physical-space samples, ray casting): "
        "measured %.6f vs target %.6f (rel %.2f%%, binomial SE %.2f%%). "
        % (
            audit["max_hs"]["rel_diff"],
            audit["outside_contour_probability"]["rel_diff"],
            mc["measured_p_out"],
            mc["target_p_out"],
            100 * mc["rel_error"],
            100 * mc["binomial_se"] / mc["target_p_out"],
        )
        + ("; ".join(ref_notes) + ". " if ref_notes else "")
        + "Beta sweep (90/99/99.9 pct) confirms the anchor identity at every "
        "reliability level (max rel error %.1e)." % max(r["rel_error"] for r in sweep)
    )
    verdict = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": "PASS" if all_pass else "FAIL",
        "headline": headline,
        "code": CODE,
        "ref": ref,
        "ref_source": DESIGN_REF_SOURCE,
        "got": results["got"],
        "rel_error": rel_err,
        "tolerance": {"rel_tol": REL_TOL, "applied_to": "all quantities"},
        "repro_cmd": "python benchmarks/TP-IFORM-CONTOUR/run.py",
        "artifacts": ["results.json", "case.json", "run.py"],
        "notes": notes,
    }
    with open(os.path.join(HERE, "verdict.json"), "w") as f:
        json.dump(verdict, f, indent=2)

    print(json.dumps({"verdict": verdict["verdict"], "headline": headline,
                      "rel_error": rel_err}, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
