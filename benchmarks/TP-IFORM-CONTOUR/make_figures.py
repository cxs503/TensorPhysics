#!/usr/bin/env python
"""Generate report figures for TP-IFORM-CONTOUR (m33122).

Fig 1: IFORM contour in (H_s, T_z) space vs the moment-matched Gaussian
       surrogate's chi-square ellipse, with the exact max-H_s anchor marked.
Fig 2: convergence/sensitivity — angle refinement, MC probability content,
       beta sweep.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from tensorphysics.design_sea_state.api import (  # noqa: E402
    build_model,
    gaussian_surrogate,
)
from tensorphysics.design_sea_state.iform import (  # noqa: E402
    iform_contour,
    max_response_on_contour,
)
from tensorphysics.design_sea_state.reliability_index import (  # noqa: E402
    beta_cornell_from_pf,
    pout_from_beta_contour,
)
from tensorphysics.design_sea_state.rosenblatt import (  # noqa: E402
    standard_normal_cdf,
)

BETA = 2.3263478740408408
K, ALPHA, GAMMA = 1.6, 2.6, 0.6


def moment_grid(model, n_h=160, n_t=160):
    hs = np.linspace(GAMMA + 1e-3, 14.0, n_h)
    tz = np.linspace(0.5, 16.0, n_t)
    H, T = np.meshgrid(hs, tz, indexing="ij")
    W = np.vectorize(model.joint_pdf)(H, T)
    return H, T, W


def main() -> None:
    results = json.load(open(os.path.join(HERE, "results.json")))
    model = build_model(
        {"hs_weibull": {"k": K, "alpha": ALPHA, "gamma": GAMMA}, "annual_pf": 0.01}
    )
    contour = iform_contour(model, BETA, 288)
    hs_c = np.array([p.hs for p in contour])
    tz_c = np.array([p.tz for p in contour])
    anchor_hs = model.hs_marginal.ppf(standard_normal_cdf(BETA))
    anchor_tz = model.tz_conditional.median(anchor_hs)

    # Gaussian surrogate (moment-matched) -> its IFORM contour IS the ellipse
    H, T, W = moment_grid(model)
    surrogate = gaussian_surrogate(model, (H, T, W))
    ell = iform_contour(surrogate, BETA, 256)
    hs_e = np.array([p.hs for p in ell])
    tz_e = np.array([p.tz for p in ell])

    # ---------------- Fig 1 ----------------
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=150)
    ax.plot(hs_c, tz_c, "-", color="tab:blue", lw=2.0,
            label="IFORM contour (Rosenblatt, 288 pts)")
    ax.plot(hs_e, tz_e, "--", color="tab:gray", lw=1.6,
            label="Gaussian surrogate chi-square ellipse")
    ax.plot([anchor_hs], [anchor_tz], "r*", ms=16,
            label=f"exact anchor max H$_s$ = {anchor_hs:.4f} m")
    ax.set_xlabel(r"$H_s$ (m)")
    ax.set_ylabel(r"$T_z$ (s)")
    ax.set_title(
        f"IFORM environmental contour, beta = {BETA:.4f} "
        f"(100-yr, p$_f$ = 0.01)\n"
        f"outside-contour probability = exp(-beta$^2$/2) = "
        f"{pout_from_beta_contour(BETA):.5f}"
    )
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p1 = os.path.join(HERE, "fig1_contour.png")
    fig.savefig(p1)
    plt.close(fig)

    # ---------------- Fig 2 ----------------
    conv = results["convergence"]
    refn = conv["angle_refinement"]
    mc = conv["mc_probability_content"]
    sweep = conv["beta_sweep"]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), dpi=150)

    ax = axes[0]
    n_th = [r["n_theta"] for r in refn]
    resp_err = [r["response_rel_error_vs_fine"] for r in refn]
    ax.semilogy(n_th, [max(e, 1e-12) for e in resp_err], "o-", color="tab:blue")
    ax.axhline(0.01, color="r", ls=":", lw=1.2, label="rel_tol = 1%")
    ax.set_xlabel("n_theta (angle samples)")
    ax.set_ylabel("response-peak rel. error vs 288-pt")
    ax.set_title("a) angle refinement\n(max H$_s$ exact at all n)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, which="both")

    ax = axes[1]
    target = mc["target_p_out"]
    meas = mc["measured_p_out"]
    se = mc["binomial_se"]
    ax.bar(["analytic\ntarget", "MC 100k\nsamples"], [target, meas],
           color=["tab:blue", "tab:orange"], width=0.5)
    ax.errorbar([1], [meas], yerr=se, fmt="none", color="k", capsize=6,
                label=f"binomial SE = {se:.5f}")
    ax.axhline(target, color="tab:blue", ls=":", lw=1.2)
    ax.set_ylabel("P(outside contour)")
    ax.set_title(f"b) probability content\nz = {mc['z_score']:.2f} (|z|<2 ok)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[2]
    b = [r["beta"] for r in sweep]
    num = [r["max_hs_numeric"] for r in sweep]
    ana = [r["max_hs_analytic"] for r in sweep]
    ax.plot(b, ana, "s--", color="tab:gray", label="analytic F$_H$$^{-1}$(Phi(beta))")
    ax.plot(b, num, "o-", color="tab:blue", ms=6, label="contour max (144 pts)")
    ax.set_xlabel("beta (reliability radius)")
    ax.set_ylabel(r"$H_s$ (m)")
    ax.set_title("c) anchor identity across\n90 / 99 / 99.9 percentiles")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    p2 = os.path.join(HERE, "fig2_convergence.png")
    fig.savefig(p2)
    plt.close(fig)

    out = {}
    for p in (p1, p2):
        with open(p, "rb") as f:
            out[os.path.basename(p)] = base64.b64encode(f.read()).decode()
    json.dump(out, open(os.path.join(HERE, "figures_b64.json"), "w"))
    print("figures written:", p1, p2)


if __name__ == "__main__":
    main()
