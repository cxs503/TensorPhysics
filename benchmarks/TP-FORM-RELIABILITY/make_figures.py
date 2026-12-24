#!/usr/bin/env python
"""Generate report figures for TP-FORM-RELIABILITY from results.json (zero hand-copy)."""
from __future__ import annotations

import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results.json")))
P = R["params"]


def fig_linear(path: str) -> None:
    """g(u1,u2) landscape in Nataf u-space + HL-RF convergence history."""
    import numpy as np

    u1 = np.linspace(-5.0, 5.0, 401)
    u2 = np.linspace(-5.0, 5.0, 401)
    U1, U2 = np.meshgrid(u1, u2)
    G = (P["mu_R"] + P["sigma_R"] * U1) - (P["mu_S"] + P["sigma_S"] * U2)

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    cs = ax.contourf(U1, U2, G, levels=40, cmap="RdYlGn", alpha=0.9)
    ax.contour(U1, U2, G, levels=[0.0], colors="k", linewidths=2.0)
    ax.text(4.6, -4.6, "g > 0 (safe)", color="darkgreen", fontsize=9)
    ax.text(-4.9, 4.6, "g < 0 (failure)", color="darkred", fontsize=9)
    ax.plot([0.0], [0.0], "ko", ms=7, label="median point u=0")
    du = R["form_linear"]["design_point_u"]
    ax.plot(du[0], du[1], "b*", ms=16, label=f"design point u* = ({du[0]:.2f}, {du[1]:.2f})")
    ax.annotate(
        f"beta = {R['form_linear']['beta']:.4f}\nalpha = ({R['form_linear']['alpha'][0]:.3f}, "
        f"{R['form_linear']['alpha'][1]:.3f})",
        xy=(du[0], du[1]), xytext=(du[0] + 0.9, du[1] - 1.6),
        arrowprops=dict(arrowstyle="->", color="b"), color="b", fontsize=9,
    )
    ax.set_xlabel("u1  (R standardized)")
    ax.set_ylabel("u2  (S standardized)")
    ax.set_title("TP-FORM-RELIABILITY (a): linear limit state g = R - S in Nataf u-space")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)

    axh = fig.add_axes([0.15, 0.12, 0.30, 0.22])
    hist = R["convergence_history"]["linear"]
    axh.plot(range(1, len(hist) + 1), hist, "o-", ms=4, lw=1.2)
    axh.axhline(4.0, color="gray", ls="--", lw=0.8)
    axh.set_title("HL-RF beta history (linear)", fontsize=8)
    axh.set_xlabel("iteration", fontsize=8)
    axh.set_ylabel("beta", fontsize=8)
    axh.tick_params(labelsize=7)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_exponential(path: str) -> None:
    """g(u) curve for the exponential limit state + HL-RF convergence history."""
    import numpy as np

    u = np.linspace(-4.0, 4.0, 801)
    g = np.exp(P["exp_threshold"]) - np.exp(P["mu_X"] + P["sigma_X"] * u)

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.plot(u, g, "b-", lw=2.0, label="g(u) = exp(2) - exp(1 + 0.5 u)")
    ax.axhline(0.0, color="k", lw=1.0)
    ax.axvspan(P["exp_threshold"], 4.0, color="red", alpha=0.12, label="failure region u > 2")
    ax.plot([P["exp_threshold"]], [0.0], "b*", ms=16,
            label=f"design point u* = {P['exp_threshold']:.1f}  (x* = {R['design_point_audit']['got_x_star']:.1f})")
    ax.set_xlabel("u  (X standardized, X ~ N(1, 0.5))")
    ax.set_ylabel("g(u)")
    ax.set_title("TP-FORM-RELIABILITY (b): exponential limit state, strongly nonlinear in X")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    axh = fig.add_axes([0.15, 0.12, 0.30, 0.22])
    hist = R["convergence_history"]["exponential"]
    axh.plot(range(1, len(hist) + 1), hist, "o-", ms=4, lw=1.2)
    axh.axhline(2.0, color="gray", ls="--", lw=0.8)
    axh.set_title("HL-RF beta history (exponential)", fontsize=8)
    axh.set_xlabel("iteration", fontsize=8)
    axh.set_ylabel("beta", fontsize=8)
    axh.tick_params(labelsize=7)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig_linear(os.path.join(HERE, "fig_linear_u_space.png"))
    fig_exponential(os.path.join(HERE, "fig_exponential_limit_state.png"))
    print("figures written")
