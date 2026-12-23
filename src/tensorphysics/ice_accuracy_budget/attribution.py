"""Variance attribution and reverse-solution for the ice-navigation chain.

The attribution table answers *which stage of the chain dominates the
end-to-end uncertainty*: for each input (or stage) it reports the share of
the end-to-end variance it produces, computed both by the delta method
(``(dY/dx_i)^2 Var(x_i) / Var(Y)``) and by the Monte-Carlo route (variance
of ``Y`` with the input held at its mean -- a first-order Sobol proxy).

The reverse-solution answers the KPI question *"if the end-to-end 95 % CI
must be compressed to a relative half-width of 10 %, which stage must
improve, and by how much"*: for each stage it reports the required variance
reduction factor ``r_i`` such that ``sum_j r_j * V_j <= V_target`` with the
other stages held at their current level.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .artifact_ingest import UncertaintyInput
from .chain import IceChain
from .propagate import (
    DeltaResult,
    McResult,
    _qoi,
    _to_chain_inputs,
    sample_inputs,
)


@dataclass
class AttributionTable:
    """Per-stage variance attribution of the end-to-end QoI."""

    qoi: str
    total_variance: float
    #: stage -> {input -> share}
    shares: Dict[str, Dict[str, float]]
    #: stage -> total share (sum over its inputs)
    stage_shares: Dict[str, float]
    #: sum of all shares (must be 100 % +- 1 %)
    sum_shares: float
    method: str = "delta"
    #: MC first-order Sobol proxy (optional cross-check)
    mc_shares: Optional[Dict[str, float]] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "qoi": self.qoi,
            "total_variance": self.total_variance,
            "shares": self.shares,
            "stage_shares": self.stage_shares,
            "sum_shares": self.sum_shares,
            "method": self.method,
            "mc_shares": self.mc_shares,
        }


def attribution_table(
    chain: IceChain,
    inputs: Sequence[UncertaintyInput],
    delta: DeltaResult,
    *,
    mc: Optional[McResult] = None,
    n_mc_attribution: int = 20_000,
    seed: int = 20261223,
) -> AttributionTable:
    """Build the attribution table (delta route, MC cross-check optional).

    The delta route is exact for the first-order decomposition
    (``sum_i (dY/dx_i)^2 Var(x_i) = Var(Y)`` by construction).  The MC route
    (when ``mc`` is given) recomputes the variance with each input frozen at
    its mean on a fresh same-seed stream and reports the *first-order Sobol
    proxy* ``V_i / V``; the two are cross-checked in the report.
    """
    # -- delta route --------------------------------------------------------
    total_var = delta.variance
    shares: Dict[str, Dict[str, float]] = {}
    stage_shares: Dict[str, float] = {}
    for u in inputs:
        v_i = delta.contributions[u.name]
        share = v_i / total_var if total_var > 0 else 0.0
        shares.setdefault(u.stage, {})[u.name] = float(share)
        stage_shares[u.stage] = stage_shares.get(u.stage, 0.0) + float(share)

    # -- MC route (first-order Sobol proxy) ---------------------------------
    # The proxy is ``V_i ~ Var(Y) - Var(Y | x_i = mean)``, evaluated through
    # the *vectorised* chain (fast; the scalar and vectorised routes agree
    # to < 1e-6, see ``test_vectorised_matches_scalar``).
    mc_shares: Optional[Dict[str, float]] = None
    if mc is not None:
        from .propagate import monte_carlo as _mc  # noqa: PLC0415

        n = n_mc_attribution
        mc_full = _mc(chain, inputs, n=n,
                      qoi=delta.qoi, seed=seed, vectorised=True)
        var_full = mc_full.variance
        mc_shares = {}
        for u in inputs:
            # freeze this input at its mean, resample the rest on a fresh
            # stream (independent seed per input)
            seed_i = seed + 1000 + abs(hash(u.name)) % 1000
            mc_frozen = _mc(chain, inputs, n=n, qoi=delta.qoi, seed=seed_i,
                            freeze={u.name: u.nominal}, vectorised=True)
            var_frozen = mc_frozen.variance
            v_i_mc = max(var_full - var_frozen, 0.0)
            mc_shares[u.name] = v_i_mc / var_full if var_full > 0 else 0.0

    return AttributionTable(
        qoi=delta.qoi,
        total_variance=total_var,
        shares=shares,
        stage_shares=stage_shares,
        sum_shares=sum(stage_shares.values()),
        method="delta",
        mc_shares=mc_shares,
    )


# ---------------------------------------------------------------------------
# reverse solution
# ---------------------------------------------------------------------------


def reverse_solution(
    attribution: AttributionTable,
    *,
    target_halfwidth_rel: float = 0.10,
    mean: float,
) -> Dict[str, Any]:
    """Reverse-solution: required per-stage variance reduction for a target.

    The target is a 95 % CI relative half-width ``h``, i.e. a variance
    ``V_target = (h * mean / 1.96)^2``.  For each stage ``s`` the *required
    reduction factor* ``r_s`` is the factor by which the stage's variance
    contribution must shrink so that, with the other stages unchanged, the
    total meets the target:

        r_s = (V_target - V_other) / V_s   (if V_target > V_other, else 0)

    ``r_s <= 1`` means "no improvement needed"; ``r_s`` is reported as a
    percentage reduction ``(1 - r_s) * 100``.
    """
    v_target = (target_halfwidth_rel * mean / 1.96) ** 2
    v_total = attribution.total_variance
    out: Dict[str, Any] = {
        "target_halfwidth_rel": target_halfwidth_rel,
        "target_variance": v_target,
        "current_variance": v_total,
        "current_halfwidth_rel": 1.96 * math.sqrt(v_total) / mean,
        "stages": {},
        "feasible_with_single_stage": False,
        #: the *uniform* reduction: shrink every stage's variance by this
        #: factor (``r * V_total <= V_target``) -- the "reduce everything
        #: by r" answer when no single stage can be the sole lever.
        "uniform_reduction_factor": v_target / v_total if v_total > 0 else 0.0,
        "uniform_reduction_pct": (
            (1.0 - v_target / v_total) * 100.0 if v_total > 0 else 0.0
        ),
    }
    for stage, share in attribution.stage_shares.items():
        v_s = share * v_total
        v_other = v_total - v_s
        if v_target > v_other:
            # this stage *can* be the single lever: reduce it by r_s
            # (with the others unchanged) to meet the target.
            r_s = (v_target - v_other) / v_s
            out["stages"][stage] = {
                "current_share": share,
                "current_variance": v_s,
                "required_reduction_factor": r_s,
                "required_reduction_pct": (1.0 - r_s) * 100.0,
                "feasible": r_s > 0.0,
                "note": "single-stage lever",
            }
            if 0.0 < r_s <= 1.0:
                out["feasible_with_single_stage"] = True
        else:
            # even with this stage at ZERO the other stages alone exceed
            # the target -- so it is *not* a single-stage lever; it must be
            # reduced together with the others (see uniform_reduction).
            out["stages"][stage] = {
                "current_share": share,
                "current_variance": v_s,
                "required_reduction_factor": 0.0,
                "required_reduction_pct": 0.0,
                "feasible": False,
                "note": (
                    "not a single-stage lever: the other stages alone "
                    "exceed the target (reduce jointly)"
                ),
            }
    return out
