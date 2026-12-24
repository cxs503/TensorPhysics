"""Monte Carlo uncertainty for the fatigue life.

Two dominant uncertainty sources are propagated:

1. **Ice load amplitude** — the pulse amplitudes are lognormal; a
   multiplicative lognormal factor (logsigma ``load_logsigma``) is
   applied to the whole force history to represent the uncertainty in
   the ice strength / concentration.
2. **S-N scatter** — the fatigue strength has lognormal scatter in
   log10(N) with sigma ``sn_logsigma`` (DNV-RP-C203 quotes a scatter
   of roughly 0.25-0.3 in log10 N for welded details). This is applied
   by drawing a per-run lognormal multiplier on the S-N intercept.

For each of ``n_runs`` realisations the full chain (load -> SDOF ->
rainflow -> Miner -> life) is run and the fatigue life is recorded.
The 5th and 95th percentiles give the confidence interval.
"""

from __future__ import annotations

import numpy as np

from .ice_load import ice_load_time_history
from .miner import fatigue_life
from .rainflow import rainflow_count
from .sn_curve import SNCurve
from .structure import SDOF, sdo_response


def monte_carlo_life(
    n_runs: int = 100,
    sn: SNCurve | None = None,
    sdo: SDOF | None = None,
    t_end: float = 100.0,
    dt: float = 0.01,
    load_logsigma: float = 0.3,
    sn_logsigma: float = 0.25,
    seed: int = 42,
) -> dict:
    """Run the Monte Carlo fatigue life study.

    Returns a dict with keys ``lives`` (array, s), ``p05``, ``p50``,
    ``p95`` (s), ``ci_width_decades`` (log10(p95/p05)), and ``n_runs``.
    """
    if sn is None:
        sn = SNCurve(m=3.0, log_c=12.192)
    if sdo is None:
        sdo = SDOF()

    rng = np.random.default_rng(seed)
    lives = np.empty(n_runs)
    for r in range(n_runs):
        # Per-run ice load realisation (fresh pulse train + amplitude factor).
        t, f = ice_load_time_history(
            t_end=t_end, dt=dt, seed=seed + 100000 + r
        )
        load_factor = float(rng.lognormal(mean=0.0, sigma=load_logsigma))
        f = f * load_factor

        # Per-run S-N scatter: shift the intercept in log10 space.
        sn_shift = float(rng.normal(0.0, sn_logsigma))
        sn_run = SNCurve(m=sn.m, log_c=sn.log_c + sn_shift)

        _, sigma = sdo_response(sdo, t, f)
        cycles = rainflow_count(sigma)
        lives[r] = fatigue_life(cycles, sn_run, t_end)

    finite = np.isfinite(lives)
    p05 = float(np.percentile(lives[finite], 5)) if finite.any() else float("nan")
    p50 = float(np.percentile(lives[finite], 50)) if finite.any() else float("nan")
    p95 = float(np.percentile(lives[finite], 95)) if finite.any() else float("nan")
    ci_width = float(np.log10(p95 / p05)) if (p05 > 0 and p95 > 0) else float("inf")
    return {
        "lives": lives,
        "p05": p05,
        "p50": p50,
        "p95": p95,
        "ci_width_decades": ci_width,
        "n_runs": n_runs,
    }
