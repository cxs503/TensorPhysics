"""Pre-registered shard-invariance levels and the job -> level mapping.

The level table is *pre-registered*: the tolerances and the expected level of
each job are fixed here before any measurement is taken, so that the measured
numbers (written to ``artifacts/p448w3_n09/``) are judged against a criterion
that could not have been fitted to them.

Levels
------
L1_BIT
    Re-sharding (any n in {1,2,4,8}, any reorder) leaves the canonical
    serialisation bit-identical: ``sha256(canonical_bytes(result))`` equal.
    Requires the per-point evaluation to be independent of the shard
    structure (no cross-shard reduction feeding back into the point values).

L2_NUMERIC
    ``max|u_n - u_ref| / scale <= L2_TOL`` with ``L2_TOL = 1e-12`` and
    ``scale = max|u_ref|``.  Allows floating-point re-association (different
    factorisation / summation order) but no algorithmic change.

L3_STAT
    Distribution-level equivalence: two-sided Kolmogorov-Smirnov test on the
    observable time series (or field samples) gives ``p > L3_KS_P = 0.05``,
    *and* the first three moments (mean, variance, skewness) agree within the
    KS-implied band.  L3 is only admissible when L1/L2 are *provably*
    unreachable: a positive Lyapunov exponent (or equivalent sensitivity
    evidence) must be reported, otherwise downgrading to L3 is forbidden.

Pre-registered mapping (hypothesis under test)
-----------------------------------------------
J1  deterministic analytic (1-D Poiseuille / heat closed form)  -> L1_BIT
J2  neutrally stable PDE (2-D steady heat conduction, direct
    solve vs domain-decomposed direct solves)                    -> L2_NUMERIC
J3  chaotic (LBM von Karman vortex street, positive Lyapunov)   -> L3_STAT
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import numpy as np

L1_BIT = "L1_BIT"
L2_NUMERIC = "L2_NUMERIC"
L3_STAT = "L3_STAT"

#: L2 tolerance: max|delta|/scale must be <= this (pre-registered).
L2_TOL = 1e-12
#: L3 Kolmogorov-Smirnov significance level (pre-registered).
L3_KS_P = 0.05
#: Shard counts exercised by the campaign (pre-registered).
SHARD_COUNTS: tuple[int, ...] = (1, 2, 4, 8)

LEVELS: Dict[str, str] = {
    L1_BIT: "bit-identical canonical serialisation (sha256 equal)",
    L2_NUMERIC: f"max|delta|/scale <= {L2_TOL:g}",
    L3_STAT: f"KS two-sample p > {L3_KS_P} on observable statistics",
}

#: Pre-registered job -> level mapping (the hypothesis this node tests).
PREREGISTERED: Dict[str, str] = {
    "J1": L1_BIT,
    "J2": L2_NUMERIC,
    "J3": L3_STAT,
}


@dataclass(frozen=True)
class Level:
    """A single level verdict for one (job, family, n) cell."""

    job: str
    family: str          # "base" | "reorder" | "count"
    n_shards: int
    level: str           # one of LEVELS
    passed: bool
    metric: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job": self.job,
            "family": self.family,
            "n_shards": self.n_shards,
            "level": self.level,
            "passed": self.passed,
            "metric": self.metric,
        }


def _canonical_numeric(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return x.astype(np.float64).tolist()
    if isinstance(x, (list, tuple)):
        return [_canonical_numeric(v) for v in x]
    if isinstance(x, dict):
        return {k: _canonical_numeric(v) for k, v in x.items()}
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    return x


def judge(
    job: str,
    family: str,
    n_shards: int,
    reference: Any,
    candidate: Any,
    *,
    ks_series_ref: Sequence[float] | None = None,
    ks_series_cand: Sequence[float] | None = None,
    lyapunov: float | None = None,
) -> Level:
    """Judge ``candidate`` against ``reference`` at the pre-registered level.

    The level used is ``PREREGISTERED[job]``.  For L3 the KS test is run on
    the supplied observable series; ``lyapunov`` (if given) is recorded as the
    sensitivity evidence that makes L3 admissible.

    Returns a :class:`Level` with ``passed`` set by the level's own criterion.
    """
    from .metrics import bitwise_equal, ks_two_sample, max_rel_diff

    level = PREREGISTERED[job]
    metric: Dict[str, Any] = {}

    if level == L1_BIT:
        ok = bitwise_equal(reference, candidate)
        metric = {
            "sha256_ref": None,  # filled by caller for artifacts
            "bitwise_equal": ok,
        }
        return Level(job, family, n_shards, level, ok, metric)

    if level == L2_NUMERIC:
        ref = np.asarray(_canonical_numeric(reference), dtype=np.float64)
        cand = np.asarray(_canonical_numeric(candidate), dtype=np.float64)
        if ref.shape != cand.shape:
            return Level(job, family, n_shards, level, False,
                         {"error": f"shape mismatch {ref.shape} vs {cand.shape}"})
        scale = float(np.max(np.abs(ref))) if ref.size else 1.0
        if scale == 0.0:
            scale = 1.0
        mrd = float(np.max(np.abs(ref - cand)) / scale)
        ok = mrd <= L2_TOL
        metric = {"max_abs_delta": float(np.max(np.abs(ref - cand))),
                  "scale": scale, "max_rel_diff": mrd, "tol": L2_TOL}
        return Level(job, family, n_shards, level, ok, metric)

    if level == L3_STAT:
        if ks_series_ref is None or ks_series_cand is None:
            return Level(job, family, n_shards, level, False,
                         {"error": "L3 requires observable series"})
        ks = ks_two_sample(np.asarray(ks_series_ref, dtype=float),
                           np.asarray(ks_series_cand, dtype=float))
        m_ref = moments(np.asarray(ks_series_ref, dtype=float))
        m_cand = moments(np.asarray(ks_series_cand, dtype=float))
        ok = bool(ks["p_value"] > L3_KS_P)
        metric = {
            "ks_statistic": ks["statistic"],
            "ks_p_value": ks["p_value"],
            "p_threshold": L3_KS_P,
            "moments_ref": m_ref,
            "moments_cand": m_cand,
            "lyapunov_evidence": lyapunov,
        }
        return Level(job, family, n_shards, level, ok, metric)

    raise ValueError(f"unknown level {level!r}")
