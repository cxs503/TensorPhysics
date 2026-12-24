"""Metrics for shard-invariance judging.

* ``canonical_bytes`` / ``sha256_of`` / ``bitwise_equal`` -- L1 evidence.
  The canonical serialisation is a deterministic JSON dump (sorted keys,
  float64 round-trip) so that bit-identity of the *numbers* is what is
  tested, not incidental dict ordering.
* ``max_rel_diff`` -- L2 evidence: ``max|a-b| / max|a|``.
* ``ks_two_sample`` / ``moments`` -- L3 evidence: two-sided KS test and the
  first three moments (mean, variance, skewness) of an observable series.
* ``lyapunov_benettin`` -- Benettin (1984) estimate of the largest Lyapunov
  exponent from the exponential growth of a separation vector, with
  periodic re-orthonormalisation.  Positive value = chaotic = L1/L2
  unreachable for long-enough integrations.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Dict, Sequence

import numpy as np

try:
    from scipy import stats as _stats
except ImportError:  # pragma: no cover - scipy is a declared test dep
    _stats = None


# ---------------------------------------------------------------------------
# L1: bit-level
# ---------------------------------------------------------------------------

def canonical_bytes(obj: Any) -> bytes:
    """Deterministic serialisation of a numeric result (L1 comparison basis)."""
    def _norm(x: Any) -> Any:
        if isinstance(x, np.ndarray):
            return [float(v) for v in x.astype(np.float64).ravel().tolist()]
        if isinstance(x, (list, tuple)):
            return [_norm(v) for v in x]
        if isinstance(x, dict):
            return {str(k): _norm(v) for k, v in x.items()}
        if isinstance(x, (np.floating, float)):
            return float(x)
        if isinstance(x, (np.integer, int)) and not isinstance(x, bool):
            return int(x)
        if isinstance(x, str):
            return x
        raise TypeError(f"non-serialisable type in canonical_bytes: {type(x)!r}")
    return json.dumps(_norm(obj), sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_of(obj: Any) -> str:
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def bitwise_equal(a: Any, b: Any) -> bool:
    """True iff the canonical serialisations are byte-identical."""
    return canonical_bytes(a) == canonical_bytes(b)


# ---------------------------------------------------------------------------
# L2: numeric equivalence
# ---------------------------------------------------------------------------

def max_rel_diff(a: Any, b: Any) -> Dict[str, float]:
    """``max|a-b| / max|a|`` with a zero-safe scale."""
    ra = np.asarray(a, dtype=np.float64)
    rb = np.asarray(b, dtype=np.float64)
    if ra.shape != rb.shape:
        raise ValueError(f"shape mismatch: {ra.shape} vs {rb.shape}")
    delta = np.abs(ra - rb)
    scale = float(np.max(np.abs(ra))) if ra.size else 0.0
    if scale == 0.0:
        scale = 1.0
    return {
        "max_abs_delta": float(np.max(delta)) if delta.size else 0.0,
        "scale": scale,
        "max_rel_diff": float(np.max(delta) / scale) if delta.size else 0.0,
    }


# ---------------------------------------------------------------------------
# L3: statistical equivalence
# ---------------------------------------------------------------------------

def moments(x: Sequence[float] | np.ndarray) -> Dict[str, float]:
    """First three moments: mean, variance, skewness (Fisher)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return {"mean": float("nan"), "var": float("nan"), "skew": float("nan")}
    m = float(x.mean())
    sd = float(x.std(ddof=1))
    var = sd * sd
    skew = float(((x - m) ** 3).mean() / (sd ** 3)) if sd > 0 else 0.0
    return {"mean": m, "var": var, "skew": skew}


def ks_two_sample(a: Sequence[float] | np.ndarray,
                  b: Sequence[float] | np.ndarray) -> Dict[str, float]:
    """Two-sided two-sample Kolmogorov-Smirnov test."""
    if _stats is None:  # pragma: no cover
        raise RuntimeError("scipy required for KS test")
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    res = _stats.ks_2samp(a, b)
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue),
            "n_a": int(a.size), "n_b": int(b.size)}


# ---------------------------------------------------------------------------
# Lyapunov (Benettin) -- sensitivity evidence for L3 admissibility
# ---------------------------------------------------------------------------

def lyapunov_benettin(
    step_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    n_steps: int,
    n_reorth: int,
    eps: float = 1e-8,
) -> Dict[str, float]:
    """Largest Lyapunov exponent via Benettin's method.

    ``step_fn`` advances one trajectory by one time step (deterministic map).
    A reference trajectory and a perturbed twin (``x0 + eps*e``) are evolved;
    every ``n_reorth`` steps the separation vector is re-orthonormalised and
    its logarithmic growth accumulated.

    Returns ``lambda_max`` (per step), the mean log-growth, and the number of
    re-orthonormalisations.  ``lambda_max > 0`` is the evidence that bit-level
    (L1) and 1e-12-level (L2) invariance are unreachable for integrations
    longer than ``~ log(1e-12/eps) / lambda_max`` steps.
    """
    x_ref = np.array(x0, dtype=np.float64)
    d = np.array(x0, dtype=np.float64)
    d /= np.linalg.norm(d)
    x_twin = x_ref + eps * d

    log_growth = 0.0
    n_ro = 0
    for s in range(n_steps):
        x_ref = step_fn(x_ref)
        x_twin = step_fn(x_twin)
        if (s + 1) % n_reorth == 0:
            sep = x_twin - x_ref
            nrm = float(np.linalg.norm(sep))
            if nrm == 0.0 or not np.isfinite(nrm):
                return {"lambda_max": float("nan"), "mean_log_growth": float("nan"),
                        "n_reorth": n_ro, "failed": True}
            log_growth += np.log(nrm / eps)
            # re-orthonormalise: keep direction, reset length to eps
            x_twin = x_ref + eps * sep / nrm
            n_ro += 1
    if n_ro == 0:
        return {"lambda_max": float("nan"), "mean_log_growth": float("nan"),
                "n_reorth": 0, "failed": True}
    lam = float(log_growth / n_steps)
    return {"lambda_max": lam,
            "mean_log_growth": float(log_growth / n_ro),
            "n_reorth": n_ro,
            "failed": False}
