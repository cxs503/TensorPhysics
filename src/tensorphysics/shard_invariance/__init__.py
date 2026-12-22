"""Shard-invariance levels for real solver jobs (P448W3-N09).

Extends the synthetic-payload sharding contract (``tensorphysics.sharding`` /
``sharding_cluster``, P96W3-N11) from *parameter-scan* payloads to *real solver
jobs*: a deterministic analytic job (J1), a neutrally-stable PDE job (J2) and a
chaotic job (J3).  For each job we run the solver with ``n in {1,2,4,8}`` shards
(each shard an independent subprocess, results merged through the aggregation
contract) and under two perturbation families:

* **count change**  -- ``n -> 2n`` (different subdomain partitioning);
* **reorder**       -- same ``n``, subdomain partitioning order / inter-shard
  boundary-layer assignment permuted.

Three invariance levels are pre-registered (see :mod:`.levels`):

* **L1_BIT**   -- bit-identical after re-sharding (sha256 of the canonical
  serialisation is equal);
* **L2_NUMERIC** -- numerically equivalent, ``max|delta|/scale <= 1e-12``;
* **L3_STAT**  -- statistically equivalent (KS test on distribution-level
  statistics, ``p > 0.05``).

The pre-registered job -> level mapping is ``J1 -> L1``, ``J2 -> L2``,
``J3 -> L3``.  Any counter-example must carry a root cause (floating-point
summation order / RNG consumption order / boundary-layer double counting).
"""

from .levels import (
    LEVELS,
    L1_BIT,
    L2_NUMERIC,
    L3_STAT,
    L2_TOL,
    L3_KS_P,
    PREREGISTERED,
    Level,
    judge,
)
from .metrics import (
    canonical_bytes,
    sha256_of,
    bitwise_equal,
    max_rel_diff,
    ks_two_sample,
    moments,
    lyapunov_benettin,
)

__all__ = [
    "LEVELS", "L1_BIT", "L2_NUMERIC", "L3_STAT", "L2_TOL", "L3_KS_P",
    "PREREGISTERED", "Level", "judge",
    "canonical_bytes", "sha256_of", "bitwise_equal", "max_rel_diff",
    "ks_two_sample", "moments", "lyapunov_benettin",
]
