"""Fail-closed A100 acceptance gates for the full-compute demo.

Two explicit modes:

* ``strict-80g`` (default, unchanged): exactly one visible A100 SXM board
  with at least 75 GiB. Only results from this mode may be reported as
  80GB acceptance.
* ``explore-40g`` (opt-in): exactly one visible A100 board with at least
  16 GiB. Results are exploration only and must never be reported as
  80GB acceptance.

The mode is selected by the ``--acceptance`` flag or the ``A100_ACCEPTANCE``
environment variable; the flag wins.
"""

import os

STRICT = "strict-80g"
EXPLORE = "explore-40g"
MODES = (STRICT, EXPLORE)
ENV = "A100_ACCEPTANCE"

STRICT_MIN_BYTES = 75 * 1024**3
EXPLORE_MIN_BYTES = 16 * 1024**3


def resolve(mode=None):
    """CLI value > environment > strict default."""
    value = mode or os.getenv(ENV) or STRICT
    if value not in MODES:
        raise ValueError(f"acceptance must be one of {MODES}, got {value!r}")
    return value


def check(mode, name, total_memory_bytes, device_count):
    """Fail-closed hardware gate; returns the measured total memory."""
    if mode not in MODES:
        raise ValueError(f"acceptance must be one of {MODES}, got {mode!r}")
    if device_count != 1:
        raise RuntimeError("expected exactly one visible GPU")
    if "A100" not in name:
        raise RuntimeError("expected an NVIDIA A100")
    if mode == STRICT:
        if "SXM" not in name or total_memory_bytes < STRICT_MIN_BYTES:
            raise RuntimeError("expected one visible full A100 SXM 80GB")
    elif total_memory_bytes < EXPLORE_MIN_BYTES:
        raise RuntimeError(
            "explore-40g requires one visible A100 with at least 16 GiB"
        )
    return total_memory_bytes
