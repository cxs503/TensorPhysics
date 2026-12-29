"""Fail-closed relative errors for SUBOFF AD/FD evidence and probe histories."""
import math


def relative_error(value: float, reference: float) -> float:
    """Return a finite relative error or reject unjudgeable evidence."""
    if not (math.isfinite(value) and math.isfinite(reference)):
        raise ValueError("nonfinite SUBOFF evidence")
    if reference == 0.0:
        if value == 0.0:
            return 0.0
        raise ValueError("nonzero SUBOFF value against zero reference")
    error = abs(value - reference) / abs(reference)
    if not math.isfinite(error):
        raise ValueError("nonfinite SUBOFF relative error")
    return error


def forward_history_error(values, references) -> float:
    """Compare all aligned probes, rejecting missing or invalid observations."""
    errors = [relative_error(a, b) for a, b in zip(values, references, strict=True)]
    if not errors:
        raise ValueError("empty SUBOFF probe history")
    return max(errors)
