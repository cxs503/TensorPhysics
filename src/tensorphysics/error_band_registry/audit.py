"""Zero-manual-transcription audit: recompute every registry number from the
raw evidence stream and assert the difference is <= 1e-12.

The audit is the node's AC6: *"recompute 模式对注册表全部数字重算，差异
≤1e-12"*.  It re-runs the *entire* extract -> register -> band pipeline on the
same evidence and compares every float in the serialised registry against the
first-pass numbers.  Because the pipeline is pure (no RNG, no external state),
the recomputed numbers must be bit-identical -- the ``1e-12`` bound is a
generous guard against any future float reordering.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .extractor import ErrorEvidence
from .registry import ErrorBandRegistry

__all__ = ["AUDIT_EPS", "ZeroManualAudit", "AuditResult"]

#: the node's recompute-difference bound
AUDIT_EPS = 1e-12


@dataclass
class AuditResult:
    """Result of the zero-manual-transcription audit."""

    max_diff: float
    pass_: bool
    checked: int
    mismatches: list[str]

    def to_dict(self) -> dict:
        return {
            "max_diff": self.max_diff,
            "pass": self.pass_,
            "checked": self.checked,
            "mismatches": self.mismatches,
        }


class ZeroManualAudit:
    """Recompute-mode audit: rebuild the registry and diff every number."""

    def __init__(self, registry: ErrorBandRegistry):
        self.registry = registry

    def run(self, evidence: Iterable[ErrorEvidence]) -> AuditResult:
        """Rebuild a fresh registry from ``evidence`` and diff against ``self``."""
        first = self.registry.to_dict()

        reg2 = ErrorBandRegistry()
        reg2.add_many(list(evidence))
        reg2.build_bands()
        second = reg2.to_dict()

        max_diff = 0.0
        checked = 0
        mismatches: list[str] = []

        def _walk(a: object, b: object, path: str) -> None:
            nonlocal max_diff, checked
            if isinstance(a, dict) and isinstance(b, dict):
                for k in a:
                    if k not in b:
                        mismatches.append(f"{path}.{k}: missing in recompute")
                        continue
                    _walk(a[k], b[k], f"{path}.{k}")
                return
            if isinstance(a, list) and isinstance(b, list):
                if len(a) != len(b):
                    mismatches.append(f"{path}: length {len(a)} != {len(b)}")
                    return
                for i, (x, y) in enumerate(zip(a, b)):
                    _walk(x, y, f"{path}[{i}]")
                return
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                checked += 1
                d = abs(float(a) - float(b))
                if d > max_diff:
                    max_diff = d
                if d > AUDIT_EPS:
                    mismatches.append(f"{path}: {a} != {b} (diff {d})")
                return
            # strings / bools / None: must be equal
            if a != b:
                mismatches.append(f"{path}: {a!r} != {b!r}")

        _walk(first, second, "registry")
        return AuditResult(
            max_diff=max_diff,
            pass_=max_diff <= AUDIT_EPS and not mismatches,
            checked=checked,
            mismatches=mismatches,
        )
