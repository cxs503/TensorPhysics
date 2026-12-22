"""Fail-closed selection engine: dual-gate filtering over the error-band registry.

A query asks: *"which method family can I trust to within ``budget`` percent
under ``work_conditions``?"*  The selector answers with a
:class:`SelectionDecision`:

* **Gate A -- error-band budget**: the family's ``upper_bound`` (p90 for
  ``n >= 3``) must be ``<= budget``.  A band whose upper bound exceeds the
  budget is rejected with ``BAND_EXCEEDS_BUDGET``.
* **Gate B -- domain membership**: every *required* work condition must be
  present in the family's ``domain`` (the data-carried condition labels).  A
  query naming a condition the family never saw is rejected with
  ``DOMAIN_OUT_OF_SCOPE``.

Either gate failing -> ``REJECT`` with a *reason string* (fail-closed).  A
band with ``n < 3`` is ``routable=False`` and is rejected with
``INSUFFICIENT_EVIDENCE`` before either gate is evaluated -- the registry
*registers* thin bands but the selector never *routes* on them.

The selector never extrapolates: a query whose conditions are not all covered
by the family's observed domain is rejected (``DOMAIN_OUT_OF_SCOPE``), which is
what the node's "外推 0 次" acceptance criterion pins down.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .registry import MIN_EVIDENCE_FOR_ROUTING, ErrorBand, ErrorBandRegistry

__all__ = [
    "REASON_BAND_EXCEEDS_BUDGET",
    "REASON_DOMAIN_OUT_OF_SCOPE",
    "REASON_INSUFFICIENT_EVIDENCE",
    "REASON_NO_BAND",
    "SelectionDecision",
    "FailClosedSelector",
]

REASON_BAND_EXCEEDS_BUDGET = "BAND_EXCEEDS_BUDGET"
REASON_DOMAIN_OUT_OF_SCOPE = "DOMAIN_OUT_OF_SCOPE"
REASON_INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
REASON_NO_BAND = "NO_BAND"


@dataclass(frozen=True)
class SelectionDecision:
    """One fail-closed selection decision."""

    method_family: str
    work_conditions: tuple[str, ...]
    budget: float
    admitted: bool
    reason: str
    band: ErrorBand | None = None
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "method_family": self.method_family,
            "work_conditions": list(self.work_conditions),
            "budget": self.budget,
            "admitted": self.admitted,
            "reason": self.reason,
            "detail": self.detail,
            "band": self.band.to_dict() if self.band else None,
        }


class FailClosedSelector:
    """Dual-gate fail-closed selector over a :class:`ErrorBandRegistry`."""

    def __init__(self, registry: ErrorBandRegistry):
        self.registry = registry

    def select(
        self,
        method_family: str,
        work_conditions: Iterable[str],
        budget: float,
    ) -> SelectionDecision:
        """Route one query; returns a decision (never raises on rejection)."""
        conds = tuple(dict.fromkeys(str(c) for c in work_conditions))
        band = self.registry.band(method_family)

        if band is None:
            return SelectionDecision(
                method_family=method_family,
                work_conditions=conds,
                budget=budget,
                admitted=False,
                reason=REASON_NO_BAND,
                detail=f"no error band registered for family '{method_family}'",
            )

        # fail-closed: thin band never routes
        if not band.routable:
            return SelectionDecision(
                method_family=method_family,
                work_conditions=conds,
                budget=budget,
                admitted=False,
                reason=REASON_INSUFFICIENT_EVIDENCE,
                band=band,
                detail=(
                    f"band '{band.method_family}' has n={band.evidence_count} "
                    f"< {MIN_EVIDENCE_FOR_ROUTING}; registered but not routable"
                ),
            )

        # Gate A -- budget
        if band.upper_bound > budget:
            return SelectionDecision(
                method_family=method_family,
                work_conditions=conds,
                budget=budget,
                admitted=False,
                reason=REASON_BAND_EXCEEDS_BUDGET,
                band=band,
                detail=(
                    f"band upper_bound={band.upper_bound:.4f}% > budget={budget:.4f}% "
                    f"(p90={band.p90_error:.4f}%, n={band.evidence_count})"
                ),
            )

        # Gate B -- domain membership (every required condition must be seen)
        domain_set = set(band.domain)
        missing = [c for c in conds if c not in domain_set]
        if missing:
            return SelectionDecision(
                method_family=method_family,
                work_conditions=conds,
                budget=budget,
                admitted=False,
                reason=REASON_DOMAIN_OUT_OF_SCOPE,
                band=band,
                detail=(
                    f"conditions {missing} not observed in family domain "
                    f"{list(band.domain)}; no extrapolation allowed"
                ),
            )

        return SelectionDecision(
            method_family=method_family,
            work_conditions=conds,
            budget=budget,
            admitted=True,
            reason="ADMITTED",
            band=band,
            detail=(
                f"band median={band.median_error:.4f}%, p90={band.p90_error:.4f}%, "
                f"n={band.evidence_count} within budget"
            ),
        )
