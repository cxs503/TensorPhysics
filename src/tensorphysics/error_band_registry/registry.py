"""Error-band registry: method family x applicable domain x error band.

The registry turns :class:`~.extractor.ErrorEvidence` rows into a routable
decision surface.  For every *method family* it computes:

* ``domain`` -- the *applicable domain*: the set of work-condition labels the
  family's evidence actually carries (data-carried, never hard-coded).  A
  query whose conditions are not all inside this set is out of scope.
* ``median_error`` -- the median of the observed relative errors (percent);
* ``p90_error``    -- the 90th percentile (``statistics``-based, no numpy);
* ``upper_bound``  -- the *routing* bound: ``p90`` when ``n >= 3``, else the
  raw max (a ``n < 3`` band is *registered but not routable* -- it never
  admits a query, per the node's fail-closed rule);
* ``evidence_count`` and the ``report_ids`` that back the band (SQL-recomputable).

Routing rule (fail-closed): a band with ``n < 3`` is ``routable=False`` and the
selector must reject every query against it with ``INSUFFICIENT_EVIDENCE``.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Iterable, Mapping

from .extractor import ErrorEvidence

__all__ = [
    "MIN_EVIDENCE_FOR_ROUTING",
    "ErrorBand",
    "ErrorBandRegistry",
    "RegistryError",
]

#: a band needs at least this many independent evidence rows to route a query
MIN_EVIDENCE_FOR_ROUTING = 3


@dataclass(frozen=True)
class ErrorBand:
    """One method-family error band + its applicable domain."""

    method_family: str
    domain: tuple[str, ...]
    median_error: float
    p90_error: float
    upper_bound: float
    evidence_count: int
    routable: bool
    report_ids: tuple[int, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "domain": list(self.domain),
            "median_error": self.median_error,
            "p90_error": self.p90_error,
            "upper_bound": self.upper_bound,
            "evidence_count": self.evidence_count,
            "routable": self.routable,
            "report_ids": list(self.report_ids),
        }


class RegistryError(Exception):
    """Raised on malformed registry operations."""


class ErrorBandRegistry:
    """Build and query error bands from a stream of evidence."""

    def __init__(self) -> None:
        # method_family -> list[ErrorEvidence]
        self._evidence: dict[str, list[ErrorEvidence]] = {}
        self._bands: dict[str, ErrorBand] = {}

    # -- build --------------------------------------------------------------

    def add_evidence(self, ev: ErrorEvidence) -> None:
        """Register one evidence row (idempotent on (report_id, anchor, row))."""
        if ev.relative_error is None:
            return
        bucket = self._evidence.setdefault(ev.method_family, [])
        # de-dup: same report + same anchor + same key quantity + same error
        dup = any(
            e.report_id == ev.report_id
            and e.paragraph_anchor == ev.paragraph_anchor
            and e.key_quantity == ev.key_quantity
            and abs(e.relative_error - ev.relative_error) < 1e-12
            for e in bucket
        )
        if not dup:
            bucket.append(ev)

    def add_many(self, evs: Iterable[ErrorEvidence]) -> int:
        """Register a batch; returns the number of rows actually stored."""
        before = self.total_evidence()
        for ev in evs:
            self.add_evidence(ev)
        return self.total_evidence() - before

    def build_bands(self) -> dict[str, ErrorBand]:
        """(Re)compute all error bands from the stored evidence."""
        bands: dict[str, ErrorBand] = {}
        for fam, rows in self._evidence.items():
            if not rows:
                continue
            errs = sorted(e.relative_error for e in rows)
            n = len(errs)
            median = statistics.median(errs)
            p90 = _percentile(errs, 90)
            upper = p90 if n >= MIN_EVIDENCE_FOR_ROUTING else max(errs)
            # "unknown" is a catch-all for unclassified reports: it is
            # *registered* (evidence preserved) but never *routes* a query
            routable = n >= MIN_EVIDENCE_FOR_ROUTING and fam != "unknown"
            report_ids = tuple(sorted({e.report_id for e in rows}))
            # applicable domain = union of all data-carried condition labels
            domain = tuple(
                dict.fromkeys(
                    c
                    for e in rows
                    for c in (e.work_conditions or ())
                )
            )
            bands[fam] = ErrorBand(
                method_family=fam,
                domain=domain,
                median_error=median,
                p90_error=p90,
                upper_bound=upper,
                evidence_count=n,
                routable=routable,
                report_ids=report_ids,
            )
        self._bands = bands
        return bands

    # -- query --------------------------------------------------------------

    def bands(self) -> dict[str, ErrorBand]:
        """Return the current bands (builds them if not yet built)."""
        if not self._bands:
            self.build_bands()
        return self._bands

    def band(self, method_family: str) -> ErrorBand | None:
        return self.bands().get(method_family)

    def families(self) -> list[str]:
        """Method families with at least one band."""
        return sorted(self.bands())

    def routable_families(self) -> list[str]:
        """Families that have a routable band (n >= 3)."""
        return sorted(fam for fam, b in self.bands().items() if b.routable)

    def total_evidence(self) -> int:
        return sum(len(v) for v in self._evidence.values())

    def total_bands(self) -> int:
        return len(self.bands())

    def to_dict(self) -> dict:
        """Serialise the whole registry (for the audit / report JSON)."""
        return {
            "families": self.families(),
            "routable_families": self.routable_families(),
            "total_evidence": self.total_evidence(),
            "total_bands": self.total_bands(),
            "bands": {
                fam: b.to_dict()
                for fam, b in sorted(self.bands().items())
            },
        }


def _percentile(sorted_values: list[float], p: float) -> float:
    """Linear-interpolated percentile (``statistics``-only, no numpy)."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = k - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac
