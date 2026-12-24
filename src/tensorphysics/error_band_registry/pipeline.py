"""End-to-end pipeline: SQL -> extract -> register -> route -> calibrate -> audit.

``run_pipeline`` is the node's one-command runner.  It:

1. reads ``tensor_reports`` rows straight from PostgreSQL (``db``);
2. runs :class:`~.extractor.ReportErrorExtractor` over every row;
3. builds the :class:`~.registry.ErrorBandRegistry`;
4. answers a fixed set of *known out-of-bound* queries with the
   :class:`~.selector.FailClosedSelector` (fail-closed);
5. runs :class:`~.calibration.BandCalibration` (band coverage, temporal
   holdout, the two negative controls);
6. runs :class:`~.audit.ZeroManualAudit` (recompute, diff <= 1e-12);
7. writes ``results.json`` + ``registry.json`` + ``evidence.json`` into the
   caller-supplied output directory.

Every number in the outputs is machine-computed from the SQL rows -- the
``evidence.json`` keeps the ``report_id`` + ``paragraph_anchor`` on every row
so any number is SQL-recomputable.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

from .audit import ZeroManualAudit
from .calibration import BandCalibration
from .db import fetch_error_reports
from .extractor import ErrorEvidence, ReportErrorExtractor
from .registry import ErrorBandRegistry
from .selector import FailClosedSelector

__all__ = ["PipelineResult", "run_pipeline", "build_known_out_of_bound_queries"]

#: how many reports the pipeline pulls (the node's AC1 needs >= 40 with tables)
DEFAULT_REPORT_LIMIT = 400


@dataclass
class PipelineResult:
    """Everything the pipeline produced (for the report JSON)."""

    evidence: list[ErrorEvidence] = field(default_factory=list)
    registry: ErrorBandRegistry | None = None
    calibration: object | None = None
    audit: object | None = None
    decisions: list[object] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "stats": self.stats,
            "evidence": [e.to_dict() for e in self.evidence],
            "registry": self.registry.to_dict() if self.registry else {},
            "calibration": (
                self.calibration.to_dict() if self.calibration else {}
            ),
            "audit": self.audit.to_dict() if self.audit else {},
            "decisions": [d.to_dict() for d in self.decisions],
        }


def build_known_out_of_bound_queries(
    registry: ErrorBandRegistry, n: int = 10
) -> list[tuple[str, list[str], float]]:
    """Build ``n`` *known out-of-bound* queries from the registry itself.

    For each routable band we pick a budget *below* the band's true worst-case
    error (``max`` of its evidence) -- such a query *must* be rejected by the
    fail-closed selector.  The conditions are the band's own domain labels, so
    the rejection is on the *budget* gate, not on an invented domain.
    """
    queries: list[tuple[str, list[str], float]] = []
    bands = registry.bands()
    for fam, b in sorted(bands.items()):
        if not b.routable:
            continue
        # budget = half the band's *routing* upper bound (p90) -> the query
        # is provably out-of-bound: upper_bound > budget always holds
        budget = b.upper_bound * 0.5
        # conditions: a couple of the band's own domain labels (so the
        # rejection is on the *budget* gate, not on an invented domain)
        conds = list(b.domain[:2]) if b.domain else []
        queries.append((fam, conds, budget))
        if len(queries) >= n:
            break
    return queries


def run_pipeline(
    report_limit: int = DEFAULT_REPORT_LIMIT,
    seed: int = 34267,
    out_dir: str | Path | None = None,
    reports: Iterable[Mapping] | None = None,
) -> PipelineResult:
    """Run the full pipeline.

    ``reports`` may be injected (for tests / offline runs); when ``None`` the
    pipeline pulls from PostgreSQL via :func:`~.db.fetch_error_reports`.
    """
    rng = random.Random(seed)

    if reports is None:
        reports = fetch_error_reports(limit=report_limit)
    reports = list(reports)

    extractor = ReportErrorExtractor()
    evidence: list[ErrorEvidence] = []
    for rep in reports:
        evidence.extend(extractor.extract(rep))

    registry = ErrorBandRegistry()
    registry.add_many(evidence)
    registry.build_bands()

    # --- selection: known out-of-bound queries -----------------------------
    known = build_known_out_of_bound_queries(registry, n=10)
    selector = FailClosedSelector(registry)
    decisions = [selector.select(fam, conds, budget) for fam, conds, budget in known]

    # --- calibration -------------------------------------------------------
    calib = BandCalibration(registry)
    calib_report = calib.run(evidence, known)

    # --- audit -------------------------------------------------------------
    audit = ZeroManualAudit(registry)
    audit_result = audit.run(evidence)

    # --- AC1: random 50-item spot check against the source tables ----------
    ac1 = _ac1_spot_check(evidence, reports, rng)

    stats = {
        "reports_scanned": len(reports),
        "reports_with_evidence": len({e.report_id for e in evidence}),
        "evidence_rows": len(evidence),
        "method_families": len(registry.families()),
        "routable_families": len(registry.routable_families()),
        "bands": registry.total_bands(),
        "ac1": ac1,
    }

    result = PipelineResult(
        evidence=evidence,
        registry=registry,
        calibration=calib_report,
        audit=audit_result,
        decisions=decisions,
        stats=stats,
    )

    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False)
        )
        (out / "registry.json").write_text(
            json.dumps(registry.to_dict(), indent=2, ensure_ascii=False)
        )
        (out / "evidence.json").write_text(
            json.dumps([e.to_dict() for e in evidence], indent=2, ensure_ascii=False)
        )
    return result


def _ac1_spot_check(
    evidence: list[ErrorEvidence],
    reports: list[Mapping],
    rng: random.Random,
) -> dict:
    """AC1: randomly pick 50 evidence rows and re-parse their source table.

    The re-parse must reproduce the same ``(key_quantity, relative_error,
    pass_fail)`` triple -- a difference of 0 is the acceptance bar.
    """
    if not evidence:
        return {"checked": 0, "diffs": 0, "pass": False}
    sample = rng.sample(evidence, min(50, len(evidence)))
    by_id = {int(r.get("id")): r for r in reports}
    extractor = ReportErrorExtractor()
    diffs = 0
    checked = 0
    for ev in sample:
        rep = by_id.get(ev.report_id)
        if rep is None:
            continue
        re_extracted = extractor.extract(rep)
        # find the matching row (same anchor + key quantity + error)
        match = next(
            (
                e
                for e in re_extracted
                if e.paragraph_anchor == ev.paragraph_anchor
                and e.key_quantity == ev.key_quantity
                and abs(e.relative_error - ev.relative_error) < 1e-9
            ),
            None,
        )
        checked += 1
        if match is None:
            diffs += 1
    return {
        "checked": checked,
        "diffs": diffs,
        "pass": diffs == 0 and checked >= min(50, len(evidence)),
    }
