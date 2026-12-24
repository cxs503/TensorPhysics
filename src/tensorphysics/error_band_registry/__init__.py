"""Error-band registry + fail-closed selection engine (node arb_m33870_err_band).

Turns the error evidence buried in ``tensor_reports`` markdown into a routable
decision surface: *"which method family can be trusted to within X% under
which work conditions?"*

Public surface::

    from tensorphysics.error_band_registry import (
        ErrorEvidence, ReportErrorExtractor,
        ErrorBandRegistry, FailClosedSelector, SelectionDecision,
        BandCalibration, ZeroManualAudit,
        run_pipeline,
    )

    extractor = ReportErrorExtractor()
    evidence = extractor.extract(report_row)          # one report -> rows
    registry = ErrorBandRegistry()
    registry.add_many(evidence); registry.build_bands()
    decision = FailClosedSelector(registry).select("BEM", ["2D"], budget=1.0)

The pipeline (``run_pipeline``) is the SQL-sourced end-to-end runner: it reads
``tensor_reports`` directly, extracts, registers, routes, calibrates, runs the
two negative controls and the zero-manual-transcription audit, and writes a
``results.json`` whose every number is machine-computed.
"""
from __future__ import annotations

from .audit import AUDIT_EPS, AuditResult, ZeroManualAudit
from .calibration import (
    COVERAGE_TARGET,
    HOLDOUT_FRACTION,
    BandCalibration,
    CalibrationReport,
)
from .extractor import (
    ErrorEvidence,
    ReportErrorExtractor,
    default_method_lexicon,
    parse_error_value,
    parse_markdown_tables,
)
from .registry import (
    MIN_EVIDENCE_FOR_ROUTING,
    ErrorBand,
    ErrorBandRegistry,
    RegistryError,
)
from .selector import (
    REASON_BAND_EXCEEDS_BUDGET,
    REASON_DOMAIN_OUT_OF_SCOPE,
    REASON_INSUFFICIENT_EVIDENCE,
    REASON_NO_BAND,
    FailClosedSelector,
    SelectionDecision,
)

__all__ = [
    "AUDIT_EPS",
    "AuditResult",
    "BandCalibration",
    "COVERAGE_TARGET",
    "CalibrationReport",
    "ErrorBand",
    "ErrorBandRegistry",
    "ErrorEvidence",
    "FailClosedSelector",
    "HOLDOUT_FRACTION",
    "MIN_EVIDENCE_FOR_ROUTING",
    "REASON_BAND_EXCEEDS_BUDGET",
    "REASON_DOMAIN_OUT_OF_SCOPE",
    "REASON_INSUFFICIENT_EVIDENCE",
    "REASON_NO_BAND",
    "RegistryError",
    "ReportErrorExtractor",
    "SelectionDecision",
    "ZeroManualAudit",
    "default_method_lexicon",
    "parse_error_value",
    "parse_markdown_tables",
]
