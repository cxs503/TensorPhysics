"""Solver applicability domain mapping.

Produces JSON maps of solver applicability domains in dimensionless parameter
space (Re / Ma / Kn / Fr) for LBM, FEM, and DEM solvers.

The mapping pipeline:

1. **Load solver capability configurations** from JSON (one per dimensionless
   parameter per solver).
2. **Probe each capability** using the applicability envelope machinery
   (geometric gradient scan + adaptive bisection).
3. **Assemble a solver map** containing:
   - Detected boundaries for each dimensionless parameter
   - Confidence scores
   - Validation case counts
   - Fail-closed extrapolation warnings
4. **Serialize to JSON** with a reproducible suite digest.

The output is a single JSON document per solver containing the applicability
domain map.  The map can be consumed by the offline gate for fail-closed
extrapolation warnings.

Usage::

    from tensorphysics.applicability.solver_map import (
        build_solver_map, SolverMap,
    )

    # Build LBM map
    lbm_map = build_solver_map("lbm", config_path=".../solver_capabilities.v1.json")
    lbm_map.to_json("lbm_applicability_map.json")

    # Check if a point is in domain
    verdict = lbm_map.classify({"Re": 500.0, "Ma": 0.1, "Kn": 0.001})
    if verdict.domain_status is DomainStatus.OUT:
        print(f"WARNING: Point out of domain for LBM: {verdict}")
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

from .capability import CapabilityRegistry
from .envelope import ApplicabilityEnvelope, DomainStatus, OUT_OF_DOMAIN, Verdict
from .probe import EnvelopeSuite, probe_registry

__all__ = [
    "SolverMap",
    "SolverMapEntry",
    "SolverMapBoundary",
    "build_solver_map",
    "build_all_solver_maps",
    "SOLVER_AXES",
    "SOLVER_METRICS",
]

#: Mapping from solver name to its dimensionless parameter axes (capitalized).
SOLVER_AXES: dict[str, list[str]] = {
    "lbm": ["Re", "Ma", "Kn"],
    "fem": ["Re", "Ma", "Fr"],
    "dem": ["Re", "Fr", "Kn"],
}

#: Mapping from solver name to capability ID suffix (lowercase, matching config).
_SOLVER_CAP_SUFFIX: dict[str, str] = {
    "lbm": "reynolds",
    "fem": "reynolds",
    "dem": "reynolds",
}

# Map from axis name to capability suffix
_AXIS_TO_SUFFIX: dict[str, str] = {
    "Re": "reynolds",
    "Ma": "mach",
    "Kn": "knudsen",
    "Fr": "froude",
}

#: Mapping from solver name to metric function targets.
SOLVER_METRICS: dict[str, dict[str, str]] = {
    "lbm": {
        "Re": "tensorphysics.applicability.solver_metrics:lbm_reynolds_error",
        "Ma": "tensorphysics.applicability.solver_metrics:lbm_mach_error",
        "Kn": "tensorphysics.applicability.solver_metrics:lbm_knudsen_error",
    },
    "fem": {
        "Re": "tensorphysics.applicability.solver_metrics:fem_reynolds_error",
        "Ma": "tensorphysics.applicability.solver_metrics:fem_mach_error",
        "Fr": "tensorphysics.applicability.solver_metrics:fem_froude_error",
    },
    "dem": {
        "Re": "tensorphysics.applicability.solver_metrics:dem_reynolds_error",
        "Fr": "tensorphysics.applicability.solver_metrics:dem_froude_error",
        "Kn": "tensorphysics.applicability.solver_metrics:dem_knudsen_error",
    },
}


@dataclass(frozen=True)
class SolverMapBoundary:
    """A detected boundary for one dimensionless parameter."""
    parameter: str          # e.g. "Re", "Ma", "Kn", "Fr"
    low: float | None       # lower boundary value (None if open)
    high: float | None      # upper boundary value (None if open)
    low_open: bool = False
    high_open: bool = False
    confidence: float = 0.0
    source: str = "probe"
    iterations: int = 0
    converged: bool = False
    validation_cases: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter": self.parameter,
            "low": self.low,
            "high": self.high,
            "low_open": self.low_open,
            "high_open": self.high_open,
            "confidence": self.confidence,
            "source": self.source,
            "iterations": self.iterations,
            "converged": self.converged,
            "validation_cases": self.validation_cases,
        }


@dataclass(frozen=True)
class SolverMapEntry:
    """Applicability domain for one solver axis."""
    solver: str
    axes: list[str]
    boundaries: dict[str, SolverMapBoundary]
    envelope: ApplicabilityEnvelope | None = None
    nominal: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def classify(self, point: dict[str, float],
                 spec: Any = None) -> Verdict:
        """Classify a point in the solver's applicability domain.

        Returns a Verdict with domain_status in {IN, OUT, UNKNOWN}.
        Points outside the detected boundaries get OUT status, which
        triggers fail-closed grading (OUT_OF_DOMAIN via the grade property).
        """
        # Check each axis
        for axis_name in self.axes:
            if axis_name not in point:
                continue
            value = float(point[axis_name])
            boundary = self.boundaries.get(axis_name)
            if boundary is None:
                continue
            # Check if value is within the detected interval
            if boundary.low is not None and boundary.high is not None:
                if value < boundary.low:
                    if boundary.low_open:
                        continue
                    return Verdict(
                        capability_id=f"{self.solver}-{axis_name}",
                        point=point,
                        domain_status=DomainStatus.OUT,
                        reasons=(f"{axis_name}={value} below lower boundary {boundary.low}",),
                    )
                if value > boundary.high:
                    if boundary.high_open:
                        continue
                    return Verdict(
                        capability_id=f"{self.solver}-{axis_name}",
                        point=point,
                        domain_status=DomainStatus.OUT,
                        reasons=(f"{axis_name}={value} above upper boundary {boundary.high}",),
                    )
            elif boundary.low is not None:
                if value < boundary.low:
                    return Verdict(
                        capability_id=f"{self.solver}-{axis_name}",
                        point=point,
                        domain_status=DomainStatus.OUT,
                        reasons=(f"{axis_name}={value} below lower boundary {boundary.low}",),
                    )
            elif boundary.high is not None:
                if value > boundary.high:
                    return Verdict(
                        capability_id=f"{self.solver}-{axis_name}",
                        point=point,
                        domain_status=DomainStatus.OUT,
                        reasons=(f"{axis_name}={value} above upper boundary {boundary.high}",),
                    )
        return Verdict(
            capability_id=self.solver,
            point=point,
            domain_status=DomainStatus.IN,
            reasons=(),
        )

    @property
    def effective_grade(self) -> str:
        """The effective grade for this entry (OUT_OF_DOMAIN if any boundary is OUT)."""
        for boundary in self.boundaries.values():
            if boundary.low is None and boundary.high is None:
                return OUT_OF_DOMAIN
        return "REAL"

    def to_dict(self) -> dict[str, Any]:
        return {
            "solver": self.solver,
            "axes": self.axes,
            "boundaries": {k: v.to_dict() for k, v in self.boundaries.items()},
            "nominal": self.nominal,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class SolverMap:
    """Complete applicability domain map for one solver."""
    solver: str
    entries: dict[str, SolverMapEntry]  # key: axis name
    generated_utc: str
    suite_digest: str
    config_digest: str = ""
    rel_tol: float = 1e-3

    def classify(self, point: dict[str, float]) -> Verdict:
        """Classify a point against all solver axes.

        Returns OUT if ANY axis is out of domain (fail-closed).
        """
        for axis_name, entry in self.entries.items():
            if axis_name in point:
                verdict = entry.classify(point)
                if verdict.domain_status is not DomainStatus.IN:
                    return verdict
        return Verdict(
            capability_id=self.solver,
            point=point,
            domain_status=DomainStatus.IN,
            reasons=(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "tensorphysics.applicability.solver_map.v1",
            "solver": self.solver,
            "generated_utc": self.generated_utc,
            "suite_digest": self.suite_digest,
            "config_digest": self.config_digest,
            "rel_tol": self.rel_tol,
            "entries": {k: v.to_dict() for k, v in self.entries.items()},
        }

    def to_json(self, path: str | None = None) -> str:
        """Serialize to JSON string; optionally write to file."""
        text = json.dumps(self.to_dict(), indent=2, default=str)
        if path:
            import pathlib
            pathlib.Path(path).write_text(text, encoding="utf-8")
        return text

    @staticmethod
    def from_dict(data: dict[str, Any]) -> SolverMap:
        """Deserialize from dict."""
        entries = {}
        for axis_name, entry_data in data["entries"].items():
            boundaries = {}
            for param, bdata in entry_data["boundaries"].items():
                boundaries[param] = SolverMapBoundary(
                    parameter=bdata["parameter"],
                    low=bdata["low"],
                    high=bdata["high"],
                    low_open=bdata.get("low_open", False),
                    high_open=bdata.get("high_open", False),
                    confidence=bdata.get("confidence", 0.0),
                    source=bdata.get("source", "probe"),
                    iterations=bdata.get("iterations", 0),
                    converged=bdata.get("converged", False),
                    validation_cases=bdata.get("validation_cases", 0),
                )
            entries[axis_name] = SolverMapEntry(
                solver=data["solver"],
                axes=entry_data["axes"],
                boundaries=boundaries,
                nominal=entry_data.get("nominal", {}),
                notes=entry_data.get("notes", []),
            )
        return SolverMap(
            solver=data["solver"],
            entries=entries,
            generated_utc=data["generated_utc"],
            suite_digest=data["suite_digest"],
            config_digest=data.get("config_digest", ""),
            rel_tol=data.get("rel_tol", 1e-3),
        )


def _build_entry_from_report(
    axis_name: str,
    report: Any,
    spec: Any,
    *,
    validation_cases: int = 0,
) -> SolverMapEntry:
    """Build a SolverMapEntry from a probe report for one axis."""
    envelope = report.envelope
    axis_env = envelope.axes.get(axis_name)
    if axis_env is None:
        return SolverMapEntry(
            solver="",
            axes=[axis_name],
            boundaries={},
            nominal={},
            notes=[f"No axis envelope for {axis_name}"],
        )

    boundaries: dict[str, SolverMapBoundary] = {}
    notes: list[str] = list(axis_env.notes)

    for boundary in axis_env.boundaries:
        param = axis_name
        boundaries[param] = SolverMapBoundary(
            parameter=param,
            low=boundary.value if boundary.side == "low" else None,
            high=boundary.value if boundary.side == "high" else None,
            low_open=boundary.side == "low",
            high_open=boundary.side == "high",
            confidence=boundary.confidence,
            source=boundary.source,
            iterations=boundary.iterations,
            converged=boundary.converged,
            validation_cases=validation_cases,
        )

    # If no boundaries detected, use the full span
    if not boundaries:
        if axis_env.samples_in > 0:
            # All samples in: use interval endpoints
            for interval in axis_env.intervals:
                boundaries[axis_name] = SolverMapBoundary(
                    parameter=axis_name,
                    low=interval.low,
                    high=interval.high,
                    low_open=interval.low_open,
                    high_open=interval.high_open,
                    confidence=axis_env.confidence,
                    source="interval",
                    validation_cases=axis_env.samples_in,
                )
        else:
            # No samples in: empty domain
            boundaries[axis_name] = SolverMapBoundary(
                parameter=axis_name,
                low=None,
                high=None,
                confidence=0.0,
                source="empty",
                validation_cases=0,
            )

    nominal = spec.nominal_point() if hasattr(spec, 'nominal_point') else {}

    return SolverMapEntry(
        solver="",  # filled in by caller
        axes=[axis_name],
        boundaries=boundaries,
        envelope=envelope,
        nominal=nominal,
        notes=notes,
    )


def build_solver_map(
    solver: str,
    config_path: str | None = None,
    rel_tol: float = 1e-3,
    seed: int = 42,
) -> SolverMap:
    """Build a complete applicability domain map for one solver.

    Args:
        solver: Solver name ("lbm", "fem", or "dem").
        config_path: Path to solver capabilities JSON config.
        rel_tol: Relative tolerance for boundary refinement.
        seed: Random seed for reproducibility.

    Returns:
        SolverMap with detected boundaries for all dimensionless parameters.
    """
    import numpy as np
    np.random.seed(seed)

    if config_path is None:
        import importlib.resources
        pkg = importlib.resources.files("tensorphysics.applicability.configs")
        config_path = str(pkg / "solver_capabilities.v1.json")

    registry = CapabilityRegistry.from_config_file(config_path)

    # Probe all capabilities
    suite = probe_registry(registry, rel_tol=rel_tol)

    # Build entries for each axis
    entries: dict[str, SolverMapEntry] = {}
    for axis_name in SOLVER_AXES.get(solver, []):
        # Map axis name to capability ID suffix (lowercase)
        suffix = _AXIS_TO_SUFFIX.get(axis_name)
        if suffix is None:
            continue
        cap_id = f"{solver}-{suffix}-applicability"
        if cap_id not in suite.reports:
            continue
        report = suite.reports[cap_id]
        spec = registry.get(cap_id)
        entry = _build_entry_from_report(axis_name, report, spec)
        # Set the solver name
        entry = SolverMapEntry(
            solver=solver,
            axes=[axis_name],
            boundaries=entry.boundaries,
            envelope=entry.envelope,
            nominal=entry.nominal,
            notes=entry.notes,
        )
        entries[axis_name] = entry

    # Compute suite digest
    material = {k: v.to_dict() for k, v in entries.items()}
    blob = json.dumps(material, sort_keys=True, default=str).encode("utf-8")
    digest = hashlib.sha256(blob).hexdigest()[:16]

    now = datetime.now(timezone.utc).isoformat()

    return SolverMap(
        solver=solver,
        entries=entries,
        generated_utc=now,
        suite_digest=digest,
        config_digest="",
        rel_tol=rel_tol,
    )


def build_all_solver_maps(
    config_path: str | None = None,
    rel_tol: float = 1e-3,
    seed: int = 42,
) -> dict[str, SolverMap]:
    """Build applicability domain maps for all solvers.

    Returns:
        Dict mapping solver name to SolverMap.
    """
    maps: dict[str, SolverMap] = {}
    for solver in SOLVER_AXES:
        maps[solver] = build_solver_map(solver, config_path, rel_tol, seed)
    return maps


def _digest_map(map_data: dict[str, Any]) -> str:
    """Compute SHA256 digest of a solver map (excluding volatile fields)."""
    volatile = {"generated_utc"}
    material = {k: v for k, v in map_data.items() if k not in volatile}
    blob = json.dumps(material, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()
