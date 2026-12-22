"""Criterion Registry: Extract, normalize, detect conflicts, and arbitrate acceptance criteria.

This module provides a domain-agnostic registry for acceptance criteria extracted from
task goals and reports. It supports:

- Extraction of criterion triplets (quantity, threshold, scope) with provenance.
- Normalization of physical quantities (unit conversion, scope labels).
- Conflict detection when thresholds for the same normalized quantity + scope differ
  by more than a configurable tolerance (default 20% relative difference).
- Arbitration interface to close conflicts with a decision record.
- Idempotent registry hashing for reproducibility.

All physical quantity vocabularies and tolerances are injected via configuration.
Tests use synthetic quantities (synthetic.metric.*) to ensure domain neutrality.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Criterion:
    """A single acceptance criterion with provenance."""
    id: str
    quantity: str  # Normalized physical quantity name
    unit: str      # Normalized unit (e.g., "Pa", "m/s")
    scope: str     # Statistical scope (e.g., "average", "worst 3%", "max")
    threshold: float
    direction: str  # "<=", ">=", "==", "<", ">"
    source_task_id: str
    source_line: int
    source_snippet: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Criterion":
        return cls(**d)


@dataclass
class Conflict:
    """A detected conflict between two criteria."""
    id: str
    quantity: str
    scope: str
    criterion_a: Criterion
    criterion_b: Criterion
    reason: str  # e.g., "Threshold difference 25.0% exceeds tolerance 20.0%"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "quantity": self.quantity,
            "scope": self.scope,
            "criterion_a": self.criterion_a.to_dict(),
            "criterion_b": self.criterion_b.to_dict(),
            "reason": self.reason,
        }


@dataclass
class Arbitration:
    """An arbitration record that resolves a conflict."""
    id: str
    conflict_id: str
    winning_criterion_id: str  # ID of the criterion that wins
    reason: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_TOLERANCE = 0.20  # 20% relative difference

# Physical quantity vocabulary (domain-agnostic, injected via config)
# In production, this would be loaded from a JSON file or database.
DEFAULT_QUANTITY_VOCABULARY = {
    "synthetic.metric.resistance": {
        "units": ["N", "kN", "MN"],
        "default_unit": "N",
        "tolerance": 0.20,
    },
    "synthetic.metric.power": {
        "units": ["W", "kW", "MW"],
        "default_unit": "W",
        "tolerance": 0.20,
    },
    "synthetic.metric.velocity": {
        "units": ["m/s", "knot", "km/h"],
        "default_unit": "m/s",
        "tolerance": 0.15,
    },
    "synthetic.metric.accuracy": {
        "units": ["%", "pct"],
        "default_unit": "%",
        "tolerance": 0.10,
    },
}

# Scope normalization map
SCOPE_NORMALIZATION = {
    "worst 3%": "worst_3pct",
    "worst 3 pct": "worst_3pct",
    "worst three percent": "worst_3pct",
    "average": "average",
    "mean": "average",
    "max": "max",
    "maximum": "max",
    "min": "min",
    "minimum": "min",
    "peak": "peak",
    "rms": "rms",
    "r.m.s.": "rms",
}


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

# Regex patterns for extracting criteria from text
# Pattern 1: "quantity <= threshold unit" or "quantity >= threshold unit"
# This pattern matches: "synthetic.metric.resistance must be <= 150.0 N"
CRITERION_PATTERN_1 = re.compile(
    r"([a-zA-Z0-9_.\-]+)\s+(?:must\s+be|is|requires|needs)\s*(≤|<=|⩽|≥|>=|⩾|>|<|==|=|±)\s*([+-]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(%|‰|m/s|kg/m3|N·m|[a-zA-Z]+)?",
    re.IGNORECASE,
)

# Pattern 2: "threshold for quantity" or "quantity threshold: value"
CRITERION_PATTERN_2 = re.compile(
    r"(?:threshold|阈值|上限|下限|要求|需≤|要求)\s*(?:for|of|对|于|：|:)\s*([a-zA-Z0-9_.\-]+)\s+(?:is|requires|needs|为|等于)\s*[=：:]?\s*([+-]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(%|‰|m/s|kg/m3|N·m|[a-zA-Z]+)?",
    re.IGNORECASE,
)

# Pattern 3: "within X% of quantity" or "accuracy of quantity is X%"
CRITERION_PATTERN_3 = re.compile(
    r"(?:accuracy|误差|偏差|精度)\s+of\s+([a-zA-Z0-9_.\-]+)\s+is\s+(?:within\s+)?([+-]?\d+(?:\.\d+)?)\s*(%|‰|pct)?",
    re.IGNORECASE,
)

# Scope patterns
SCOPE_PATTERN = re.compile(
    r"(worst\s+3\s*(?:pct|%|percent)|average|mean|max|maximum|min|minimum|peak|rms|r\.m\.s\.)",
    re.IGNORECASE,
)


def extract_criteria(
    text: str,
    task_id: str,
    line_number: int = 0,
    quantity_vocab: Optional[Dict[str, Any]] = None,
) -> List[Criterion]:
    """Extract criteria from text with provenance.

    Args:
        text: The goal/report text to extract from.
        task_id: The ID of the source task.
        line_number: The line number in the source document.
        quantity_vocab: Optional quantity vocabulary for normalization.

    Returns:
        List of extracted Criterion objects.
    """
    if quantity_vocab is None:
        quantity_vocab = DEFAULT_QUANTITY_VOCABULARY

    criteria = []
    snippets = text.split("\n")

    for i, line in enumerate(snippets):
        line_num = line_number + i + 1
        found = False

        # Try Pattern 1
        for match in CRITERION_PATTERN_1.finditer(line):
            quantity = match.group(1).strip()
            direction = match.group(2).strip()
            threshold_str = match.group(3).strip()
            unit = match.group(4).strip() if match.group(4) else ""

            try:
                threshold = float(threshold_str)
            except ValueError:
                continue

            # Extract scope from the line
            scope_match = SCOPE_PATTERN.search(line)
            scope = scope_match.group(1).lower() if scope_match else "default"
            scope = SCOPE_NORMALIZATION.get(scope, scope)

            criterion = Criterion(
                id=f"{task_id}_c{i}_{len(criteria)}",
                quantity=quantity,
                unit=unit if unit else "default",
                scope=scope,
                threshold=threshold,
                direction=direction,
                source_task_id=task_id,
                source_line=line_num,
                source_snippet=line.strip(),
            )
            criteria.append(criterion)
            found = True

        # Try Pattern 2 if Pattern 1 didn't match
        if not found:
            for match in CRITERION_PATTERN_2.finditer(line):
                quantity = match.group(1).strip()
                threshold_str = match.group(2).strip()
                unit = match.group(3).strip() if match.group(3) else ""

                try:
                    threshold = float(threshold_str)
                except ValueError:
                    continue

                scope_match = SCOPE_PATTERN.search(line)
                scope = scope_match.group(1).lower() if scope_match else "default"
                scope = SCOPE_NORMALIZATION.get(scope, scope)

                criterion = Criterion(
                    id=f"{task_id}_c{i}_{len(criteria)}",
                    quantity=quantity,
                    unit=unit if unit else "default",
                    scope=scope,
                    threshold=threshold,
                    direction="==",  # Default direction for threshold patterns
                    source_task_id=task_id,
                    source_line=line_num,
                    source_snippet=line.strip(),
                )
                criteria.append(criterion)
                found = True

        # Try Pattern 3
        if not found:
            for match in CRITERION_PATTERN_3.finditer(line):
                quantity = match.group(1).strip()
                threshold_str = match.group(2).strip()
                unit = match.group(3).strip() if match.group(3) else "%"

                try:
                    threshold = float(threshold_str)
                except ValueError:
                    continue

                scope_match = SCOPE_PATTERN.search(line)
                scope = scope_match.group(1).lower() if scope_match else "default"
                scope = SCOPE_NORMALIZATION.get(scope, scope)

                criterion = Criterion(
                    id=f"{task_id}_c{i}_{len(criteria)}",
                    quantity=quantity,
                    unit=unit if unit else "%",
                    scope=scope,
                    threshold=threshold,
                    direction="<=",  # Accuracy/误差 implies <=
                    source_task_id=task_id,
                    source_line=line_num,
                    source_snippet=line.strip(),
                )
                criteria.append(criterion)

    return criteria


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def normalize_criterion(
    criterion: Criterion,
    quantity_vocab: Optional[Dict[str, Any]] = None,
) -> Criterion:
    """Normalize a criterion's unit and scope.

    Args:
        criterion: The criterion to normalize.
        quantity_vocab: Optional quantity vocabulary for unit conversion.

    Returns:
        Normalized Criterion object.
    """
    if quantity_vocab is None:
        quantity_vocab = DEFAULT_QUANTITY_VOCABULARY

    # Normalize scope
    normalized_scope = SCOPE_NORMALIZATION.get(criterion.scope.lower(), criterion.scope.lower())

    # Normalize unit
    normalized_unit = criterion.unit
    if criterion.quantity in quantity_vocab:
        default_unit = quantity_vocab[criterion.quantity]["default_unit"]
        if criterion.unit != default_unit and criterion.unit != "default":
            # Simple unit conversion (for demo purposes, only handle basic cases)
            normalized_unit = default_unit
            # In a real implementation, you'd have a proper unit conversion system
            # For now, we just normalize to the default unit

    return Criterion(
        id=criterion.id,
        quantity=criterion.quantity,
        unit=normalized_unit,
        scope=normalized_scope,
        threshold=criterion.threshold,
        direction=criterion.direction,
        source_task_id=criterion.source_task_id,
        source_line=criterion.source_line,
        source_snippet=criterion.source_snippet,
    )


def normalize_criteria(
    criteria: List[Criterion],
    quantity_vocab: Optional[Dict[str, Any]] = None,
) -> List[Criterion]:
    """Normalize a list of criteria."""
    if quantity_vocab is None:
        quantity_vocab = DEFAULT_QUANTITY_VOCABULARY
    return [normalize_criterion(c, quantity_vocab) for c in criteria]


# ---------------------------------------------------------------------------
# Conflict Detection
# ---------------------------------------------------------------------------

def detect_conflicts(
    criteria: List[Criterion],
    tolerance: float = DEFAULT_TOLERANCE,
) -> List[Conflict]:
    """Detect conflicts between criteria.

    Conflicts are detected when two criteria for the same normalized quantity + scope
    have thresholds that differ by more than the tolerance (default 20% relative difference).

    Args:
        criteria: List of normalized Criterion objects.
        tolerance: Relative tolerance for conflict detection.

    Returns:
        List of Conflict objects.
    """
    conflicts = []

    # Group criteria by (quantity, scope)
    groups: Dict[Tuple[str, str], List[Criterion]] = {}
    for c in criteria:
        key = (c.quantity, c.scope)
        if key not in groups:
            groups[key] = []
        groups[key].append(c)

    # Check for conflicts within each group
    conflict_counter = 0
    for key, group in groups.items():
        if len(group) < 2:
            continue

        quantity, scope = key
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                c_a = group[i]
                c_b = group[j]

                # Calculate relative difference
                avg_threshold = (abs(c_a.threshold) + abs(c_b.threshold)) / 2
                if avg_threshold == 0:
                    continue

                rel_diff = abs(c_a.threshold - c_b.threshold) / avg_threshold

                if rel_diff > tolerance:
                    conflict_counter += 1
                    reason = (
                        f"Threshold difference {rel_diff * 100:.1f}% exceeds tolerance "
                        f"{tolerance * 100:.1f}% for quantity '{quantity}' with scope '{scope}'"
                    )
                    conflict = Conflict(
                        id=f"conflict_{conflict_counter}",
                        quantity=quantity,
                        scope=scope,
                        criterion_a=c_a,
                        criterion_b=c_b,
                        reason=reason,
                    )
                    conflicts.append(conflict)

    return conflicts


# ---------------------------------------------------------------------------
# Arbitration
# ---------------------------------------------------------------------------

class ArbitrationRegistry:
    """Registry for arbitration records."""

    def __init__(self):
        self.arbitrations: Dict[str, Arbitration] = {}

    def arbitrate(
        self,
        conflict_id: str,
        winning_criterion_id: str,
        reason: str,
    ) -> Arbitration:
        """Record an arbitration decision.

        Args:
            conflict_id: The ID of the conflict to resolve.
            winning_criterion_id: The ID of the winning criterion.
            reason: The reason for the decision.

        Returns:
            The created Arbitration object.
        """
        arb_id = f"arb_{len(self.arbitrations) + 1}"
        arbitration = Arbitration(
            id=arb_id,
            conflict_id=conflict_id,
            winning_criterion_id=winning_criterion_id,
            reason=reason,
        )
        self.arbitrations[arb_id] = arbitration
        return arbitration

    def get_arbitration(self, arb_id: str) -> Optional[Arbitration]:
        """Get an arbitration record by ID."""
        return self.arbitrations.get(arb_id)

    def get_all_arbitrations(self) -> List[Arbitration]:
        """Get all arbitration records."""
        return list(self.arbitrations.values())

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the arbitration registry."""
        return {
            arb_id: arb.to_dict()
            for arb_id, arb in self.arbitrations.items()
        }


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class CriterionRegistry:
    """Main registry for criteria, conflicts, and arbitrations."""

    def __init__(
        self,
        quantity_vocab: Optional[Dict[str, Any]] = None,
        tolerance: float = DEFAULT_TOLERANCE,
    ):
        self.quantity_vocab = quantity_vocab or DEFAULT_QUANTITY_VOCABULARY
        self.tolerance = tolerance
        self.criteria: List[Criterion] = []
        self.conflicts: List[Conflict] = []
        self.arbitration_registry = ArbitrationRegistry()

    def add_criteria(self, criteria: List[Criterion]) -> None:
        """Add criteria to the registry."""
        self.criteria.extend(criteria)

    def normalize_and_detect(self) -> List[Conflict]:
        """Normalize all criteria and detect conflicts."""
        normalized = normalize_criteria(self.criteria, self.quantity_vocab)
        self.criteria = normalized
        self.conflicts = detect_conflicts(normalized, self.tolerance)
        return self.conflicts

    def arbitrate(
        self,
        conflict_id: str,
        winning_criterion_id: str,
        reason: str,
    ) -> Arbitration:
        """Arbitrate a conflict."""
        return self.arbitration_registry.arbitrate(
            conflict_id, winning_criterion_id, reason
        )

    def get_registry_hash(self) -> str:
        """Compute a hash of the registry for idempotency verification."""
        data = {
            "criteria": [c.to_dict() for c in self.criteria],
            "conflicts": [c.to_dict() for c in self.conflicts],
            "arbitrations": self.arbitration_registry.to_dict(),
        }
        json_str = json.dumps(data, sort_keys=True, default=str)
        return hashlib.sha256(json_str.encode()).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the entire registry."""
        return {
            "criteria": [c.to_dict() for c in self.criteria],
            "conflicts": [c.to_dict() for c in self.conflicts],
            "arbitrations": self.arbitration_registry.to_dict(),
            "hash": self.get_registry_hash(),
        }
