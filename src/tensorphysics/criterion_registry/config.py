"""Configuration for the Criterion Registry.

This module provides domain-agnostic configuration for physical quantity vocabularies
and tolerances. All physical quantity terms are injected here, not hardcoded in the
core logic.
"""

from typing import Any, Dict

# Default tolerance for conflict detection (20% relative difference)
DEFAULT_TOLERANCE = 0.20

# Physical quantity vocabulary
# Each entry maps a quantity name to its supported units, default unit, and tolerance.
DEFAULT_QUANTITY_VOCABULARY: Dict[str, Dict[str, Any]] = {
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
    "synthetic.metric.displacement": {
        "units": ["m3", "L", "gal"],
        "default_unit": "m3",
        "tolerance": 0.20,
    },
    "synthetic.metric.pressure": {
        "units": ["Pa", "kPa", "MPa", "bar"],
        "default_unit": "Pa",
        "tolerance": 0.20,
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
