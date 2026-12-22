"""Constraint provider interface.

Decouples the engine from domain-specific constraint definitions.  Providers
return constraint evaluations at a given time ``t`` (and optionally a random
seed for stochastic processes).
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

__all__ = [
    "ConstraintProvider",
    "TimeSeriesProvider",
    "TimeSeriesConstraint",
]


@dataclass(frozen=True)
class TimeSeriesConstraint:
    """A single constraint that varies with time.

    Attributes:
        id: Unique identifier.
        kind: Constraint kind (inequality, equality, discrete).
        evaluator: Callable ``(params, t) -> float`` returning the raw value.
        side: +1 for ``value >= 0``, -1 for ``value <= 0``.
        target: For equality constraints.
        tolerance: For equality/discrete constraints.
        description: Human-readable description.
    """

    id: str
    kind: str  # "inequality", "equality", "discrete"
    evaluator: Callable[[Mapping[str, Any], float], float]
    side: int = 1
    target: float = 0.0
    tolerance: float = 0.0
    description: str = ""

    def margin(self, params: Mapping[str, Any], t: float) -> float:
        """Return the margin at time ``t``."""
        value = self.evaluator(params, t)
        if self.kind == "inequality":
            return float(self.side) * value
        if self.kind == "equality":
            return self.tolerance - abs(value - self.target)
        # discrete: not supported in continuous time-varying context
        raise NotImplementedError("discrete constraints not supported in time-varying engine")


@dataclass(frozen=True)
class ConstraintProvider(abc.ABC):
    """Abstract base for time-varying constraint providers.

    Subclasses must implement :meth:`constraints` which returns a sequence of
    :class:`TimeSeriesConstraint` objects.
    """

    @abc.abstractmethod
    def constraints(self) -> Sequence[TimeSeriesConstraint]:
        """Return the list of time-varying constraints."""
        ...


@dataclass(frozen=True)
class TimeSeriesProvider(ConstraintProvider):
    """A provider backed by a list of :class:`TimeSeriesConstraint` objects."""

    constraints_list: Sequence[TimeSeriesConstraint]

    def constraints(self) -> Sequence[TimeSeriesConstraint]:
        return self.constraints_list
