"""Time-varying stochastic window engine.

Computes:
* Instantaneous feasible sets ``F(t)``.
* Window-open probability ``P_open(t0, τ)``.
* Waiting-time distribution ``T_wait`` (first-passage time).
* Earliest start time ``t*``.
* Suggested maximum duration ``τ_max(t)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .locator import EventLocator, RootResult
from .mc import MCStats, OUProcess, first_passage_density
from .provider import ConstraintProvider, TimeSeriesConstraint

__all__ = [
    "WindowEngine",
    "WindowResult",
    "WindowStatus",
]


class WindowStatus(str):
    FEASIBLE = "feasible"
    INFEASIBLE = "infeasible"
    PARTIAL = "partial"


@dataclass
class WindowResult:
    """Result of a window computation.

    Attributes:
        status: Feasibility status.
        intervals: List of feasible time intervals ``(t_lo, t_hi)``.
        p_open: Window-open probability (MC estimate).
        t_wait: Earliest start time (or None if infeasible).
        tau_max: Suggested maximum duration.
        mc_stats: Monte-Carlo statistics.
    """

    status: WindowStatus
    intervals: List[Tuple[float, float]] = field(default_factory=list)
    p_open: float = 0.0
    t_wait: Optional[float] = None
    tau_max: Optional[float] = None
    mc_stats: Optional[MCStats] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "intervals": [(lo, hi) for lo, hi in self.intervals],
            "p_open": self.p_open,
            "t_wait": self.t_wait,
            "tau_max": self.tau_max,
            "mc_stats": self.mc_stats.to_dict() if self.mc_stats else None,
        }


class WindowEngine:
    """Time-varying stochastic window engine.

    Attributes:
        provider: Constraint provider.
        locator: Event locator for zero-crossings.
        n_mc: Number of MC samples for probability estimation.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        provider: ConstraintProvider,
        locator: Optional[EventLocator] = None,
        n_mc: int = 10000,
        seed: int = 42,
    ):
        self.provider = provider
        self.locator = locator or EventLocator()
        self.n_mc = n_mc
        self.seed = seed

    def compute_window(
        self,
        params: Mapping[str, Any],
        t_start: float = 0.0,
        t_end: float = 10.0,
        step: float = 0.01,
    ) -> WindowResult:
        """Compute the feasible window for given parameters.

        Parameters:
            params: Decision parameters (e.g., speed, heading).
            t_start, t_end: Time window boundaries.
            step: Time step for scanning.

        Returns:
            :class:`WindowResult` with feasible intervals and statistics.
        """
        constraints = self.provider.constraints()

        # Define the combined margin function
        def combined_margin(t: float) -> float:
            min_margin = float("inf")
            for c in constraints:
                m = c.margin(params, t)
                if m < min_margin:
                    min_margin = m
            return min_margin

        # Find zero-crossing events
        events = self.locator.find_events(combined_margin, t_start, t_end)

        # Determine feasible intervals
        intervals = []
        if events:
            # Check midpoints between events
            check_points = [t_start] + list(events) + [t_end]
            for i in range(len(check_points) - 1):
                t_mid = (check_points[i] + check_points[i + 1]) / 2.0
                if combined_margin(t_mid) >= 0:
                    intervals.append((check_points[i], check_points[i + 1]))
        else:
            # No events; check if always feasible
            if combined_margin(t_start) >= 0:
                intervals = [(t_start, t_end)]

        # Determine status
        if not intervals:
            status = WindowStatus.INFEASIBLE
        elif len(intervals) == 1 and intervals[0][0] == t_start and intervals[0][1] == t_end:
            status = WindowStatus.FEASIBLE
        else:
            status = WindowStatus.PARTIAL

        # Compute P_open via MC
        p_open = self._compute_p_open(params, t_start, t_end)

        # Compute waiting time
        t_wait = self._compute_t_wait(params, t_start, t_end)

        # Compute tau_max
        tau_max = self._compute_tau_max(intervals)

        return WindowResult(
            status=status,
            intervals=intervals,
            p_open=p_open,
            t_wait=t_wait,
            tau_max=tau_max,
        )

    def _compute_p_open(
        self,
        params: Mapping[str, Any],
        t_start: float,
        t_end: float,
    ) -> float:
        """Estimate P_open via Monte Carlo sampling of time."""
        # For deterministic time-varying constraints, P_open is the fraction of time
        # the window is open. We sample uniformly in [t_start, t_end].
        rng = np.random.default_rng(self.seed)
        t_samples = rng.uniform(t_start, t_end, self.n_mc)

        constraints = self.provider.constraints()
        feasible_count = 0
        for t in t_samples:
            min_margin = float("inf")
            for c in constraints:
                m = c.margin(params, t)
                if m < min_margin:
                    min_margin = m
            if min_margin >= 0:
                feasible_count += 1

        return feasible_count / self.n_mc

    def _compute_t_wait(
        self,
        params: Mapping[str, Any],
        t_start: float,
        t_end: float,
    ) -> Optional[float]:
        """Compute earliest start time."""
        # Find the first feasible interval
        constraints = self.provider.constraints()

        def combined_margin(t: float) -> float:
            min_margin = float("inf")
            for c in constraints:
                m = c.margin(params, t)
                if m < min_margin:
                    min_margin = m
            return min_margin

        # Scan from t_start
        t = t_start
        while t < t_end:
            if combined_margin(t) >= 0:
                return t
            t += 0.01  # Step size for scanning
        return None

    def _compute_tau_max(self, intervals: List[Tuple[float, float]]) -> Optional[float]:
        """Compute suggested maximum duration."""
        if not intervals:
            return None
        # Return the longest feasible interval
        return max(hi - lo for lo, hi in intervals)
