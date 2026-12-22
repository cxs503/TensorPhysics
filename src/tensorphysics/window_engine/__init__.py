"""Time-varying stochastic constraint job window engine.

Extends the static envelope engine to handle constraints that vary with time
and/or are stochastic.  Provides:

* :class:`~tensorphysics.window_engine.provider.ConstraintProvider` --
  decoupled interface for time-varying / stochastic constraints.
* :class:`~tensorphysics.window_engine.locator.EventLocator` --
  zero-crossing event localisation via Brent root-finding.
* :class:`~tensorphysics.window_engine.engine.WindowEngine` --
  computes instantaneous feasible sets, window-open probability,
  waiting-time distributions, and earliest-start times.
* :mod:`~tensorphysics.window_engine.analytic` --
  closed-form anchors for linear time-varying constraints.
* :mod:`~tensorphysics.window_engine.mc` --
  Monte-Carlo engine for AR(1)/OU processes and first-passage densities.

Zero domain semantics: all parameters, coefficients, and time-series arrive
through configuration; the engine knows nothing about ice, tides, or pumps.
"""

from __future__ import annotations

from .engine import WindowEngine, WindowResult, WindowStatus
from .locator import EventLocator, RootResult
from .mc import MCStats, OUProcess, first_passage_density, inverse_gaussian_cdf
from .provider import ConstraintProvider, TimeSeriesConstraint, TimeSeriesProvider
from .analytic import linear_window_duration

__all__ = [
    "ConstraintProvider",
    "EventLocator",
    "MCStats",
    "OUProcess",
    "RootResult",
    "TimeSeriesConstraint",
    "TimeSeriesProvider",
    "WindowEngine",
    "WindowResult",
    "WindowStatus",
    "first_passage_density",
    "inverse_gaussian_cdf",
    "linear_window_duration",
]
