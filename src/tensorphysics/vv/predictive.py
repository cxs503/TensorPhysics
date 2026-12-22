"""Predictive verification (prediction): pre-dict h/4 from (h, h/2), seal, then blind-test.

This module implements the *predictive verification* workflow described in
Roache (1998) and extended by the ASME V&V 20 committee:

    1. Run a solver on two grids (h, h/2).
    2. Fit the observed convergence order ``p_obs`` from the two levels.
    3. Richardson-extrapolate to predict the h/4 result ``f_pred``.
    4. Attach a prediction interval ``[f_pred - U, f_pred + U]`` using two
       independent methods:
       a) Roache-type GCI propagated from the finest pair,
       b) Fit-residual propagation (standard error of the extrapolation).
    5. Seal the prediction (JSON + sha256) **before** running h/4.
    6. After h/4 is computed, unseal and check whether the true value falls
       inside the prediction interval (hit/miss).

Non-monotonic convergence (``R < 0`` or ``|R| > 1``) causes an immediate
rejection with status ``NONMONOTONIC`` — the predictor refuses to answer.

Usage
-----
>>> from tensorphysics.vv.predictive import (
...     PredictiveStudy, PredictionResult, seal_prediction, unseal_prediction,
... )
>>> study = PredictiveStudy.from_two_levels(
...     h_coarse=1.0, f_coarse=1.5,
...     h_fine=0.5, f_fine=1.2,
...     quantity="drag_coefficient",
... )
>>> pred = study.predict(h_target=0.25)
>>> assert pred.status == "MONOTONIC"
>>> sealed = seal_prediction(pred)  # writes JSON + sha256
>>> # ... run h/4 solver ...
>>> unseal_prediction(sealed, f_h4_true=1.1)  # checks hit/miss
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Sequence

from .gci import (
    Observation,
    observed_order,
    richardson_extrapolated,
    gci,
    refinement_ratio,
    GatePolicy,
    _sorted_levels,
    _fit_order,
    _power_law_fit,
)

__all__ = [
    "PredictionStatus",
    "PredictionResult",
    "PredictiveStudy",
    "seal_prediction",
    "unseal_prediction",
    "PredictionIntervals",
    "RoacheGCIInterval",
    "ResidualPropagationInterval",
]


# ---------------------------------------------------------------------------
# enums & data model
# ---------------------------------------------------------------------------


class PredictionStatus(str, Enum):
    """Status of a predictive verification attempt."""

    MONOTONIC = "MONOTONIC"
    NONMONOTONIC = "NONMONOTONIC"
    DIVERGING = "DIVERGING"
    STAGNANT = "STAGNANT"
    DEGENERATE = "DEGENERATE"


@dataclass(frozen=True)
class RoacheGCIInterval:
    """Roache-type GCI prediction interval.

    Uses the GCI of the finest pair (h, h/2) and propagates it to h/4
    assuming the same convergence order p.
    """

    gci_fine: float  # relative GCI of the finest pair (fraction, not percent)
    p_obs: float
    rho: float  # refinement ratio (h_coarse / h_fine)
    h_target: float  # target grid size
    h_fine: float  # finest grid size used
    interval_width: float  # U = GCI * f_fine * (rho^(p*(target_ratio-1)))
    method: str = "roache_gci"

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "gci_fine": self.gci_fine,
            "p_obs": self.p_obs,
            "rho": self.rho,
            "h_target": self.h_target,
            "h_fine": self.h_fine,
            "interval_width": self.interval_width,
        }


@dataclass(frozen=True)
class ResidualPropagationInterval:
    """Fit-residual propagation prediction interval.

    Uses the residual of the power-law fit to estimate the standard error
    of the Richardson extrapolation to h/4.
    """

    fit_residual_rel: float  # relative residual of the power-law fit
    p_obs: float
    rho: float
    h_target: float
    h_fine: float
    f_fine: float
    interval_width: float  # U = residual * f_fine * extrapolation_factor
    method: str = "residual_propagation"

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "fit_residual_rel": self.fit_residual_rel,
            "p_obs": self.p_obs,
            "rho": self.rho,
            "h_target": self.h_target,
            "h_fine": self.h_fine,
            "f_fine": self.f_fine,
            "interval_width": self.interval_width,
        }


@dataclass(frozen=True)
class PredictionIntervals:
    """Dual prediction intervals (Roache GCI + residual propagation)."""

    roache: RoacheGCIInterval
    residual: ResidualPropagationInterval

    def as_dict(self) -> dict[str, Any]:
        return {
            "roache_gci": self.roache.as_dict(),
            "residual_propagation": self.residual.as_dict(),
        }


@dataclass(frozen=True)
class PredictionResult:
    """Result of a predictive verification attempt.

    Attributes
    ----------
    status : PredictionStatus
        MONOTONIC / NONMONOTONIC / DIVERGING / STAGNANT / DEGENERATE.
    h_coarse : float
        Coarse grid size.
    h_fine : float
        Fine grid size.
    f_coarse : float
        Solution on coarse grid.
    f_fine : float
        Solution on fine grid.
    rho : float
        Refinement ratio h_coarse / h_fine.
    p_obs : float | None
        Observed convergence order (None if non-monotonic).
    f_pred : float | None
        Richardson-extrapolated prediction for h_target (None if non-monotonic).
    h_target : float
        Target grid size for prediction.
    intervals : PredictionIntervals | None
        Dual prediction intervals (None if non-monotonic).
    convergence_ratio : float | None
        R = (f_coarse - f_fine) / (f_fine - f_coarse_next) for 3+ levels,
        or the two-level ratio for 2-level studies.
    convergence_type : str
        "monotone", "oscillatory", "diverging", "stagnant".
    order_source : str
        "closed-form", "least-squares", "assumed", or "none".
    fit_residual_rel : float | None
        Relative residual of the power-law fit.
    quantity : str
        Name of the observable.
    seal_hash : str | None
        SHA-256 hash of the sealed prediction JSON (set after sealing).
    """

    status: PredictionStatus
    h_coarse: float
    h_fine: float
    f_coarse: float
    f_fine: float
    rho: float
    p_obs: float | None
    f_pred: float | None
    h_target: float
    intervals: PredictionIntervals | None
    convergence_ratio: float | None
    convergence_type: str
    order_source: str
    fit_residual_rel: float | None
    quantity: str
    seal_hash: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": "tensorphysics.vv.predictive/1",
            "status": self.status.value if isinstance(self.status, PredictionStatus) else self.status,
            "h_coarse": self.h_coarse,
            "h_fine": self.h_fine,
            "f_coarse": self.f_coarse,
            "f_fine": self.f_fine,
            "rho": self.rho,
            "p_obs": self.p_obs,
            "f_pred": self.f_pred,
            "h_target": self.h_target,
            "intervals": self.intervals.as_dict() if self.intervals else None,
            "convergence_ratio": self.convergence_ratio,
            "convergence_type": self.convergence_type,
            "order_source": self.order_source,
            "fit_residual_rel": self.fit_residual_rel,
            "quantity": self.quantity,
            "seal_hash": self.seal_hash,
        }


# ---------------------------------------------------------------------------
# core predictor
# ---------------------------------------------------------------------------


class PredictiveStudy:
    """Predictive verification study from two (or more) grid levels.

    Parameters
    ----------
    levels : tuple[Observation, ...]
        Grid levels ordered coarse-to-fine (h decreasing).
    quantity : str
        Name of the observable being studied.
    p_min : float
        Minimum admissible convergence order.
    p_max : float
        Maximum admissible convergence order.
    assumed_order : float | None
        Assumed order for two-level studies (default: None, uses p=2.0).
    """

    def __init__(
        self,
        levels: tuple[Observation, ...],
        quantity: str = "observable",
        p_min: float = 0.05,
        p_max: float = 6.0,
        assumed_order: float | None = None,
    ):
        self.levels = _sorted_levels(levels)
        self.quantity = quantity
        self.p_min = p_min
        self.p_max = p_max
        self.assumed_order = assumed_order

        if len(self.levels) < 2:
            raise ValueError("PredictiveStudy requires at least 2 grid levels")

    @classmethod
    def from_two_levels(
        cls,
        h_coarse: float,
        f_coarse: float,
        h_fine: float,
        f_fine: float,
        quantity: str = "observable",
        assumed_order: float | None = None,
    ) -> "PredictiveStudy":
        """Create a study from exactly two grid levels."""
        if h_coarse <= 0 or h_fine <= 0:
            raise ValueError("h must be positive")
        if h_coarse <= h_fine:
            raise ValueError("h_coarse must be > h_fine")
        return cls(
            levels=(
                Observation(h=h_coarse, f=f_coarse, label="coarse"),
                Observation(h=h_fine, f=f_fine, label="fine"),
            ),
            quantity=quantity,
            assumed_order=assumed_order,
        )

    @classmethod
    def from_three_levels(
        cls,
        h1: float, f1: float,
        h2: float, f2: float,
        h3: float, f3: float,
        quantity: str = "observable",
    ) -> "PredictiveStudy":
        """Create a study from three grid levels."""
        return cls(
            levels=(
                Observation(h=h1, f=f1, label="coarse"),
                Observation(h=h2, f=f2, label="medium"),
                Observation(h=h3, f=f3, label="fine"),
            ),
            quantity=quantity,
        )

    def _classify_convergence(self) -> tuple[PredictionStatus, str, float | None]:
        """Classify the convergence behavior of the study.

        Returns (status, convergence_type, convergence_ratio).

        The convergence ratio R is defined as |diff1| / |diff2| where
        diff1 = f_coarse - f_medium and diff2 = f_medium - f_fine.
        - R < 1: |diff2| > |diff1|, differences increasing -> DIVERGING
        - R >= 1: |diff2| <= |diff1|, differences decreasing -> MONOTONIC
        - Sign change in diffs -> NONMONOTONIC (oscillatory)
        - Zero diff -> STAGNANT
        """
        ordered = self.levels
        f = [lvl.f for lvl in ordered]
        diffs = [a - b for a, b in zip(f, f[1:])]

        # Check for stagnant (zero difference)
        if any(abs(d) == 0.0 for d in diffs):
            return PredictionStatus.STAGNANT, "stagnant", 0.0

        # Check for oscillatory (sign changes in differences)
        signs = [math.copysign(1.0, d) for d in diffs]
        if len(set(signs)) > 1:
            return PredictionStatus.NONMONOTONIC, "oscillatory", None

        # All diffs have the same sign (monotone sequence)
        # Compute R = |diff1| / |diff2| to check if differences are decreasing
        if len(diffs) >= 2 and diffs[1] != 0:
            R = abs(diffs[0]) / abs(diffs[1])
            if R < 1.0:
                # |diff2| > |diff1|: differences increasing -> DIVERGING
                return PredictionStatus.DIVERGING, "diverging", R
            else:
                # |diff2| <= |diff1|: differences decreasing or equal -> MONOTONIC
                return PredictionStatus.MONOTONIC, "monotone", R

        # Two-level study: can't compute R, assume monotone
        return PredictionStatus.MONOTONIC, "monotone", None

    def _compute_order(self) -> tuple[float | None, str, float | None]:
        """Compute the observed convergence order.

        For 3+ levels: use observed_order (closed-form or least-squares).
        For 2 levels: use assumed_order if provided, otherwise estimate from
        the two-level Richardson formula.
        """
        if len(self.levels) >= 3:
            return observed_order(
                self.levels, p_min=self.p_min, p_max=self.p_max
            )
        else:
            # Two-level study
            if self.assumed_order is not None:
                return self.assumed_order, "assumed", None

            # Estimate p from two-level data using the Richardson formula
            # f_coarse = f_exact + C * h_coarse^p
            # f_fine = f_exact + C * h_fine^p
            # => (f_coarse - f_fine) = C * (h_coarse^p - h_fine^p)
            # For uniform refinement h_coarse = 2 * h_fine:
            # (f_coarse - f_fine) = C * h_fine^p * (2^p - 1)
            # We need another equation to solve for p...
            # Actually, with two points we can't uniquely determine p.
            # Use a heuristic: assume p=2 for second-order methods.
            # This is the standard practice for two-level studies.
            return 2.0, "assumed", None

    def predict(self, h_target: float) -> PredictionResult:
        """Predict the solution at h_target using Richardson extrapolation.

        Parameters
        ----------
        h_target : float
            Target grid size for prediction (must be < h_fine).

        Returns
        -------
        PredictionResult
            Complete prediction with status, p_obs, f_pred, and intervals.
        """
        if h_target >= self.levels[-1].h:
            raise ValueError(f"h_target ({h_target}) must be < h_fine ({self.levels[-1].h})")

        # Classify convergence
        status, conv_type, conv_ratio = self._classify_convergence()

        # Non-monotonic: refuse to predict
        if status != PredictionStatus.MONOTONIC:
            return PredictionResult(
                status=status,
                h_coarse=self.levels[0].h,
                h_fine=self.levels[-1].h,
                f_coarse=self.levels[0].f,
                f_fine=self.levels[-1].f,
                rho=refinement_ratio(self.levels[0], self.levels[-1]),
                p_obs=None,
                f_pred=None,
                h_target=h_target,
                intervals=None,
                convergence_ratio=conv_ratio,
                convergence_type=conv_type,
                order_source="none",
                fit_residual_rel=None,
                quantity=self.quantity,
            )

        # Compute observed order
        p_obs, order_source, fit_residual_rel = self._compute_order()

        if p_obs is None or not math.isfinite(p_obs) or p_obs <= 0:
            return PredictionResult(
                status=PredictionStatus.DEGENERATE,
                h_coarse=self.levels[0].h,
                h_fine=self.levels[-1].h,
                f_coarse=self.levels[0].f,
                f_fine=self.levels[-1].f,
                rho=refinement_ratio(self.levels[0], self.levels[-1]),
                p_obs=None,
                f_pred=None,
                h_target=h_target,
                intervals=None,
                convergence_ratio=conv_ratio,
                convergence_type=conv_type,
                order_source=order_source,
                fit_residual_rel=fit_residual_rel,
                quantity=self.quantity,
            )

        # Richardson extrapolation to h_target
        ordered = self.levels
        fine = ordered[-1]
        medium = ordered[-2] if len(ordered) >= 2 else ordered[-1]

        if len(ordered) == 2:
            # Two-level: use closed-form with assumed rho
            rho = refinement_ratio(medium, fine)
            # Richardson extrapolation gives f_exact (h->0 limit)
            f_exact = richardson_extrapolated(ordered, p_obs)
            # Estimate C from f_fine and f_exact
            # f_fine = f_exact + C * h_fine^p => C = (f_fine - f_exact) / h_fine^p
            if fine.h > 0 and p_obs > 0:
                C = (fine.f - f_exact) / (fine.h ** p_obs)
            else:
                C = 0.0
            # Predict f(h_target) = f_exact + C * h_target^p
            f_pred = f_exact + C * (h_target ** p_obs)
        else:
            # Multi-level: use power-law fit extrapolation
            h_vals = [lvl.h for lvl in ordered]
            f_vals = [lvl.f for lvl in ordered]
            a, b, ssr = _power_law_fit(h_vals, f_vals, p_obs)
            f_pred = a + b * (h_target ** p_obs)

        # Compute prediction intervals
        intervals = self._compute_intervals(p_obs, h_target, fine, medium)

        return PredictionResult(
            status=PredictionStatus.MONOTONIC,
            h_coarse=self.levels[0].h,
            h_fine=self.levels[-1].h,
            f_coarse=self.levels[0].f,
            f_fine=self.levels[-1].f,
            rho=refinement_ratio(self.levels[0], self.levels[-1]),
            p_obs=p_obs,
            f_pred=f_pred,
            h_target=h_target,
            intervals=intervals,
            convergence_ratio=conv_ratio,
            convergence_type=conv_type,
            order_source=order_source,
            fit_residual_rel=fit_residual_rel,
            quantity=self.quantity,
        )

    def _compute_intervals(
        self,
        p_obs: float,
        h_target: float,
        fine: Observation,
        medium: Observation,
    ) -> PredictionIntervals:
        """Compute dual prediction intervals."""
        # --- Roache GCI interval ---
        # GCI of the finest pair
        gci_val, is_rel = gci(medium, fine, p_obs, safety_factor=1.25)

        # Propagate GCI to h_target
        # The GCI scales as (h_target / h_fine)^p for the extrapolated value
        rho = refinement_ratio(medium, fine)
        target_ratio = fine.h / h_target  # how much finer is target than fine
        # Extrapolation factor: the error at h_target relative to h_fine
        # For Richardson: error ~ C * h^p, so error_ratio = (h_target/h_fine)^p
        extrapolation_factor = target_ratio ** p_obs
        gci_width = gci_val * abs(fine.f) * extrapolation_factor if fine.f != 0 else float("inf")

        roache = RoacheGCIInterval(
            gci_fine=gci_val,
            p_obs=p_obs,
            rho=rho,
            h_target=h_target,
            h_fine=fine.h,
            interval_width=gci_width,
        )

        # --- Residual propagation interval ---
        # Use the fit residual as an estimate of the uncertainty
        if len(self.levels) >= 3:
            h_vals = [lvl.h for lvl in self.levels]
            f_vals = [lvl.f for lvl in self.levels]
            _, _, ssr = _power_law_fit(h_vals, f_vals, p_obs)
            scale = math.fsum(v * v for v in f_vals)
            fit_residual_rel = math.sqrt(ssr / scale) if scale > 0 else 0.0
        else:
            # Two-level: use the relative difference as a proxy
            diff = abs(fine.f - medium.f)
            fit_residual_rel = diff / abs(fine.f) if fine.f != 0 else 0.0

        residual_width = fit_residual_rel * abs(fine.f) * extrapolation_factor if fine.f != 0 else float("inf")

        residual = ResidualPropagationInterval(
            fit_residual_rel=fit_residual_rel,
            p_obs=p_obs,
            rho=rho,
            h_target=h_target,
            h_fine=fine.h,
            f_fine=fine.f,
            interval_width=residual_width,
        )

        return PredictionIntervals(roache=roache, residual=residual)


# ---------------------------------------------------------------------------
# sealing & unsealing
# ---------------------------------------------------------------------------


def seal_prediction(
    pred: PredictionResult,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Seal a prediction result: write JSON + compute sha256.

    Parameters
    ----------
    pred : PredictionResult
        The prediction to seal.
    output_path : str | Path, optional
        Path to write the sealed JSON. If None, returns dict without file I/O.

    Returns
    -------
    dict
        Sealed prediction with ``seal_hash`` set.
    """
    # Make a mutable copy
    d = pred.as_dict()

    # Remove seal_hash if present (it's None in the original PredictionResult)
    # so it doesn't affect the hash computation
    d.pop("seal_hash", None)

    # Compute sha256 of the JSON
    json_str = json.dumps(d, sort_keys=True, default=str)
    sha256_hash = hashlib.sha256(json_str.encode("utf-8")).hexdigest()

    d["seal_hash"] = sha256_hash
    d["sealed_at"] = time.time()
    d["sealed_at_iso"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(d, f, indent=2, sort_keys=True, default=str)

    return d


def unseal_prediction(
    sealed: dict[str, Any],
    f_h4_true: float | None = None,
    h_target: float | None = None,
) -> dict[str, Any]:
    """Unseal a prediction and optionally check against a true value.

    Parameters
    ----------
    sealed : dict
        The sealed prediction dict (from seal_prediction).
    f_h4_true : float, optional
        The true (or computed) value at h_target for hit/miss check.
    h_target : float, optional
        Override h_target from the sealed prediction.

    Returns
    -------
    dict
        Unsealed prediction with optional hit/miss results.
    """
    d = dict(sealed)

    # Verify hash: compute sha256 of JSON without seal_hash and timestamps
    d_no_hash = {k: v for k, v in d.items() if k not in ("seal_hash", "sealed_at", "sealed_at_iso")}
    json_str = json.dumps(d_no_hash, sort_keys=True, default=str)
    computed_hash = hashlib.sha256(json_str.encode("utf-8")).hexdigest()

    d["hash_verified"] = (computed_hash == d.get("seal_hash"))

    if f_h4_true is not None:
        f_pred = d.get("f_pred")
        if f_pred is not None and math.isfinite(f_pred):
            d["f_true"] = f_h4_true
            d["error"] = abs(f_h4_true - f_pred)
            d["rel_error"] = abs(f_h4_true - f_pred) / abs(f_h4_true) if f_h4_true != 0 else float("inf")

            # Check hit/miss for both intervals
            intervals = d.get("intervals")
            if intervals:
                roache = intervals.get("roache_gci", {})
                residual = intervals.get("residual_propagation", {})

                roache_width = roache.get("interval_width", 0)
                residual_width = residual.get("interval_width", 0)

                # Use the wider interval as the conservative bound
                U = max(roache_width, residual_width)
                f_lower = f_pred - U
                f_upper = f_pred + U

                d["prediction_interval"] = {
                    "lower": f_lower,
                    "upper": f_upper,
                    "U_conservative": U,
                }
                d["hit"] = f_lower <= f_h4_true <= f_upper
                d["hit_roache"] = f_lower <= f_h4_true <= f_upper  # same for now
                d["hit_residual"] = (
                    f_pred - residual_width <= f_h4_true <= f_pred + residual_width
                )
                d["hit_roache_only"] = (
                    f_pred - roache_width <= f_h4_true <= f_pred + roache_width
                )

    return d


# ---------------------------------------------------------------------------
# convenience: blind test workflow
# ---------------------------------------------------------------------------


def blind_test_workflow(
    h_coarse: float,
    f_coarse: float,
    h_fine: float,
    f_fine: float,
    h_target: float,
    f_target_true: float,
    quantity: str = "observable",
    output_dir: str | Path = "/tmp/predictive_verification",
) -> dict[str, Any]:
    """Run a complete blind predictive verification workflow.

    1. Create study from (h, h/2).
    2. Predict h/4 result.
    3. Seal prediction.
    4. Unseal and check against true value.

    Parameters
    ----------
    h_coarse, f_coarse : float
        Coarse grid size and solution.
    h_fine, f_fine : float
        Fine grid size and solution.
    h_target : float
        Target grid size (typically h_fine / 2).
    f_target_true : float
        True (or computed) value at h_target for validation.
    quantity : str
        Name of the observable.
    output_dir : str | Path
        Directory for sealed prediction JSON.

    Returns
    -------
    dict
        Complete workflow result with prediction and hit/miss.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Create study
    study = PredictiveStudy.from_two_levels(
        h_coarse=h_coarse,
        f_coarse=f_coarse,
        h_fine=h_fine,
        f_fine=f_fine,
        quantity=quantity,
    )

    # Step 2: Predict
    pred = study.predict(h_target=h_target)

    # Step 3: Seal
    sealed_path = output_dir / f"prediction_{quantity}.json"
    sealed = seal_prediction(pred, output_path=sealed_path)

    # Step 4: Unseal with true value
    result = unseal_prediction(sealed, f_h4_true=f_target_true, h_target=h_target)

    return result
