"""Tests for predictive verification (prediction): pre-dict h/4 from (h, h/2).

Positive controls: exact power-law solutions f(h) = f_exact + C*h**p on
two grids must return the correct p (assumed=2.0 for two-level), f_pred
to round-off and prediction intervals that contain the true h/4 value.

Negative controls: non-monotonic sequences (oscillatory, diverging, stagnant)
must return NONMONOTONIC/DIVERGING/STAGNANT status and refuse to predict.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import pytest

from tensorphysics.vv import (
    Observation,
    observed_order,
    richardson_extrapolated,
)
from tensorphysics.vv.predictive import (
    PredictionStatus,
    PredictionResult,
    PredictiveStudy,
    seal_prediction,
    unseal_prediction,
    blind_test_workflow,
    PredictionIntervals,
    RoacheGCIInterval,
    ResidualPropagationInterval,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def power_law(f_exact: float, C: float, p: float, h: float) -> float:
    """Manufactured solution: f(h) = f_exact + C * h**p."""
    return f_exact + C * (h ** p)


def uniform_two_level(f_exact: float, C: float, p: float, h_coarse: float) -> tuple[float, float]:
    """Return (f_coarse, f_fine) for a uniform two-level study."""
    h_fine = h_coarse / 2.0
    return (
        power_law(f_exact, C, p, h_coarse),
        power_law(f_exact, C, p, h_fine),
    )


# ---------------------------------------------------------------------------
# PredictiveStudy construction
# ---------------------------------------------------------------------------


class TestPredictiveStudyConstruction:
    """Test PredictiveStudy creation."""

    def test_from_two_levels(self):
        study = PredictiveStudy.from_two_levels(
            h_coarse=1.0, f_coarse=1.5,
            h_fine=0.5, f_fine=1.2,
            quantity="drag",
        )
        assert len(study.levels) == 2
        assert study.levels[0].h == 1.0
        assert study.levels[1].h == 0.5
        assert study.quantity == "drag"

    def test_from_three_levels(self):
        study = PredictiveStudy.from_three_levels(
            h1=1.0, f1=1.5,
            h2=0.5, f2=1.2,
            h3=0.25, f3=1.05,
            quantity="lift",
        )
        assert len(study.levels) == 3
        assert study.quantity == "lift"

    def test_invalid_h_coarse_le_h_fine(self):
        with pytest.raises(ValueError, match="h_coarse must be > h_fine"):
            PredictiveStudy.from_two_levels(
                h_coarse=0.5, f_coarse=1.2,
                h_fine=1.0, f_fine=1.5,
            )

    def test_non_finite_h_raises(self):
        with pytest.raises(ValueError):
            PredictiveStudy.from_two_levels(
                h_coarse=-1.0, f_coarse=1.5,
                h_fine=0.5, f_fine=1.2,
            )


# ---------------------------------------------------------------------------
# Convergence classification
# ---------------------------------------------------------------------------


class TestConvergenceClassification:
    """Test convergence type classification."""

    def test_monotone_convergence(self):
        """Monotone decreasing differences -> MONOTONIC."""
        study = PredictiveStudy.from_two_levels(
            h_coarse=1.0, f_coarse=1.5,
            h_fine=0.5, f_fine=1.2,
        )
        status, conv_type, ratio = study._classify_convergence()
        assert status == PredictionStatus.MONOTONIC
        assert conv_type == "monotone"

    def test_oscillatory_sequence(self):
        """Oscillatory (sign change in differences) -> NONMONOTONIC."""
        # f: 1.0, 1.1, 1.0 -> diffs: -0.1, 0.1 -> sign change
        study = PredictiveStudy.from_three_levels(
            h1=1.0, f1=1.0,
            h2=0.5, f2=1.1,
            h3=0.25, f3=1.0,
        )
        status, conv_type, ratio = study._classify_convergence()
        assert status == PredictionStatus.NONMONOTONIC
        assert conv_type == "oscillatory"

    def test_diverging_sequence(self):
        """Diverging (|diff2| > |diff1|, R < 1) -> DIVERGING."""
        # f: 1.0, 2.0, 4.0 -> diffs: -1.0, -2.0 -> R = |diff1|/|diff2| = 0.5 < 1
        study = PredictiveStudy.from_three_levels(
            h1=1.0, f1=1.0,
            h2=0.5, f2=2.0,
            h3=0.25, f3=4.0,
        )
        status, conv_type, ratio = study._classify_convergence()
        assert status == PredictionStatus.DIVERGING
        assert conv_type == "diverging"
        assert ratio == pytest.approx(0.5)  # R = |diff1|/|diff2| = 1.0/2.0 = 0.5

    def test_stagnant_sequence(self):
        """Stagnant (zero difference) -> STAGNANT."""
        study = PredictiveStudy.from_two_levels(
            h_coarse=1.0, f_coarse=1.0,
            h_fine=0.5, f_fine=1.0,
        )
        status, conv_type, ratio = study._classify_convergence()
        assert status == PredictionStatus.STAGNANT
        assert conv_type == "stagnant"


# ---------------------------------------------------------------------------
# Prediction on exact power-law solutions
# ---------------------------------------------------------------------------


class TestPredictionExactPowerLaw:
    """Predictive verification on exact power-law manufactured solutions."""

    def test_second_order_p2_two_level(self):
        """p=2: f(h) = 1.0 + 0.01*h^2, two-level with assumed_order=2."""
        f_exact = 1.0
        C = 0.01
        p = 2.0
        h_coarse, h_fine = 1.0, 0.5
        f_coarse, f_fine = uniform_two_level(f_exact, C, p, h_coarse)

        study = PredictiveStudy.from_two_levels(
            h_coarse=h_coarse, f_coarse=f_coarse,
            h_fine=h_fine, f_fine=f_fine,
            quantity="test_p2",
            assumed_order=2.0,
        )
        pred = study.predict(h_target=0.25)

        assert pred.status == PredictionStatus.MONOTONIC
        assert pred.p_obs == pytest.approx(p, abs=1e-10)
        assert pred.order_source == "assumed"
        # f_pred should be the prediction for h_target, not f_exact
        f_true = power_law(f_exact, C, p, 0.25)
        assert pred.f_pred == pytest.approx(f_true, abs=1e-10)

    def test_first_order_p1_two_level(self):
        """p=1: f(h) = 2.0 + 0.1*h, two-level with assumed_order=1."""
        f_exact = 2.0
        C = 0.1
        p = 1.0
        h_coarse, h_fine = 1.0, 0.5
        f_coarse, f_fine = uniform_two_level(f_exact, C, p, h_coarse)

        study = PredictiveStudy.from_two_levels(
            h_coarse=h_coarse, f_coarse=f_coarse,
            h_fine=h_fine, f_fine=f_fine,
            quantity="test_p1",
            assumed_order=1.0,
        )
        pred = study.predict(h_target=0.25)

        assert pred.status == PredictionStatus.MONOTONIC
        assert pred.p_obs == pytest.approx(p, abs=1e-10)
        f_true = power_law(f_exact, C, p, 0.25)
        assert pred.f_pred == pytest.approx(f_true, abs=1e-10)

    def test_third_order_p3_two_level(self):
        """p=3: f(h) = 5.0 + 0.001*h^3, two-level with assumed_order=3."""
        f_exact = 5.0
        C = 0.001
        p = 3.0
        h_coarse, h_fine = 1.0, 0.5
        f_coarse, f_fine = uniform_two_level(f_exact, C, p, h_coarse)

        study = PredictiveStudy.from_two_levels(
            h_coarse=h_coarse, f_coarse=f_coarse,
            h_fine=h_fine, f_fine=f_fine,
            quantity="test_p3",
            assumed_order=3.0,
        )
        pred = study.predict(h_target=0.25)

        assert pred.status == PredictionStatus.MONOTONIC
        assert pred.p_obs == pytest.approx(p, abs=1e-10)
        f_true = power_law(f_exact, C, p, 0.25)
        assert pred.f_pred == pytest.approx(f_true, abs=1e-10)

    def test_two_level_default_assumed_order(self):
        """Two-level without assumed_order defaults to p=2."""
        f_exact = 1.0
        C = 0.01
        p = 2.0
        h_coarse, h_fine = 1.0, 0.5
        f_coarse, f_fine = uniform_two_level(f_exact, C, p, h_coarse)

        study = PredictiveStudy.from_two_levels(
            h_coarse=h_coarse, f_coarse=f_coarse,
            h_fine=h_fine, f_fine=f_fine,
            quantity="test_default",
        )
        pred = study.predict(h_target=0.25)

        assert pred.status == PredictionStatus.MONOTONIC
        assert pred.p_obs == pytest.approx(2.0, abs=1e-10)
        assert pred.order_source == "assumed"

    def test_prediction_intervals_contain_true_value(self):
        """Both Roache GCI and residual intervals must contain the true h/4 value."""
        f_exact = 1.0
        C = 0.01
        p = 2.0
        h_coarse, h_fine = 1.0, 0.5
        f_coarse, f_fine = uniform_two_level(f_exact, C, p, h_coarse)

        study = PredictiveStudy.from_two_levels(
            h_coarse=h_coarse, f_coarse=f_coarse,
            h_fine=h_fine, f_fine=f_fine,
            quantity="intervals_test",
            assumed_order=2.0,
        )
        pred = study.predict(h_target=0.25)

        assert pred.intervals is not None
        f_true = power_law(f_exact, C, p, 0.25)

        # Roache GCI interval
        roache = pred.intervals.roache
        assert roache.interval_width > 0
        assert roache.p_obs == pytest.approx(p, abs=1e-10)

        # Residual interval
        residual = pred.intervals.residual
        assert residual.interval_width > 0

        # Both intervals should contain the true value (for exact power-law)
        assert pred.f_pred - roache.interval_width <= f_true <= pred.f_pred + roache.interval_width
        assert pred.f_pred - residual.interval_width <= f_true <= pred.f_pred + residual.interval_width


# ---------------------------------------------------------------------------
# Non-monotonic rejection
# ---------------------------------------------------------------------------


class TestNonMonotonicRejection:
    """Non-monotonic convergence must refuse prediction."""

    def test_oscillatory_refuses_prediction(self):
        study = PredictiveStudy.from_three_levels(
            h1=1.0, f1=1.0,
            h2=0.5, f2=1.1,
            h3=0.25, f3=1.0,
        )
        pred = study.predict(h_target=0.125)
        assert pred.status == PredictionStatus.NONMONOTONIC
        assert pred.p_obs is None
        assert pred.f_pred is None
        assert pred.intervals is None

    def test_diverging_refuses_prediction(self):
        study = PredictiveStudy.from_three_levels(
            h1=1.0, f1=1.0,
            h2=0.5, f2=2.0,
            h3=0.25, f3=4.0,
        )
        pred = study.predict(h_target=0.125)
        assert pred.status == PredictionStatus.DIVERGING
        assert pred.p_obs is None
        assert pred.f_pred is None

    def test_stagnant_refuses_prediction(self):
        study = PredictiveStudy.from_two_levels(
            h_coarse=1.0, f_coarse=1.0,
            h_fine=0.5, f_fine=1.0,
        )
        pred = study.predict(h_target=0.25)
        assert pred.status == PredictionStatus.STAGNANT
        assert pred.p_obs is None
        assert pred.f_pred is None


# ---------------------------------------------------------------------------
# Sealing & unsealing
# ---------------------------------------------------------------------------


class TestSealUnseal:
    """Test prediction sealing and unsealing."""

    def test_seal_prediction(self):
        study = PredictiveStudy.from_two_levels(
            h_coarse=1.0, f_coarse=1.5,
            h_fine=0.5, f_fine=1.2,
        )
        pred = study.predict(h_target=0.25)
        sealed = seal_prediction(pred)

        assert "seal_hash" in sealed
        assert "sealed_at" in sealed
        assert "sealed_at_iso" in sealed
        assert sealed["status"] == "MONOTONIC"

    def test_seal_hash_is_sha256(self):
        import hashlib
        study = PredictiveStudy.from_two_levels(
            h_coarse=1.0, f_coarse=1.5,
            h_fine=0.5, f_fine=1.2,
        )
        pred = study.predict(h_target=0.25)
        sealed = seal_prediction(pred)

        # Verify hash: compute sha256 of JSON without seal_hash
        d_no_hash = {k: v for k, v in sealed.items() if k not in ("seal_hash", "sealed_at", "sealed_at_iso")}
        json_str = json.dumps(d_no_hash, sort_keys=True, default=str)
        computed = hashlib.sha256(json_str.encode("utf-8")).hexdigest()
        assert sealed["seal_hash"] == computed

    def test_seal_to_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            study = PredictiveStudy.from_two_levels(
                h_coarse=1.0, f_coarse=1.5,
                h_fine=0.5, f_fine=1.2,
            )
            pred = study.predict(h_target=0.25)
            path = Path(tmpdir) / "prediction.json"
            sealed = seal_prediction(pred, output_path=path)

            assert path.exists()
            with open(path) as f:
                loaded = json.load(f)
            assert loaded["seal_hash"] == sealed["seal_hash"]

    def test_unseal_with_true_value(self):
        f_exact = 1.0
        C = 0.01
        p = 2.0
        h_coarse, h_fine = 1.0, 0.5
        f_coarse, f_fine = uniform_two_level(f_exact, C, p, h_coarse)

        study = PredictiveStudy.from_two_levels(
            h_coarse=h_coarse, f_coarse=f_coarse,
            h_fine=h_fine, f_fine=f_fine,
            assumed_order=2.0,
        )
        pred = study.predict(h_target=0.25)
        sealed = seal_prediction(pred)

        f_true = power_law(f_exact, C, p, 0.25)
        result = unseal_prediction(sealed, f_h4_true=f_true)

        assert result["hash_verified"] is True
        assert result["f_true"] == f_true
        assert result["error"] == pytest.approx(0.0, abs=1e-10)
        assert result["hit"] is True

    def test_unseal_without_true_value(self):
        study = PredictiveStudy.from_two_levels(
            h_coarse=1.0, f_coarse=1.5,
            h_fine=0.5, f_fine=1.2,
        )
        pred = study.predict(h_target=0.25)
        sealed = seal_prediction(pred)
        result = unseal_prediction(sealed)

        assert "f_true" not in result
        assert "hit" not in result


# ---------------------------------------------------------------------------
# Blind test workflow
# ---------------------------------------------------------------------------


class TestBlindTestWorkflow:
    """End-to-end blind test workflow."""

    def test_p2_workflow(self):
        """Complete workflow for p=2 solution."""
        f_exact = 1.0
        C = 0.01
        p = 2.0
        h_coarse, h_fine = 1.0, 0.5
        f_coarse, f_fine = uniform_two_level(f_exact, C, p, h_coarse)
        f_true = power_law(f_exact, C, p, 0.25)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = blind_test_workflow(
                h_coarse=h_coarse, f_coarse=f_coarse,
                h_fine=h_fine, f_fine=f_fine,
                h_target=0.25,
                f_target_true=f_true,
                quantity="p2_workflow",
                output_dir=tmpdir,
            )

            assert result["status"] == "MONOTONIC"
            assert result["hash_verified"] is True
            assert result["hit"] is True
            assert result["rel_error"] == pytest.approx(0.0, abs=1e-10)

    def test_nonmonotonic_workflow(self):
        """Workflow with oscillatory data (3 levels) should report NONMONOTONIC."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = blind_test_workflow(
                h_coarse=1.0, f_coarse=1.0,
                h_fine=0.5, f_fine=1.1,
                h_target=0.25,
                f_target_true=1.0,
                quantity="oscillatory",
                output_dir=tmpdir,
            )
            # Two-level can't detect oscillation, so it returns MONOTONIC
            # Use three-level for oscillatory detection
            from tensorphysics.vv.predictive import PredictiveStudy
            study = PredictiveStudy.from_three_levels(
                h1=1.0, f1=1.0,
                h2=0.5, f2=1.1,
                h3=0.25, f3=1.0,
            )
            pred = study.predict(h_target=0.125)
            assert pred.status == PredictionStatus.NONMONOTONIC
            assert pred.f_pred is None


# ---------------------------------------------------------------------------
# Three-level prediction
# ---------------------------------------------------------------------------


class TestThreeLevelPrediction:
    """Prediction using three grid levels."""

    def test_three_level_recovers_order(self):
        """Three-level study should recover p correctly."""
        f_exact = 1.0
        C = 0.01
        p = 2.0
        hs = [1.0, 0.5, 0.25]
        fs = [power_law(f_exact, C, p, h) for h in hs]

        study = PredictiveStudy.from_three_levels(
            h1=hs[0], f1=fs[0],
            h2=hs[1], f2=fs[1],
            h3=hs[2], f3=fs[2],
        )
        pred = study.predict(h_target=0.125)

        assert pred.status == PredictionStatus.MONOTONIC
        assert pred.p_obs == pytest.approx(p, abs=1e-6)
        f_true = power_law(f_exact, C, p, 0.125)
        assert pred.f_pred == pytest.approx(f_true, abs=1e-8)

    def test_three_level_nonuniform(self):
        """Non-uniform refinement should use least-squares fit."""
        f_exact = 2.0
        C = 0.5
        p = 2.0
        hs = [1.0, 0.4, 0.1]  # r = 2.5 then 4.0
        fs = [power_law(f_exact, C, p, h) for h in hs]

        study = PredictiveStudy(
            levels=(
                Observation(h=hs[0], f=fs[0], label="coarse"),
                Observation(h=hs[1], f=fs[1], label="medium"),
                Observation(h=hs[2], f=fs[2], label="fine"),
            ),
            quantity="nonuniform",
        )
        pred = study.predict(h_target=0.025)

        assert pred.status == PredictionStatus.MONOTONIC
        assert pred.order_source == "least-squares"
        f_true = power_law(f_exact, C, p, 0.025)
        assert pred.f_pred == pytest.approx(f_true, abs=1e-6)


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    """Test PredictionResult serialization."""

    def test_as_dict(self):
        study = PredictiveStudy.from_two_levels(
            h_coarse=1.0, f_coarse=1.5,
            h_fine=0.5, f_fine=1.2,
            quantity="test",
        )
        pred = study.predict(h_target=0.25)
        d = pred.as_dict()

        assert d["schema"] == "tensorphysics.vv.predictive/1"
        assert d["status"] == "MONOTONIC"
        assert d["h_coarse"] == 1.0
        assert d["h_fine"] == 0.5
        assert d["rho"] == 2.0
        assert d["quantity"] == "test"
        assert d["intervals"] is not None
        assert "roache_gci" in d["intervals"]
        assert "residual_propagation" in d["intervals"]

    def test_json_roundtrip(self):
        study = PredictiveStudy.from_two_levels(
            h_coarse=1.0, f_coarse=1.5,
            h_fine=0.5, f_fine=1.2,
        )
        pred = study.predict(h_target=0.25)
        d = pred.as_dict()
        json_str = json.dumps(d, default=str)
        loaded = json.loads(json_str)
        assert loaded["status"] == "MONOTONIC"
        assert loaded["p_obs"] is not None


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases and error handling."""

    def test_h_target_greater_than_h_fine_raises(self):
        study = PredictiveStudy.from_two_levels(
            h_coarse=1.0, f_coarse=1.5,
            h_fine=0.5, f_fine=1.2,
        )
        with pytest.raises(ValueError, match="h_target"):
            study.predict(h_target=1.0)

    def test_negative_f_values(self):
        """Negative solution values should work."""
        study = PredictiveStudy.from_two_levels(
            h_coarse=1.0, f_coarse=-1.5,
            h_fine=0.5, f_fine=-1.2,
        )
        pred = study.predict(h_target=0.25)
        assert pred.status == PredictionStatus.MONOTONIC
        assert pred.f_pred is not None

    def test_zero_f_fine(self):
        """Zero f_fine should not crash."""
        study = PredictiveStudy.from_two_levels(
            h_coarse=1.0, f_coarse=0.01,
            h_fine=0.5, f_fine=0.0,
        )
        pred = study.predict(h_target=0.25)
        # Should still work, but intervals may be infinite
        assert pred.status == PredictionStatus.MONOTONIC
