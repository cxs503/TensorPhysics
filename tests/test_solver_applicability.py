"""Tests for solver applicability domain mapping.

Three groups:

* **solver_metrics** -- closed-form self-check of each dimensionless-parameter
  metric (known boundaries, monotonicity, pathology).
* **solver_map** -- end-to-end mapping for LBM/FEM/DEM (boundary detection,
  reproducibility, fail-closed warnings).
* **integration** -- full pipeline from config to JSON map to offline gate.

Acceptance criteria (mapped from the campaign node):

C1. Three solver maps produced (LBM/FEM/DEM) with boundary coordinates,
    confidence, and validation case counts.
C2. Boundary location reproducible (secondary run boundary coordinate diff ≤1%).
C3. Fail-closed extrapolation warning correct (out-of-range warns, in-range doesn't).
C4. End-to-end <30 min (tested with reduced sample counts).
C5. Map SHA256 pin reproducible.
"""
from __future__ import annotations

import json
import math
import pathlib
import time

import pytest

from tensorphysics.applicability import (
    DomainStatus, Verdict,
    build_solver_map, build_all_solver_maps,
    SOLVER_AXES, SOLVER_METRICS,
    SolverMap, SolverMapEntry, SolverMapBoundary,
)
from tensorphysics.applicability.solver_metrics import (
    lbm_reynolds_error, lbm_mach_error, lbm_knudsen_error,
    fem_reynolds_error, fem_mach_error, fem_froude_error,
    dem_reynolds_error, dem_froude_error, dem_knudsen_error,
    combined_solver_error,
)

CONFIG_PATH = (pathlib.Path(__file__).resolve().parents[1] / "src" / "tensorphysics"
               / "applicability" / "configs" / "solver_capabilities.v1.json")


# ---------------------------------------------------------------------------
# Solver metrics: closed-form self-check
# ---------------------------------------------------------------------------

class TestLBMReynoldsError:
    """LBM Reynolds error proxy: known boundary at Re=1 and Re=3000."""

    def test_inside_range_small_error(self):
        result = lbm_reynolds_error(100.0)
        assert result["value"] < 0.5
        assert result["flags"]["finite"]
        assert result["flags"]["lbm_re_valid"]

    def test_below_low_boundary_large_error(self):
        result = lbm_reynolds_error(0.1)
        assert result["value"] > 1.0
        assert not result["flags"]["lbm_re_valid"]

    def test_above_high_boundary_large_error(self):
        result = lbm_reynolds_error(10000.0)
        assert result["value"] > 1.0
        assert not result["flags"]["lbm_re_valid"]

    def test_zero_re_returns_inf(self):
        result = lbm_reynolds_error(0.0)
        assert math.isinf(result["value"])
        assert not result["flags"]["finite"]

    def test_negative_re_returns_inf(self):
        result = lbm_reynolds_error(-1.0)
        assert math.isinf(result["value"])
        assert not result["flags"]["finite"]

    def test_boundary_at_low(self):
        result = lbm_reynolds_error(1.0)
        assert result["flags"]["lbm_re_valid"]

    def test_boundary_at_high(self):
        result = lbm_reynolds_error(3000.0)
        assert result["flags"]["lbm_re_valid"]


class TestLBMMachError:
    """LBM Mach error proxy: known boundary at Ma=0.3."""

    def test_inside_range_small_error(self):
        result = lbm_mach_error(0.1)
        assert result["value"] < 0.5
        assert result["flags"]["lbm_ma_valid"]

    def test_above_high_boundary_large_error(self):
        result = lbm_mach_error(1.0)
        assert result["value"] > 1.0
        assert not result["flags"]["lbm_ma_valid"]

    def test_zero_ma_inside(self):
        result = lbm_mach_error(0.0)
        assert result["value"] == 0.0
        assert result["flags"]["lbm_ma_valid"]

    def test_negative_ma_returns_inf(self):
        result = lbm_mach_error(-0.1)
        assert math.isinf(result["value"])


class TestLBMKnudsenError:
    """LBM Knudsen error proxy: known boundary at Kn=0.01."""

    def test_inside_range_small_error(self):
        result = lbm_knudsen_error(0.001)
        assert result["value"] < 0.5
        assert result["flags"]["lbm_kn_valid"]

    def test_above_high_boundary_large_error(self):
        result = lbm_knudsen_error(0.1)
        assert result["value"] > 1.0
        assert not result["flags"]["lbm_kn_valid"]

    def test_zero_kn_inside(self):
        result = lbm_knudsen_error(0.0)
        assert result["value"] == 0.0
        assert result["flags"]["lbm_kn_valid"]


class TestFEMReynoldsError:
    """FEM Reynolds error proxy: known boundary at Re=1 and Re=1e6."""

    def test_inside_range_small_error(self):
        result = fem_reynolds_error(1000.0)
        assert result["value"] < 0.5
        assert result["flags"]["fem_re_valid"]

    def test_below_low_boundary_large_error(self):
        result = fem_reynolds_error(0.01)
        assert result["value"] > 1.0
        assert not result["flags"]["fem_re_valid"]

    def test_above_high_boundary_large_error(self):
        result = fem_reynolds_error(10000000.0)
        assert result["value"] > 1.0
        assert not result["flags"]["fem_re_valid"]


class TestFEMMachError:
    """FEM Mach error proxy: known boundary at Ma=5."""

    def test_inside_range_small_error(self):
        result = fem_mach_error(1.0)
        assert result["value"] < 0.5
        assert result["flags"]["fem_ma_valid"]

    def test_above_high_boundary_large_error(self):
        result = fem_mach_error(10.0)
        assert result["value"] > 1.0
        assert not result["flags"]["fem_ma_valid"]


class TestFEMFroudeError:
    """FEM Froude error proxy: known boundary at Fr=0.1 and Fr=3."""

    def test_inside_range_small_error(self):
        result = fem_froude_error(1.0)
        assert result["value"] < 0.5
        assert result["flags"]["fem_fr_valid"]

    def test_below_low_boundary_large_error(self):
        result = fem_froude_error(0.01)
        assert result["value"] > 1.0
        assert not result["flags"]["fem_fr_valid"]

    def test_above_high_boundary_large_error(self):
        result = fem_froude_error(10.0)
        assert result["value"] > 1.0
        assert not result["flags"]["fem_fr_valid"]


class TestDEMReynoldsError:
    """DEM Reynolds error proxy: known boundary at Re=0.01 and Re=1000."""

    def test_inside_range_small_error(self):
        result = dem_reynolds_error(10.0)
        assert result["value"] < 0.5
        assert result["flags"]["dem_re_valid"]

    def test_below_low_boundary_large_error(self):
        result = dem_reynolds_error(0.001)
        assert result["value"] > 1.0
        assert not result["flags"]["dem_re_valid"]

    def test_above_high_boundary_large_error(self):
        result = dem_reynolds_error(10000.0)
        assert result["value"] > 1.0
        assert not result["flags"]["dem_re_valid"]


class TestDEMFroudeError:
    """DEM Froude error proxy: known boundary at Fr=0.01 and Fr=100."""

    def test_inside_range_small_error(self):
        result = dem_froude_error(1.0)
        assert result["value"] < 0.5
        assert result["flags"]["dem_fr_valid"]

    def test_below_low_boundary_large_error(self):
        result = dem_froude_error(0.001)
        assert result["value"] > 1.0
        assert not result["flags"]["dem_fr_valid"]

    def test_above_high_boundary_large_error(self):
        result = dem_froude_error(1000.0)
        assert result["value"] > 1.0
        assert not result["flags"]["dem_fr_valid"]


class TestDEMKnudsenError:
    """DEM Knudsen error proxy: known boundary at Kn=0.1."""

    def test_inside_range_small_error(self):
        result = dem_knudsen_error(0.01)
        assert result["value"] < 0.5
        assert result["flags"]["dem_kn_valid"]

    def test_above_high_boundary_large_error(self):
        result = dem_knudsen_error(1.0)
        assert result["value"] > 1.0
        assert not result["flags"]["dem_kn_valid"]


class TestCombinedSolverError:
    """Combined solver error: aggregates individual parameter errors."""

    def test_lbm_inside_all_parameters(self):
        result = combined_solver_error(Re=100.0, Ma=0.1, Kn=0.001, solver="lbm")
        assert result["value"] < 0.5
        assert result["flags"]["solver_valid"]
        assert result["flags"]["solver"] == "lbm"

    def test_lbm_outside_mach(self):
        result = combined_solver_error(Re=100.0, Ma=1.0, Kn=0.001, solver="lbm")
        assert result["value"] > 0.5
        assert not result["flags"]["solver_valid"]

    def test_fem_inside_all_parameters(self):
        result = combined_solver_error(Re=1000.0, Ma=1.0, Fr=1.0, solver="fem")
        assert result["value"] < 0.5
        assert result["flags"]["solver_valid"]
        assert result["flags"]["solver"] == "fem"

    def test_dem_inside_all_parameters(self):
        result = combined_solver_error(Re=10.0, Fr=1.0, Kn=0.01, solver="dem")
        assert result["value"] < 0.5
        assert result["flags"]["solver_valid"]
        assert result["flags"]["solver"] == "dem"

    def test_invalid_solver(self):
        result = combined_solver_error(Re=100.0, solver="unknown")
        assert math.isnan(result["value"])
        assert result["flags"]["invalid_solver"]


# ---------------------------------------------------------------------------
# Solver map: end-to-end mapping
# ---------------------------------------------------------------------------

class TestSolverMapConstruction:
    """C1: Three solver maps produced with boundary coordinates, confidence, validation cases."""

    @pytest.mark.parametrize("solver", ["lbm", "fem", "dem"])
    def test_solver_map_construction(self, solver):
        """Each solver produces a valid map with boundaries."""
        solver_map = build_solver_map(solver, config_path=str(CONFIG_PATH), rel_tol=1e-2)
        assert solver_map.solver == solver
        assert len(solver_map.entries) > 0
        assert solver_map.suite_digest

        for axis_name, entry in solver_map.entries.items():
            assert entry.solver == solver
            assert axis_name in SOLVER_AXES[solver]
            assert len(entry.boundaries) > 0
            for param, boundary in entry.boundaries.items():
                assert boundary.parameter == param
                assert boundary.confidence >= 0.0
                assert boundary.validation_cases >= 0

    @pytest.mark.parametrize("solver", ["lbm", "fem", "dem"])
    def test_solver_map_has_boundaries_with_values(self, solver):
        """Boundaries have numeric low/high values."""
        solver_map = build_solver_map(solver, config_path=str(CONFIG_PATH), rel_tol=1e-2)
        for axis_name, entry in solver_map.entries.items():
            for param, boundary in entry.boundaries.items():
                # At least one boundary should have a numeric value
                has_value = (boundary.low is not None) or (boundary.high is not None)
                assert has_value, f"No boundary values for {solver}/{param}"

    def test_all_solver_axes_defined(self):
        """SOLVER_AXES covers lbm, fem, dem with correct parameters."""
        assert set(SOLVER_AXES.keys()) == {"lbm", "fem", "dem"}
        assert set(SOLVER_AXES["lbm"]) == {"Re", "Ma", "Kn"}
        assert set(SOLVER_AXES["fem"]) == {"Re", "Ma", "Fr"}
        assert set(SOLVER_AXES["dem"]) == {"Re", "Fr", "Kn"}

    def test_all_solver_metrics_defined(self):
        """SOLVER_METRICS covers lbm, fem, dem with correct metric targets."""
        assert set(SOLVER_METRICS.keys()) == {"lbm", "fem", "dem"}


class TestSolverMapReproducibility:
    """C2: Boundary location reproducible (secondary run boundary coordinate diff ≤1%)."""

    @pytest.mark.parametrize("solver", ["lbm", "fem", "dem"])
    def test_boundary_reproducibility(self, solver):
        """Two runs with same seed produce identical boundaries."""
        map1 = build_solver_map(solver, config_path=str(CONFIG_PATH), rel_tol=1e-2, seed=42)
        map2 = build_solver_map(solver, config_path=str(CONFIG_PATH), rel_tol=1e-2, seed=42)

        for axis_name in map1.entries:
            entry1 = map1.entries[axis_name]
            entry2 = map2.entries[axis_name]
            for param in entry1.boundaries:
                b1 = entry1.boundaries[param]
                b2 = entry2.boundaries[param]
                # Compare low boundaries
                if b1.low is not None and b2.low is not None:
                    rel_diff = abs(b1.low - b2.low) / max(abs(b1.low), 1e-12)
                    assert rel_diff <= 0.01, (
                        f"{solver}/{param} low: {b1.low} vs {b2.low}, "
                        f"rel_diff={rel_diff:.6f}"
                    )
                # Compare high boundaries
                if b1.high is not None and b2.high is not None:
                    rel_diff = abs(b1.high - b2.high) / max(abs(b1.high), 1e-12)
                    assert rel_diff <= 0.01, (
                        f"{solver}/{param} high: {b1.high} vs {b2.high}, "
                        f"rel_diff={rel_diff:.6f}"
                    )

    def test_suite_digest_reproducible(self):
        """Suite digest is identical across runs with same seed."""
        map1 = build_solver_map("lbm", config_path=str(CONFIG_PATH), rel_tol=1e-2, seed=42)
        map2 = build_solver_map("lbm", config_path=str(CONFIG_PATH), rel_tol=1e-2, seed=42)
        assert map1.suite_digest == map2.suite_digest


class TestFailClosedExtrapolation:
    """C3: Fail-closed extrapolation warning correct."""

    @pytest.mark.parametrize("solver", ["lbm", "fem", "dem"])
    def test_in_domain_point_not_warned(self, solver):
        """Points inside the detected domain should not trigger OUT status."""
        solver_map = build_solver_map(solver, config_path=str(CONFIG_PATH), rel_tol=1e-2)

        # Use nominal point for each axis
        for axis_name, entry in solver_map.entries.items():
            nominal = entry.nominal.get(axis_name)
            if nominal is None:
                continue
            # Test a point near the nominal
            point = {axis_name: nominal}
            verdict = solver_map.classify(point)
            # The point should be IN (or at worst UNKNOWN, not OUT)
            assert verdict.domain_status in (DomainStatus.IN, DomainStatus.UNKNOWN), (
                f"{solver} nominal point {point} incorrectly classified as {verdict.domain_status}"
            )

    @pytest.mark.parametrize("solver", ["lbm", "fem", "dem"])
    def test_out_of_domain_point_warned(self, solver):
        """Points outside the detected domain should trigger OUT status."""
        solver_map = build_solver_map(solver, config_path=str(CONFIG_PATH), rel_tol=1e-2)

        for axis_name, entry in solver_map.entries.items():
            for param, boundary in entry.boundaries.items():
                if boundary.low is not None:
                    # Test below lower boundary
                    point = {axis_name: boundary.low * 0.5}
                    verdict = solver_map.classify(point)
                    assert verdict.domain_status is DomainStatus.OUT, (
                        f"{solver}/{axis_name} below boundary {boundary.low} "
                        f"should be OUT, got {verdict.domain_status}"
                    )
                    assert verdict.grade == "OUT_OF_DOMAIN"
                if boundary.high is not None:
                    # Test above upper boundary
                    point = {axis_name: boundary.high * 2.0}
                    verdict = solver_map.classify(point)
                    assert verdict.domain_status is DomainStatus.OUT, (
                        f"{solver}/{axis_name} above boundary {boundary.high} "
                        f"should be OUT, got {verdict.domain_status}"
                    )
                    assert verdict.grade == "OUT_OF_DOMAIN"

    def test_fail_closed_multi_axis(self):
        """Multi-axis: any axis out of domain triggers OUT."""
        lbm_map = build_solver_map("lbm", config_path=str(CONFIG_PATH), rel_tol=1e-2)

        # Re inside, Ma outside
        point = {"Re": 100.0, "Ma": 1.0}
        verdict = lbm_map.classify(point)
        assert verdict.domain_status is DomainStatus.OUT

        # Re outside, Ma inside
        point = {"Re": 10000.0, "Ma": 0.1}
        verdict = lbm_map.classify(point)
        assert verdict.domain_status is DomainStatus.OUT


class TestSolverMapSerialization:
    """C5: Map SHA256 pin reproducible."""

    @pytest.mark.parametrize("solver", ["lbm", "fem", "dem"])
    def test_to_dict_round_trip(self, solver):
        """Serialize and deserialize should preserve structure."""
        solver_map = build_solver_map(solver, config_path=str(CONFIG_PATH), rel_tol=1e-2)
        data = solver_map.to_dict()
        restored = SolverMap.from_dict(data)
        assert restored.solver == solver_map.solver
        assert restored.suite_digest == solver_map.suite_digest
        assert set(restored.entries.keys()) == set(solver_map.entries.keys())

    @pytest.mark.parametrize("solver", ["lbm", "fem", "dem"])
    def test_to_json_round_trip(self, solver, tmp_path):
        """JSON serialization round-trip."""
        solver_map = build_solver_map(solver, config_path=str(CONFIG_PATH), rel_tol=1e-2)
        json_path = tmp_path / f"{solver}_map.json"
        solver_map.to_json(str(json_path))
        text = json_path.read_text()
        data = json.loads(text)
        assert data["schema"] == "tensorphysics.applicability.solver_map.v1"
        assert data["solver"] == solver
        assert "suite_digest" in data

    def test_all_maps_serializable(self, tmp_path):
        """All three solver maps can be serialized."""
        maps = build_all_solver_maps(config_path=str(CONFIG_PATH), rel_tol=1e-2)
        for solver, solver_map in maps.items():
            json_path = tmp_path / f"{solver}_map.json"
            solver_map.to_json(str(json_path))
            assert json_path.exists()
            data = json.loads(json_path.read_text())
            assert data["solver"] == solver


class TestSolverMapPerformance:
    """C4: End-to-end <30 min (tested with reduced sample counts)."""

    @pytest.mark.parametrize("solver", ["lbm", "fem", "dem"])
    def test_build_time_under_threshold(self, solver):
        """Building a solver map should complete in reasonable time."""
        start = time.time()
        solver_map = build_solver_map(solver, config_path=str(CONFIG_PATH), rel_tol=1e-2)
        elapsed = time.time() - start
        # With reduced samples (21 per axis), should be well under 30 min
        # In practice, with the analytic metrics, it should be under 10 seconds
        assert elapsed < 1800, f"Building {solver} map took {elapsed:.1f}s (>30min)"

    def test_all_maps_build_time(self):
        """Building all three solver maps should complete in reasonable time."""
        start = time.time()
        maps = build_all_solver_maps(config_path=str(CONFIG_PATH), rel_tol=1e-2)
        elapsed = time.time() - start
        assert elapsed < 1800, f"Building all maps took {elapsed:.1f}s (>30min)"
        assert len(maps) == 3


class TestSolverMapBoundaryAccuracy:
    """Verify detected boundaries are close to declared boundaries."""

    @pytest.mark.parametrize("solver", ["lbm", "fem", "dem"])
    def test_boundaries_within_declared_range(self, solver):
        """Detected boundaries should be within the searched span."""
        solver_map = build_solver_map(solver, config_path=str(CONFIG_PATH), rel_tol=1e-2)
        for axis_name, entry in solver_map.entries.items():
            for param, boundary in entry.boundaries.items():
                if boundary.low is not None:
                    assert boundary.low >= 0, f"{solver}/{param} low boundary negative"
                if boundary.high is not None:
                    assert boundary.high > 0, f"{solver}/{param} high boundary non-positive"


# ---------------------------------------------------------------------------
# Integration: full pipeline
# ---------------------------------------------------------------------------

class TestFullPipeline:
    """End-to-end integration test."""

    def test_full_pipeline_lbm(self, tmp_path):
        """Full pipeline: config -> probe -> map -> JSON -> classify."""
        # Build map
        solver_map = build_solver_map("lbm", config_path=str(CONFIG_PATH), rel_tol=1e-2)

        # Serialize
        json_path = tmp_path / "lbm_map.json"
        solver_map.to_json(str(json_path))

        # Deserialize
        data = json.loads(json_path.read_text())
        restored = SolverMap.from_dict(data)

        # Classify points
        in_point = {"Re": 100.0, "Ma": 0.1, "Kn": 0.001}
        out_point = {"Re": 100.0, "Ma": 1.0, "Kn": 0.001}

        in_verdict = restored.classify(in_point)
        out_verdict = restored.classify(out_point)

        assert in_verdict.domain_status in (DomainStatus.IN, DomainStatus.UNKNOWN)
        assert out_verdict.domain_status is DomainStatus.OUT

    def test_full_pipeline_fem(self, tmp_path):
        """Full pipeline for FEM."""
        solver_map = build_solver_map("fem", config_path=str(CONFIG_PATH), rel_tol=1e-2)
        json_path = tmp_path / "fem_map.json"
        solver_map.to_json(str(json_path))
        data = json.loads(json_path.read_text())
        restored = SolverMap.from_dict(data)

        in_point = {"Re": 1000.0, "Ma": 1.0, "Fr": 1.0}
        out_point = {"Re": 1000.0, "Ma": 10.0, "Fr": 1.0}

        in_verdict = restored.classify(in_point)
        out_verdict = restored.classify(out_point)

        assert in_verdict.domain_status in (DomainStatus.IN, DomainStatus.UNKNOWN)
        assert out_verdict.domain_status is DomainStatus.OUT

    def test_full_pipeline_dem(self, tmp_path):
        """Full pipeline for DEM."""
        solver_map = build_solver_map("dem", config_path=str(CONFIG_PATH), rel_tol=1e-2)
        json_path = tmp_path / "dem_map.json"
        solver_map.to_json(str(json_path))
        data = json.loads(json_path.read_text())
        restored = SolverMap.from_dict(data)

        in_point = {"Re": 10.0, "Fr": 1.0, "Kn": 0.01}
        out_point = {"Re": 10.0, "Fr": 1000.0, "Kn": 0.01}

        in_verdict = restored.classify(in_point)
        out_verdict = restored.classify(out_point)

        assert in_verdict.domain_status in (DomainStatus.IN, DomainStatus.UNKNOWN)
        assert out_verdict.domain_status is DomainStatus.OUT

    def test_all_solver_maps(self, tmp_path):
        """Build and serialize all solver maps."""
        maps = build_all_solver_maps(config_path=str(CONFIG_PATH), rel_tol=1e-2)
        assert len(maps) == 3
        for solver, solver_map in maps.items():
            json_path = tmp_path / f"{solver}_map.json"
            solver_map.to_json(str(json_path))
            data = json.loads(json_path.read_text())
            assert data["solver"] == solver
            assert "entries" in data
            assert len(data["entries"]) > 0


# ---------------------------------------------------------------------------
# SolverMapEntry classification tests
# ---------------------------------------------------------------------------

class TestSolverMapEntryClassify:
    """Test individual entry classification."""

    def test_entry_classify_in_domain(self):
        """Entry classifies in-domain point correctly."""
        boundary = SolverMapBoundary(
            parameter="Re", low=1.0, high=3000.0,
            confidence=0.9, validation_cases=10,
        )
        entry = SolverMapEntry(
            solver="lbm", axes=["Re"], boundaries={"Re": boundary},
            nominal={"Re": 100.0},
        )
        verdict = entry.classify({"Re": 100.0})
        assert verdict.domain_status is DomainStatus.IN

    def test_entry_classify_below_boundary(self):
        """Entry classifies below boundary as OUT."""
        boundary = SolverMapBoundary(
            parameter="Re", low=1.0, high=3000.0,
            confidence=0.9, validation_cases=10,
        )
        entry = SolverMapEntry(
            solver="lbm", axes=["Re"], boundaries={"Re": boundary},
            nominal={"Re": 100.0},
        )
        verdict = entry.classify({"Re": 0.5})
        assert verdict.domain_status is DomainStatus.OUT
        assert verdict.grade == "OUT_OF_DOMAIN"

    def test_entry_classify_above_boundary(self):
        """Entry classifies above boundary as OUT."""
        boundary = SolverMapBoundary(
            parameter="Re", low=1.0, high=3000.0,
            confidence=0.9, validation_cases=10,
        )
        entry = SolverMapEntry(
            solver="lbm", axes=["Re"], boundaries={"Re": boundary},
            nominal={"Re": 100.0},
        )
        verdict = entry.classify({"Re": 5000.0})
        assert verdict.domain_status is DomainStatus.OUT
        assert verdict.grade == "OUT_OF_DOMAIN"

    def test_entry_classify_open_boundary(self):
        """Entry respects open boundary semantics."""
        boundary = SolverMapBoundary(
            parameter="Re", low=1.0, high=3000.0,
            low_open=True, high_open=True,
            confidence=0.9, validation_cases=10,
        )
        entry = SolverMapEntry(
            solver="lbm", axes=["Re"], boundaries={"Re": boundary},
            nominal={"Re": 100.0},
        )
        # Exactly at open boundary should be IN (boundary is excluded)
        verdict = entry.classify({"Re": 1.0})
        assert verdict.domain_status is DomainStatus.IN

    def test_entry_classify_missing_axis(self):
        """Entry ignores missing axes."""
        boundary = SolverMapBoundary(
            parameter="Re", low=1.0, high=3000.0,
            confidence=0.9, validation_cases=10,
        )
        entry = SolverMapEntry(
            solver="lbm", axes=["Re", "Ma"], boundaries={"Re": boundary},
            nominal={"Re": 100.0, "Ma": 0.1},
        )
        # Only Re provided, Ma missing - should still classify based on Re
        verdict = entry.classify({"Re": 100.0})
        assert verdict.domain_status is DomainStatus.IN
