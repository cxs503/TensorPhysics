"""Tests for evidence_redundancy module."""

import json
import os
import tempfile
from pathlib import Path

import pytest

from tensorphysics.evidence_redundancy import (
    AuditResult,
    ClusterStats,
    EvidenceRecord,
    compute_cluster_statistics,
    compute_intra_cluster_correlation,
    compute_n_eff,
    compute_pareto,
    extract_records_from_markdown,
    find_overconsumed_anchors,
    format_report,
    load_campaign_reports,
    run_audit,
    save_audit_result,
)


class TestEvidenceRecord:
    """Test EvidenceRecord dataclass."""

    def test_is_pass_true(self):
        record = EvidenceRecord(
            filename="test.json",
            mission_id=1,
            scenario="test",
            criterion_id="C1",
            verdict="PASS",
            reference_anchor="anchor1",
            case_geometry="case1",
            error_value="0.5%",
        )
        assert record.is_pass is True

    def test_is_pass_false(self):
        record = EvidenceRecord(
            filename="test.json",
            mission_id=1,
            scenario="test",
            criterion_id="C1",
            verdict="FAIL",
            reference_anchor="anchor1",
            case_geometry="case1",
            error_value="0.5%",
        )
        assert record.is_pass is False

    def test_error_float(self):
        record = EvidenceRecord(
            filename="test.json",
            mission_id=1,
            scenario="test",
            criterion_id="C1",
            verdict="PASS",
            reference_anchor="anchor1",
            case_geometry="case1",
            error_value="3.14%",
        )
        assert record.error_float == pytest.approx(3.14)

    def test_error_float_none(self):
        record = EvidenceRecord(
            filename="test.json",
            mission_id=1,
            scenario="test",
            criterion_id="C1",
            verdict="PASS",
            reference_anchor="anchor1",
            case_geometry="case1",
            error_value="",
        )
        assert record.error_float is None


class TestExtractRecords:
    """Test record extraction from markdown."""

    def test_extract_section6(self):
        """Test extraction from Section 6 error assessment table."""
        md = """
## 6. 误差判定（逐项，是否 <3 %）

| 量 | 基准 | 本面误差 | <3 % ? |
|---|---|---|---|
| Bretschneider m₀ | 闭式 H_s²/16 | 0.0367 % | 是 |
| Bretschneider m₁ | 闭式 (A/4)B^(−3/4)Γ(3/4) | 0.288 % | 是 |

**判据汇总**：

- `C1_bretschneider_m0_le_0p1pct`: **PASS**
- `C2_monochromatic_Hs_le_0p5pct`: **PASS**
"""
        records = extract_records_from_markdown(md, "test.json", 1, "test_scenario")
        assert len(records) >= 2
        assert records[0].criterion_id == "C1_bretschneider_m0_le_0p1pct"
        assert records[0].verdict == "PASS"
        assert records[0].reference_anchor == "闭式 H_s²/16"

    def test_extract_criteria_summary(self):
        """Test extraction from criteria summary."""
        md = """
**判据汇总**：

- `C1_test`: **PASS**
- `C2_test`: **FAIL**
- `C3_test`: **WITHHELD**
"""
        records = extract_records_from_markdown(md, "test.json", 1, "test_scenario")
        assert len(records) >= 3
        assert records[0].criterion_id == "C1_test"
        assert records[0].verdict == "PASS"
        assert records[1].verdict == "FAIL"
        assert records[2].verdict == "WITHHELD"

    def test_extract_empty(self):
        """Test extraction with no criteria."""
        md = "No criteria here."
        records = extract_records_from_markdown(md, "test.json", 1, "test_scenario")
        assert len(records) == 0


class TestClusterStatistics:
    """Test cluster statistics computation."""

    def test_compute_clusters(self):
        """Test cluster computation."""
        records = [
            EvidenceRecord("f1.json", 1, "s1", "C1", "PASS", "anchor1", "case1", "0.5%"),
            EvidenceRecord("f2.json", 2, "s2", "C1", "PASS", "anchor1", "case2", "1.0%"),
            EvidenceRecord("f3.json", 3, "s3", "C1", "FAIL", "anchor1", "case1", "5.0%"),
            EvidenceRecord("f4.json", 4, "s4", "C2", "PASS", "anchor2", "case3", "0.1%"),
        ]
        
        clusters = compute_cluster_statistics(records)
        
        assert len(clusters) == 2
        assert "anchor1" in clusters
        assert "anchor2" in clusters
        
        anchor1 = clusters["anchor1"]
        assert anchor1.total_count == 3
        assert anchor1.pass_count == 2
        assert anchor1.fail_count == 1
        assert len(anchor1.unique_cases) == 2  # case1, case2

    def test_compute_clusters_empty(self):
        """Test cluster computation with no records."""
        clusters = compute_cluster_statistics([])
        assert len(clusters) == 0


class TestIntraClusterCorrelation:
    """Test intra-cluster correlation computation."""

    def test_single_value(self):
        """Test with single value (should return 1.0)."""
        cluster = ClusterStats(
            anchor="test",
            records=[
                EvidenceRecord("f1.json", 1, "s1", "C1", "PASS", "a", "c", "0.5%"),
            ],
        )
        rho = compute_intra_cluster_correlation(cluster)
        assert rho == 1.0

    def test_all_same(self):
        """Test with all same values (should return 0.0)."""
        records = [
            EvidenceRecord("f1.json", 1, "s1", "C1", "PASS", "a", "c", "0.5%"),
            EvidenceRecord("f2.json", 2, "s2", "C1", "PASS", "a", "c2", "0.6%"),
        ]
        cluster = compute_cluster_statistics(records)["a"]
        rho = compute_intra_cluster_correlation(cluster)
        assert rho == 0.0

    def test_mixed_values(self):
        """Test with mixed values."""
        records = [
            EvidenceRecord("f1.json", 1, "s1", "C1", "PASS", "a", "c", "0.5%"),
            EvidenceRecord("f2.json", 2, "s2", "C1", "FAIL", "a", "c2", "5.0%"),
        ]
        cluster = compute_cluster_statistics(records)["a"]
        rho = compute_intra_cluster_correlation(cluster)
        assert 0.0 <= rho <= 1.0


class TestNEff:
    """Test N_eff computation."""

    def test_compute_n_eff(self):
        """Test N_eff computation."""
        records = [
            EvidenceRecord("f1.json", 1, "s1", "C1", "PASS", "anchor1", "c1", "0.5%"),
            EvidenceRecord("f2.json", 2, "s2", "C1", "PASS", "anchor1", "c2", "1.0%"),
        ]
        clusters = compute_cluster_statistics(records)
        
        n_eff = compute_n_eff(clusters)
        assert "anchor1" in n_eff
        assert n_eff["anchor1"] > 0

    def test_n_eff_singleton(self):
        """Test N_eff for singleton cluster."""
        records = [
            EvidenceRecord("f1.json", 1, "s1", "C1", "PASS", "anchor1", "c1", "0.5%"),
        ]
        clusters = compute_cluster_statistics(records)
        
        n_eff = compute_n_eff(clusters)
        assert n_eff["anchor1"] == 1.0


class TestPareto:
    """Test Pareto distribution computation."""

    def test_compute_pareto(self):
        """Test Pareto computation."""
        clusters = {
            "anchor1": ClusterStats(anchor="anchor1", total_count=10),
            "anchor2": ClusterStats(anchor="anchor2", total_count=5),
            "anchor3": ClusterStats(anchor="anchor3", total_count=20),
        }
        
        pareto = compute_pareto(clusters)
        assert len(pareto) == 3
        assert pareto[0] == ("anchor3", 20)
        assert pareto[1] == ("anchor1", 10)
        assert pareto[2] == ("anchor2", 5)


class TestOverconsumed:
    """Test overconsumed anchor detection."""

    def test_find_overconsumed(self):
        """Test overconsumed anchor detection."""
        pareto = [
            ("anchor1", 15),
            ("anchor2", 5),
            ("anchor3", 10),
        ]
        
        overconsumed = find_overconsumed_anchors(pareto, threshold=10)
        assert len(overconsumed) == 2
        assert ("anchor1", 15) in overconsumed
        assert ("anchor3", 10) in overconsumed

    def test_no_overconsumed(self):
        """Test with no overconsumed anchors."""
        pareto = [
            ("anchor1", 5),
            ("anchor2", 3),
        ]
        
        overconsumed = find_overconsumed_anchors(pareto, threshold=10)
        assert len(overconsumed) == 0


class TestRunAudit:
    """Test complete audit run."""

    def test_run_audit_with_data(self):
        """Test audit run with sample data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create sample report
            report = {
                "mission_id": 1,
                "report": {
                    "scenario_key": "test_scenario",
                    "markdown": """
## 6. 误差判定（逐项，是否 <3 %）

| 量 | 基准 | 本面误差 | <3 % ? |
|---|---|---|---|
| Test metric | Reference | 0.5 % | 是 |

**判据汇总**：

- `C1_test`: **PASS**
"""
                }
            }
            
            report_file = Path(tmpdir) / "test.json"
            with open(report_file, 'w') as f:
                json.dump(report, f)
            
            result = run_audit(tmpdir)
            
            assert result.total_records > 0
            assert result.total_pass > 0
            assert len(result.clusters) > 0

    def test_run_audit_empty(self):
        """Test audit run with no data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_audit(tmpdir)
            assert result.total_records == 0
            assert "error" in result.summary


class TestFormatReport:
    """Test report formatting."""

    def test_format_report(self):
        """Test report formatting."""
        records = [
            EvidenceRecord("f1.json", 1, "s1", "C1", "PASS", "anchor1", "c1", "0.5%"),
        ]
        clusters = compute_cluster_statistics(records)
        
        result = AuditResult(
            total_records=1,
            total_pass=1,
            total_fail=0,
            total_withheld=0,
            clusters=clusters,
            anchor_pareto=[("anchor1", 1)],
            overconsumed_anchors=[],
            n_eff_by_anchor={"anchor1": 1.0},
        )
        
        report = format_report(result)
        assert "Evidence Redundancy Audit Report" in report
        assert "Total evidence records analyzed" in report
        assert "anchor1" in report


class TestSaveAuditResult:
    """Test saving audit result."""

    def test_save_audit_result(self):
        """Test saving audit result to files."""
        records = [
            EvidenceRecord("f1.json", 1, "s1", "C1", "PASS", "anchor1", "c1", "0.5%"),
        ]
        clusters = compute_cluster_statistics(records)
        
        result = AuditResult(
            total_records=1,
            total_pass=1,
            total_fail=0,
            total_withheld=0,
            clusters=clusters,
            anchor_pareto=[("anchor1", 1)],
            overconsumed_anchors=[],
            n_eff_by_anchor={"anchor1": 1.0},
        )
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_audit_result(result, tmpdir)
            
            # Check files exist
            assert os.path.exists(os.path.join(tmpdir, "audit_result.json"))
            assert os.path.exists(os.path.join(tmpdir, "audit_report.md"))
            
            # Check JSON content
            with open(os.path.join(tmpdir, "audit_result.json")) as f:
                data = json.load(f)
                assert data["total_records"] == 1
                assert data["total_pass"] == 1
