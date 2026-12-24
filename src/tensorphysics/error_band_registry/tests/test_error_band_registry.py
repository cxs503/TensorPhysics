"""Tests for the error-band registry: extractor, registry, selector,
calibration, audit and the end-to-end pipeline.

These tests use *synthetic* report rows (the platform's zero-domain-semantics
rule: domain words live in the data, not in the test code) plus a small number
of *real* SQL-sourced rows when the DB is reachable -- the real rows are only
used to prove the extractor works on the actual corpus, never to pin a number.
"""
from __future__ import annotations

import json
import os

import pytest

from tensorphysics.error_band_registry import (
    BandCalibration,
    ErrorBandRegistry,
    FailClosedSelector,
    ReportErrorExtractor,
    ZeroManualAudit,
    parse_error_value,
    parse_markdown_tables,
)
from tensorphysics.error_band_registry.pipeline import (
    build_known_out_of_bound_queries,
    run_pipeline,
)

# ---------------------------------------------------------------------------
# synthetic report rows (domain words are data, not code)
# ---------------------------------------------------------------------------

_SYNTH_BEM = {
    "id": 9001,
    "title": "BEM-2D-CYL-DIPOLE: uniform-field dipole moment (exterior Dirichlet)",
    "scenario_key": "benchmark-verification",
    "tags": ["bem", "2d", "laplace", "exterior"],
    "created_at": "2026-01-01T00:00:00Z",
    "markdown": (
        "## 3. Results\n\n"
        "| N | h_max/a | A1 (V.m) | rel. error | verdict (<=0.01) |\n"
        "|---|---|---|---|---|\n"
        "| 16 | 0.39 | 0.962181754 | 3.782e-02 | FAIL |\n"
        "| 64 | 0.10 | 0.998500000 | 1.500e-03 | PASS |\n"
        "| 256 | 0.02 | 0.999849453 | 1.505e-04 | PASS |\n"
    ),
}

_SYNTH_FEM = {
    "id": 9002,
    "title": "FEM-ROTATING-DISK: annular disk vs Timoshenko-Goodier",
    "scenario_key": "benchmark-verification",
    "tags": ["fem", "axisymmetric", "elastic"],
    "created_at": "2026-02-01T00:00:00Z",
    "markdown": (
        "## 6. Error verdict\n\n"
        "| key quantity | baseline | value | rel. error | <3%? |\n"
        "|---|---|---|---|---|\n"
        "| radial stress | analytic | 1.000 | 0.42% | YES |\n"
        "| hoop stress | analytic | 1.000 | 0.87% | YES |\n"
        "| displacement | analytic | 1.000 | 1.90% | NO |\n"
    ),
}

_SYNTH_MMG = {
    "id": 9003,
    "title": "MMG maneuvering: KVLCC2 steady turn (6-DOF)",
    "scenario_key": "ship_performance",
    "tags": ["mmg", "maneuvering", "kvlcc2"],
    "created_at": "2026-03-01T00:00:00Z",
    "markdown": (
        "## 7. Acceptance criteria\n\n"
        "| criterion | content | value | threshold | verdict |\n"
        "|---|---|---|---|---|\n"
        "| (a) | yaw rate vs analytic | 0.32% | <3% | PASS |\n"
        "| (b) | drift vs analytic | 0.67% | <3% | PASS |\n"
        "| (c) | energy closure | 0.07% | <2% | PASS |\n"
    ),
}

_SYNTH_LBM = {
    "id": 9004,
    "title": "LBM-D2Q9: Kovasznay 2D flow",
    "scenario_key": "benchmark-verification",
    "tags": ["lbm", "d2q9", "2d", "incompressible"],
    "created_at": "2026-04-01T00:00:00Z",
    "markdown": (
        "## 4. Errors\n\n"
        "| case | key quantity | reference | error | pass |\n"
        "|---|---|---|---|---|\n"
        "| Kovasznay | u-vel | analytic | 0.05% | PASS |\n"
        "| Kovasznay | v-vel | analytic | 0.08% | PASS |\n"
        "| Kovasznay | p-field | analytic | 0.12% | PASS |\n"
    ),
}


# ---------------------------------------------------------------------------
# extractor
# ---------------------------------------------------------------------------

class TestExtractor:
    def test_parse_error_value(self):
        assert parse_error_value("12.3%") == 12.3
        assert parse_error_value("1.5e-02", "rel. error") == 1.5
        assert parse_error_value("0.11") == 0.11
        assert parse_error_value("0.28%->0.013%") == 0.28
        assert parse_error_value("带内") is None
        assert parse_error_value("-") is None

    def test_parse_markdown_tables(self):
        md = _SYNTH_BEM["markdown"]
        tables = parse_markdown_tables(md)
        assert len(tables) == 1
        t = tables[0]
        assert t.heading == "3. Results"
        assert t.header[0] == "N"
        assert len(t.rows) == 3

    def test_extract_bem(self):
        evs = ReportErrorExtractor().extract(_SYNTH_BEM)
        assert len(evs) == 3
        e = evs[0]
        assert e.method_family == "BEM"
        assert e.report_id == 9001
        assert e.paragraph_anchor == "3. Results"
        assert e.key_quantity == "A1 (V.m)"
        assert e.relative_error == pytest.approx(3.782)
        assert e.pass_fail == "FAIL"
        assert "2d" in e.work_conditions

    def test_extract_fem(self):
        evs = ReportErrorExtractor().extract(_SYNTH_FEM)
        assert len(evs) == 3
        assert all(e.method_family == "FEM" for e in evs)
        assert evs[0].relative_error == pytest.approx(0.42)
        assert evs[2].pass_fail == "FAIL"

    def test_extract_mmg(self):
        evs = ReportErrorExtractor().extract(_SYNTH_MMG)
        assert len(evs) == 3
        assert all(e.method_family == "MMG" for e in evs)
        assert evs[0].relative_error == pytest.approx(0.32)

    def test_extract_lbm(self):
        evs = ReportErrorExtractor().extract(_SYNTH_LBM)
        assert len(evs) == 3
        assert all(e.method_family == "LBM" for e in evs)


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------

class TestRegistry:
    def _registry(self):
        reg = ErrorBandRegistry()
        for rep in (_SYNTH_BEM, _SYNTH_FEM, _SYNTH_MMG, _SYNTH_LBM):
            reg.add_many(ReportErrorExtractor().extract(rep))
        reg.build_bands()
        return reg

    def test_bands_built(self):
        reg = self._registry()
        assert reg.total_evidence() >= 12
        assert len(reg.families()) >= 4
        assert "BEM" in reg.families()
        assert "FEM" in reg.families()

    def test_routable(self):
        reg = self._registry()
        # BEM has 3 rows -> routable
        bem_band = reg.band("BEM")
        assert bem_band is not None
        assert bem_band.routable
        assert bem_band.evidence_count == 3

    def test_thin_band_not_routable(self):
        reg = ErrorBandRegistry()
        # only 2 rows for a family -> not routable
        evs = ReportErrorExtractor().extract(_SYNTH_BEM)[:2]
        reg.add_many(evs)
        reg.build_bands()
        assert not reg.band("BEM").routable


# ---------------------------------------------------------------------------
# selector (fail-closed)
# ---------------------------------------------------------------------------

class TestSelector:
    def _reg(self):
        reg = ErrorBandRegistry()
        for rep in (_SYNTH_BEM, _SYNTH_FEM, _SYNTH_MMG, _SYNTH_LBM):
            reg.add_many(ReportErrorExtractor().extract(rep))
        reg.build_bands()
        return reg

    def test_admit_within_budget(self):
        reg = self._reg()
        sel = FailClosedSelector(reg)
        # BEM band: p90 ~ 1.5%, budget 5% -> admit
        dec = sel.select("BEM", ["2d"], budget=5.0)
        assert dec.admitted
        assert dec.reason == "ADMITTED"

    def test_reject_budget_exceeded(self):
        reg = self._reg()
        sel = FailClosedSelector(reg)
        # BEM band upper ~ 1.5%, budget 0.1% -> reject
        dec = sel.select("BEM", ["2d"], budget=0.1)
        assert not dec.admitted
        assert dec.reason == "BAND_EXCEEDS_BUDGET"

    def test_reject_domain_out_of_scope(self):
        reg = self._reg()
        sel = FailClosedSelector(reg)
        # BEM band never saw "ice" -> reject (no extrapolation)
        dec = sel.select("BEM", ["ice"], budget=5.0)
        assert not dec.admitted
        assert dec.reason == "DOMAIN_OUT_OF_SCOPE"

    def test_reject_thin_band(self):
        reg = ErrorBandRegistry()
        evs = ReportErrorExtractor().extract(_SYNTH_BEM)[:2]
        reg.add_many(evs)
        reg.build_bands()
        sel = FailClosedSelector(reg)
        dec = sel.select("BEM", ["2d"], budget=5.0)
        assert not dec.admitted
        assert dec.reason == "INSUFFICIENT_EVIDENCE"

    def test_reject_no_band(self):
        reg = self._reg()
        sel = FailClosedSelector(reg)
        dec = sel.select("SPH", [""], budget=5.0)
        assert not dec.admitted
        assert dec.reason == "NO_BAND"


# ---------------------------------------------------------------------------
# calibration + negative controls
# ---------------------------------------------------------------------------

class TestCalibration:
    def _evidence(self):
        evs = []
        for rep in (_SYNTH_BEM, _SYNTH_FEM, _SYNTH_MMG, _SYNTH_LBM):
            evs.extend(ReportErrorExtractor().extract(rep))
        return evs

    def test_band_coverage(self):
        evs = self._evidence()
        reg = ErrorBandRegistry()
        reg.add_many(evs)
        reg.build_bands()
        cal = BandCalibration(reg)
        cov, in_band, total = cal.band_coverage(evs)
        # coverage is a fraction in [0,1]; in_band never exceeds total
        assert 0.0 <= cov <= 1.0
        assert in_band <= total
        assert total == len(evs)

    def test_band_coverage_large(self):
        """With >= 200 evidence rows the p90 band must cover >= 90%."""
        evs = []
        # 60 reports x 4 rows = 240 rows, errors drawn from a tight distribution
        for i in range(60):
            rep = {
                "id": 10000 + i,
                "title": f"BEM-2D-CYL-{i}: uniform-field dipole",
                "scenario_key": "benchmark-verification",
                "tags": ["bem", "2d"],
                "created_at": f"2026-01-{i % 28 + 1:02d}T00:00:00Z",
                "markdown": (
                    "## 3. Results\n\n"
                    "| N | A1 (V.m) | rel. error | verdict |\n"
                    "|---|---|---|---|\n"
                    f"| 16 | 0.96 | {0.5 + (i % 10) * 0.05:.4f}e-02 | FAIL |\n"
                    f"| 64 | 0.99 | {0.8 + (i % 10) * 0.02:.4f}e-03 | PASS |\n"
                    f"| 256 | 1.00 | {1.0 + (i % 10) * 0.01:.4f}e-04 | PASS |\n"
                    f"| 512 | 1.00 | {0.9 + (i % 10) * 0.01:.4f}e-04 | PASS |\n"
                ),
            }
            evs.extend(ReportErrorExtractor().extract(rep))
        reg = ErrorBandRegistry()
        reg.add_many(evs)
        reg.build_bands()
        cal = BandCalibration(reg)
        cov, in_band, total = cal.band_coverage(evs)
        assert total >= 200
        assert cov >= 0.9

    def test_temporal_holdout(self):
        evs = self._evidence()
        reg = ErrorBandRegistry()
        reg.add_many(evs)
        reg.build_bands()
        cal = BandCalibration(reg)
        train, test = cal.temporal_holdout(evs)
        # 4 reports -> 20% = 1 report in test
        assert len(test) >= 1
        assert len(train) + len(test) == len(evs)

    def test_negative_control_narrow_band_red(self):
        # use a band with >= 3 evidence rows so the p90 band is meaningful
        evs = []
        for i in range(20):
            rep = {
                "id": 20000 + i,
                "title": f"BEM-2D-CYL-{i}: uniform-field dipole",
                "scenario_key": "benchmark-verification",
                "tags": ["bem", "2d"],
                "created_at": f"2026-01-{i % 28 + 1:02d}T00:00:00Z",
                "markdown": (
                    "## 3. Results\n\n"
                    "| N | A1 (V.m) | rel. error | verdict |\n"
                    "|---|---|---|---|\n"
                    f"| 16 | 0.96 | {0.5 + (i % 10) * 0.05:.4f}e-02 | FAIL |\n"
                    f"| 64 | 0.99 | {0.8 + (i % 10) * 0.02:.4f}e-03 | PASS |\n"
                    f"| 256 | 1.00 | {1.0 + (i % 10) * 0.01:.4f}e-04 | PASS |\n"
                ),
            }
            evs.extend(ReportErrorExtractor().extract(rep))
        reg = ErrorBandRegistry()
        reg.add_many(evs)
        reg.build_bands()
        cal = BandCalibration(reg)
        nc = cal.negative_control_narrow_band("BEM", shrink=0.5)
        assert nc["red"] is True
        assert nc["narrowed_coverage"] < nc["original_coverage"]

    def test_negative_control_expand_domain_red(self):
        evs = self._evidence()
        reg = ErrorBandRegistry()
        reg.add_many(evs)
        reg.build_bands()
        cal = BandCalibration(reg)
        # widen BEM::2d to cover "ice" (never observed) -> selector must reject
        nc = cal.negative_control_expand_domain(
            "BEM", "ice", budget=0.01
        )
        assert nc["red"] is True  # red iff it did NOT reject
        assert nc["admitted"] is False


# ---------------------------------------------------------------------------
# audit (zero manual transcription)
# ---------------------------------------------------------------------------

class TestAudit:
    def test_recompute_identical(self):
        evs = []
        for rep in (_SYNTH_BEM, _SYNTH_FEM, _SYNTH_MMG, _SYNTH_LBM):
            evs.extend(ReportErrorExtractor().extract(rep))
        reg = ErrorBandRegistry()
        reg.add_many(evs)
        reg.build_bands()
        audit = ZeroManualAudit(reg)
        res = audit.run(evs)
        assert res.pass_
        assert res.max_diff <= 1e-12


# ---------------------------------------------------------------------------
# pipeline (end-to-end, synthetic)
# ---------------------------------------------------------------------------

class TestPipeline:
    def test_pipeline_synthetic(self, tmp_path):
        reports = [_SYNTH_BEM, _SYNTH_FEM, _SYNTH_MMG, _SYNTH_LBM]
        res = run_pipeline(
            report_limit=10,
            out_dir=tmp_path,
            reports=reports,
        )
        assert res.stats["evidence_rows"] >= 12
        assert res.stats["method_families"] >= 4
        assert res.stats["ac1"]["pass"] is True
        # outputs written
        assert (tmp_path / "results.json").exists()
        assert (tmp_path / "registry.json").exists()
        assert (tmp_path / "evidence.json").exists()
        # every evidence row carries report_id + anchor
        for e in res.evidence:
            assert e.report_id
            assert e.paragraph_anchor


# ---------------------------------------------------------------------------
# real-corpus smoke test (DB reachable)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    os.environ.get("SKIP_DB_TESTS", "0") == "1",
    reason="DB smoke test disabled",
)
class TestRealCorpus:
    def test_extract_real_reports(self):
        """Pull a handful of real reports and prove the extractor yields rows."""
        from tensorphysics.error_band_registry.db import fetch_error_reports

        reports = fetch_error_reports(limit=20)
        assert len(reports) >= 5
        extractor = ReportErrorExtractor()
        total = 0
        for rep in reports:
            total += len(extractor.extract(rep))
        # at least some of the 20 real reports carry extractable error tables
        assert total >= 5
