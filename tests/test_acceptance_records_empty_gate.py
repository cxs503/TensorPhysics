"""Execute the real census CLI against missing or unusable evidence trees."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_acceptance_records.py"


def _run(root, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root), *args],
        capture_output=True, text=True, check=False,
    )


@pytest.mark.parametrize("layout", ["missing-root", "empty-root", "empty-docs"])
def test_empty_evidence_gate_fails_closed(tmp_path, layout):
    root = tmp_path / "evidence"
    if layout == "empty-root":
        root.mkdir()
    elif layout == "empty-docs":
        (root / "docs").mkdir(parents=True)
    out = tmp_path / "report.json"
    result = _run(root, "--fail-on-unsealed", "--quiet", "--json-out", str(out))
    report = json.loads(out.read_text())
    assert report["n_records"] == 0
    assert report["verdict"] == "no records"
    assert result.returncode == 1
    assert report["all_sealed"] is False
    assert "FAIL (no records)" in result.stdout


def test_report_only_still_reports_empty_without_gating(tmp_path):
    out = tmp_path / "report.json"
    result = _run(tmp_path / "missing", "--json-out", str(out))
    report = json.loads(out.read_text())
    assert result.returncode == 0
    assert report["verdict"] == "no records"
    assert report["all_sealed"] is False


def test_malformed_record_remains_a_gate_failure(tmp_path):
    record = tmp_path / "docs" / "m1" / "outputs" / "acceptance_criteria.json"
    record.parent.mkdir(parents=True)
    record.write_text("{invalid json", encoding="utf-8")
    result = _run(tmp_path, "--fail-on-unsealed", "--quiet")
    assert result.returncode == 1
    assert "FAIL (unsealed records present)" in result.stdout
