"""Software contract checks using actual pytest subprocesses; not physics tests."""
from scripts import n09_ac8_evidence as evidence
import pytest


@pytest.mark.parametrize("body,minimum,expected,total", [
    ("def test_ok(): assert 1 + 1 == 2\n", 1, "PASS", 1),
    ("def test_bad(): assert False\n", 1, "FAIL", 1),
    ("import pytest\n@pytest.mark.skip(reason='missing')\ndef test_missing(): pass\n", 1, "WITHHELD", 1),
    ("def test_ok(): assert True\n", 2, "WITHHELD", 1),
    ("# no tests\n", 1, "FAIL", 0),
])
def test_actual_subprocess(tmp_path, monkeypatch, body, minimum, expected, total):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_case.py").write_text(body)
    monkeypatch.setattr(evidence, "TEST_MODULES", ("tests/test_case.py",))
    monkeypatch.setattr(evidence, "MIN_TESTS", minimum)
    result = evidence.run_ac8(tmp_path, tmp_path / "runs")
    assert result["AC8_status"] == expected
    assert result["AC8_pass"] is (expected == "PASS")
    assert result["AC8_total_tests"] == total
    assert set(result["AC8_sha256"]) == {"pytest.log", "pytest.xml"}
    assert (tmp_path / "runs" / result["AC8_evidence_dir"] / "pytest.log").is_file()


def test_absent_module(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence, "TEST_MODULES", ("tests/test_absent.py",))
    result = evidence.run_ac8(tmp_path, tmp_path / "runs")
    assert result["AC8_pass"] is False
    assert result["AC8_returncode"] != 0
