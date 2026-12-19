"""Software contract checks using actual pytest subprocesses; not physics tests."""
from scripts import n09_ac8_evidence as evidence
import pytest
import subprocess


def _git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def _commit(root):
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "test@example.invalid")
    _git(root, "config", "user.name", "Evidence Test")
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "fixture")
    return _git(root, "rev-parse", "HEAD")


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
    commit = _commit(tmp_path)
    monkeypatch.setattr(evidence, "TEST_MODULES", ("tests/test_case.py",))
    monkeypatch.setattr(evidence, "MIN_TESTS", minimum)
    result = evidence.run_ac8(tmp_path, tmp_path / "runs")
    assert result["AC8_status"] == expected
    assert result["AC8_pass"] is (expected == "PASS")
    assert result["AC8_total_tests"] == total
    assert result["AC8_source_bound"] is True
    assert result["AC8_source_before"]["commit"] == commit
    assert set(result["AC8_sha256"]) == {"pytest.log", "pytest.xml"}
    assert (tmp_path / "runs" / result["AC8_evidence_dir"] / "pytest.log").is_file()


def test_absent_module(tmp_path, monkeypatch):
    (tmp_path / "README").write_text("fixture")
    _commit(tmp_path)
    monkeypatch.setattr(evidence, "TEST_MODULES", ("tests/test_absent.py",))
    result = evidence.run_ac8(tmp_path, tmp_path / "runs")
    assert result["AC8_pass"] is False
    assert result["AC8_status"] == "WITHHELD"
    assert result["AC8_returncode"] is None


@pytest.mark.parametrize("scenario", ["no_git", "dirty_test", "untracked_source", "changes_during_run"])
def test_source_provenance(tmp_path, monkeypatch, scenario):
    (tmp_path / "tests").mkdir()
    case = tmp_path / "tests/test_case.py"
    body = "def test_ok(): assert True\n"
    if scenario == "changes_during_run":
        body = ("from pathlib import Path\n"
                "def test_ok():\n"
                "    Path(__file__).write_text('# changed during test')\n")
    case.write_text(body)
    if scenario != "no_git":
        _commit(tmp_path)
    if scenario == "dirty_test":
        case.write_text(body + "# uncommitted\n")
    if scenario == "untracked_source":
        (tmp_path / "src").mkdir()
        (tmp_path / "src/extra.py").write_text("value = 1\n")
    monkeypatch.setattr(evidence, "TEST_MODULES", ("tests/test_case.py",))
    monkeypatch.setattr(evidence, "MIN_TESTS", 1)
    result = evidence.run_ac8(tmp_path, tmp_path / "runs")
    assert result["AC8_pass"] is False
    assert result["AC8_status"] == "WITHHELD"
    assert result["AC8_source_bound"] is False
    if scenario == "changes_during_run":
        assert result["AC8_returncode"] == 0
        assert result["AC8_source_after"]["changes"]
    else:
        assert result["AC8_returncode"] is None
