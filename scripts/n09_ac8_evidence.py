"""Execute and retain fresh N09 test evidence (not a scientific verdict)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

# Explicit expanded elastic-foundation regression scope. Keep the historical
# reported 67 as a conservative floor, not as a fabricated measured count.
TEST_MODULES = (
    "tests/test_elastic_foundation_validation.py",
    "tests/test_pasternak_axisym_plate.py",
    "tests/test_winkler_beam_point_benchmark.py",
    "tests/test_p387w2_n07_ice_foundation_tiers.py",
)
MIN_TESTS = 67


# Scope is the code/configuration used by this regression, not generated outputs.
SOURCE_SCOPE = (
    "src", "tests", "scripts", "generate_n09_report.py", "pyproject.toml",
    "setup.py", "setup.cfg", "pytest.ini", "tox.ini", "conftest.py",
    "requirements.txt", "requirements-dev.txt", ".gitmodules",
)


def _source_identity(root: Path) -> dict:
    """Bind the test run to a commit and detect changes in its source scope."""
    git_env = {key: value for key, value in os.environ.items()
               if not key.startswith("GIT_")}

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *args], env=git_env, check=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15,
        ).stdout

    if Path(git("rev-parse", "--show-toplevel").strip()).resolve() != root:
        raise ValueError("AC8 root is not the Git repository root")
    commit = git("rev-parse", "--verify", "HEAD^{commit}").strip()
    status = git("status", "--porcelain=v1", "-z", "--untracked-files=all",
                 "--", *SOURCE_SCOPE)
    # A test supplied from outside version control is not commit-bound evidence.
    git("ls-files", "--error-unmatch", "--", *TEST_MODULES)
    return {"commit": commit, "scope": list(SOURCE_SCOPE),
            "changes": [entry for entry in status.split("\0") if entry]}


def run_ac8(root: Path, run_dir: Path) -> dict:
    """Run all declared modules; never infer PASS from a previous report."""
    root = root.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    evidence = Path(tempfile.mkdtemp(prefix="n09-ac8-", dir=run_dir)).resolve()
    xml_path = evidence / "pytest.xml"
    log_path = evidence / "pytest.log"
    command = [sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "-o",
               "junit_family=xunit2", f"--junitxml={xml_path}", *TEST_MODULES]
    env = os.environ.copy()
    env["PYTEST_ADDOPTS"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(root / "src")
    result = {
        "AC8_pass": False, "AC8_total_tests": None, "AC8_status": "WITHHELD",
        "AC8_command": command, "AC8_modules": list(TEST_MODULES),
        "AC8_evidence_dir": str(evidence.relative_to(run_dir.resolve())),
        "AC8_returncode": None, "AC8_counts": None,
        "AC8_source_before": None, "AC8_source_after": None,
        "AC8_source_bound": False,
    }
    try:
        before = _source_identity(root)
        result["AC8_source_before"] = before
        if before["changes"]:
            result["AC8_error"] = "source scope is dirty before test execution"
            return result
        with log_path.open("wb") as log:
            completed = subprocess.run(command, cwd=root, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, timeout=1800, check=False)
        result["AC8_returncode"] = completed.returncode
        cases = list(ET.parse(xml_path).getroot().iter("testcase"))
        counts = {kind: sum(case.find(kind) is not None for case in cases)
                  for kind in ("failure", "error", "skipped")}
        counts["passed"] = sum(not any(case.find(kind) is not None for kind in
                                       ("failure", "error", "skipped")) for case in cases)
        result["AC8_total_tests"] = len(cases)
        result["AC8_counts"] = counts
        # pytest's xunit2 classname includes the module and optional test class.
        represented = set()
        for case in cases:
            classname = case.get("classname", "").split(".")
            represented.update(classname)
        missing = [module for module in TEST_MODULES if Path(module).stem not in represented]
        result["AC8_missing_modules"] = missing
        if completed.returncode != 0 or counts["failure"] or counts["error"]:
            result["AC8_status"] = "FAIL"
        after = _source_identity(root)
        result["AC8_source_after"] = after
        result["AC8_source_bound"] = (before == after and not after["changes"])
        if not result["AC8_source_bound"]:
            result["AC8_error"] = "source identity changed during test execution"
        elif (result["AC8_status"] != "FAIL" and not missing
              and not counts["skipped"] and counts["passed"] >= MIN_TESTS):
            result["AC8_status"] = "PASS"
            result["AC8_pass"] = True
    except (OSError, subprocess.SubprocessError, ET.ParseError, ValueError) as exc:
        result["AC8_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["AC8_sha256"] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (log_path, xml_path) if path.is_file()
        }
    return result
