"""Tests for the CI evidence generator (W1-AG-10).

The generator must emit records that satisfy the TP-CI-ARCH-MATRIX
evidence contract (field set, types, label vocabulary, non-empty
kernel-path mappings, no fallback tokens, probe == expected) and must
refuse to write records with a malformed commit or an unknown
architecture.  All records here are produced by actually running the
generator on this machine -- nothing is hand-written.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATOR = REPO_ROOT / "scripts" / "ci_evidence.py"
COMMIT_RE = __import__("re").compile(r"^[0-9a-fA-F]{7,64}$")
FALLBACK_TOKENS = (
    "scalar",
    "fallback",
    "generic",
    "portable",
    "unvectorised",
    "unvectorized",
)
REQUIRED_FIELDS = (
    "repo",
    "commit",
    "arch",
    "tests_green",
    "label",
    "kernel_path_probe",
    "kernel_path_expected",
)


def _run_generator(tmp_path: Path, *extra: str) -> subprocess.CompletedProcess:
    out = tmp_path / "ci_evidence.json"
    return subprocess.run(
        [
            sys.executable,
            str(GENERATOR),
            "--repo",
            "TensorPhysics",
            "--commit",
            "0123456789abcdef0123456789abcdef01234567",
            "--tests-green",
            "true",
            "--label",
            "run",
            "--workflow",
            "tests.yml",
            "--out",
            str(out),
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )


def _load(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "ci_evidence.json").read_text(encoding="utf-8"))


def test_generator_writes_contract_valid_record(tmp_path: Path) -> None:
    proc = _run_generator(tmp_path)
    assert proc.returncode == 0, proc.stderr
    payload = _load(tmp_path)
    assert payload.get("schema_version") == "1.0.0"
    records = payload.get("records")
    assert isinstance(records, list) and len(records) == 1
    record = records[0]

    for field in REQUIRED_FIELDS:
        assert field in record, field
    assert record["repo"] == "TensorPhysics"
    assert COMMIT_RE.match(record["commit"])
    import platform

    from tensorphysics.kernel_path import normalize_arch

    assert record["arch"] == normalize_arch(platform.machine())
    assert record["tests_green"] is True
    assert record["label"] in ("run", "compile-only")
    assert isinstance(record.get("workflow"), str) and record["workflow"]

    probe = record["kernel_path_probe"]
    expected = record["kernel_path_expected"]
    assert isinstance(probe, dict) and probe
    assert isinstance(expected, dict) and expected
    assert set(probe) == set(expected)
    for kernel in probe:
        assert isinstance(probe[kernel], str) and probe[kernel].strip()
        assert probe[kernel] == expected[kernel], kernel
        for value in (probe[kernel], expected[kernel]):
            lowered = value.lower()
            assert not any(token in lowered for token in FALLBACK_TOKENS), (
                f"kernel {kernel!r} path {value!r} names a fallback path"
            )


def test_generator_rejects_malformed_commit(tmp_path: Path) -> None:
    proc = _run_generator(tmp_path, "--commit", "not-a-sha")
    assert proc.returncode != 0
    assert not (tmp_path / "ci_evidence.json").exists()


def test_generator_rejects_unknown_architecture(tmp_path: Path) -> None:
    proc = _run_generator(tmp_path, "--arch", "riscv64")
    assert proc.returncode != 0
    assert not (tmp_path / "ci_evidence.json").exists()


def test_generator_rejects_arch_mismatch(tmp_path: Path) -> None:
    """Anti-fabrication: a leg may not be labelled with an ISA it did not run on."""
    import platform

    from tensorphysics.kernel_path import normalize_arch

    local = normalize_arch(platform.machine())
    other = "arm64" if local != "arm64" else "x86-64"
    proc = _run_generator(tmp_path, "--arch", other)
    assert proc.returncode != 0
    assert not (tmp_path / "ci_evidence.json").exists()


def test_generator_accepts_matching_arch(tmp_path: Path) -> None:
    import platform

    from tensorphysics.kernel_path import normalize_arch

    local = normalize_arch(platform.machine())
    proc = _run_generator(tmp_path, "--arch", local)
    assert proc.returncode == 0, proc.stderr
    record = _load(tmp_path)["records"][0]
    assert record["arch"] == local


def test_generator_defaults_tests_green_to_false(tmp_path: Path) -> None:
    out = tmp_path / "ci_evidence.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(GENERATOR),
            "--repo",
            "TensorPhysics",
            "--commit",
            "0123456789abcdef0123456789abcdef01234567",
            "--label",
            "run",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    record = json.loads(out.read_text(encoding="utf-8"))["records"][0]
    # An unconfirmed leg is not green: the default must be false.
    assert record["tests_green"] is False


def test_generator_rejects_bad_label(tmp_path: Path) -> None:
    proc = _run_generator(tmp_path, "--label", "pretend")
    assert proc.returncode != 0
