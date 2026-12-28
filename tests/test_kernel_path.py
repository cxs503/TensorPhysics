"""Tests for the kernel-path probe (W1-AG-10).

Positive control: on this machine (fast libraries installed) the probe
reports the accelerated path and the assertion passes for both matrix
architectures.  Negative control: forcing the fallback path (parameter or
environment variable) must make the assertion fail -- a fallback path can
never satisfy the expectation.
"""

from __future__ import annotations

import platform

import pytest

from tensorphysics import kernel_path
from tensorphysics.kernel_path import (
    FALLBACK_PATH_TOKENS,
    assert_kernel_paths,
    expected_path,
    normalize_arch,
    probe_kernel_paths,
)


def test_probe_reports_nonempty_paths_for_at_least_two_kernels() -> None:
    probe = probe_kernel_paths()
    assert isinstance(probe, dict)
    assert len(probe) >= 2
    for kernel, path in probe.items():
        assert isinstance(path, str) and path.strip(), kernel


def test_probe_matches_expected_on_this_machine() -> None:
    arch = normalize_arch(platform.machine())
    actual = assert_kernel_paths(arch)
    assert actual == expected_path(arch)


@pytest.mark.parametrize("arch", ["x86-64", "arm64"])
def test_expected_paths_are_accelerated_paths(arch: str) -> None:
    expected = expected_path(arch)
    assert set(expected) == set(kernel_path.KERNELS)
    for kernel, path in expected.items():
        assert path.strip(), kernel
        lowered = path.lower()
        assert not any(token in lowered for token in FALLBACK_PATH_TOKENS), (
            f"expected path for {kernel!r} names a fallback path: {path!r}"
        )


def test_fallback_cannot_satisfy_expectation_parameter() -> None:
    """Negative control: forced fallback must fail the assertion."""
    for arch in ("x86-64", "arm64"):
        with pytest.raises(AssertionError):
            assert_kernel_paths(arch, force_fallback=True)


def test_fallback_cannot_satisfy_expectation_env(monkeypatch) -> None:
    """Negative control: the environment-variable fault injection must fail."""
    monkeypatch.setenv(kernel_path._FORCE_FALLBACK_ENV, "1")
    probe = probe_kernel_paths()
    for kernel, (_fast, fallback) in kernel_path.KERNELS.items():
        assert probe[kernel] == fallback
    with pytest.raises(AssertionError):
        assert_kernel_paths("x86-64")


def test_fallback_token_in_reported_path_is_rejected(monkeypatch) -> None:
    """Even a mismatch-free record fails when a path names a fallback token."""
    monkeypatch.setitem(
        kernel_path._ACTUALS,
        "generalized_eigenvalue",
        lambda: "scalar_reference",
    )
    # Make the expectation match the (bad) reported value so only the
    # token check can catch it.
    monkeypatch.setitem(
        kernel_path.KERNELS,
        "generalized_eigenvalue",
        ("scalar_reference", "numpy_eigh_fallback"),
    )
    with pytest.raises(AssertionError, match="fallback path"):
        assert_kernel_paths("x86-64")


def test_empty_architecture_is_rejected() -> None:
    with pytest.raises(ValueError):
        normalize_arch("")
    with pytest.raises(ValueError):
        expected_path("   ")


@pytest.mark.parametrize(
    ("machine", "arch"),
    [
        ("x86_64", "x86-64"),
        ("amd64", "x86-64"),
        ("aarch64", "arm64"),
        ("arm64", "arm64"),
    ],
)
def test_normalize_arch(machine: str, arch: str) -> None:
    assert normalize_arch(machine) == arch
