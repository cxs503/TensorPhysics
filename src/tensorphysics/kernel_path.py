"""Kernel-path probe for the two-architecture CI matrix (W1-AG-10).

This module reports, for each probed kernel, which implementation path is
actually taken at run time on the current machine, and which path is
*expected* on a given instruction-set architecture.

Design contract (mirrors the TP-CI-ARCH-MATRIX evidence contract):

* ``expected_path(arch)`` always names the accelerated (library-backed,
  vectorised) path for every probed kernel.  A scalar or fallback path can
  therefore never satisfy the expectation: if a compile-time or packaging
  regression on a non-x86 toolchain silently drops the fast library, the
  probe reports the fallback path, the assertion fails, and CI turns red
  instead of the regression surfacing only as a timing anomaly.
* Fallback path names deliberately contain a fallback token from
  ``FALLBACK_PATH_TOKENS`` (the same token list the TensorBench workload
  uses), so even a hand-edited evidence record that "expects" the fallback
  is rejected by the contract validator.

Probed kernels (each has an explicit fast/fallback branch in the source):

* ``generalized_eigenvalue`` --
  ``tensorphysics.structural_dynamics.nonlinear_shaft_torsion.solve_generalized_eigenvalue``
  (branch on the module-level ``HAS_SCIPY`` flag: ``scipy.linalg.eigh``
  fast path vs. a pure-numpy diagonalisation fallback).
* ``inverse_gaussian_cdf`` --
  ``tensorphysics.window_engine.mc._inverse_gaussian_cdf_scalar``
  (branch on ``from scipy.stats import invgauss`` at call time:
  ``scipy.stats.invgauss.cdf`` fast path vs. a normal-approximation
  fallback).

Fault injection for the negative control: set the environment variable
``TP_KERNEL_PATH_FORCE_FALLBACK=1`` (or pass ``force_fallback=True``) to
make the probe report the fallback path for every kernel, simulating a
machine where the fast library is unavailable.  The assertion must fail
under that condition -- that is the whole point of the probe.
"""

from __future__ import annotations

import importlib.util
import os
import platform
from typing import Dict, Mapping

__all__ = [
    "FALLBACK_PATH_TOKENS",
    "KNOWN_ARCHS",
    "KERNELS",
    "assert_kernel_paths",
    "expected_path",
    "normalize_arch",
    "probe_kernel_paths",
]

# Same token list as the TP-CI-ARCH-MATRIX workload configuration.
FALLBACK_PATH_TOKENS = (
    "scalar",
    "fallback",
    "generic",
    "portable",
    "unvectorised",
    "unvectorized",
)

# Instruction-set families the CI matrix covers.
KNOWN_ARCHS = ("x86-64", "arm64")

# kernel name -> (fast path label, fallback path label)
KERNELS: Dict[str, tuple] = {
    "generalized_eigenvalue": ("scipy_eigh", "numpy_eigh_fallback"),
    "inverse_gaussian_cdf": ("scipy_invgauss", "normal_approx_fallback"),
}

_FORCE_FALLBACK_ENV = "TP_KERNEL_PATH_FORCE_FALLBACK"


def normalize_arch(machine: str) -> str:
    """Map a ``platform.machine()`` string to a canonical ISA family name.

    Known aliases are folded onto the two matrix families (``x86-64``,
    ``arm64``); any other non-empty machine string is returned lowercased
    as its own family name (for example a third-ISA build machine).  The
    empty string is rejected: a record must always name the ISA it ran on.
    """
    m = (machine or "").strip().lower()
    if not m:
        raise ValueError("machine architecture string is empty")
    if m in ("x86_64", "amd64", "x86-64"):
        return "x86-64"
    if m in ("aarch64", "arm64", "armv8", "armv8-a"):
        return "arm64"
    return m


def _contains_fallback_token(path: str) -> bool:
    lowered = (path or "").lower()
    return any(token in lowered for token in FALLBACK_PATH_TOKENS)


def _actual_generalized_eigenvalue() -> str:
    """Path taken by ``solve_generalized_eigenvalue`` on this machine.

    The kernel branches on the module-level ``HAS_SCIPY`` flag at call
    time, so reading that flag is an exact report of the taken path.
    """
    from tensorphysics.structural_dynamics import nonlinear_shaft_torsion as mod

    fast, fallback = KERNELS["generalized_eigenvalue"]
    return fast if bool(getattr(mod, "HAS_SCIPY", False)) else fallback


def _actual_inverse_gaussian_cdf() -> str:
    """Path taken by ``_inverse_gaussian_cdf_scalar`` on this machine.

    The kernel runs ``from scipy.stats import invgauss`` inside a
    try/except at call time; the fast path is taken exactly when that
    import can succeed, i.e. when the module is locatable.
    """
    fast, fallback = KERNELS["inverse_gaussian_cdf"]
    return fast if importlib.util.find_spec("scipy.stats") is not None else fallback


_ACTUALS = {
    "generalized_eigenvalue": _actual_generalized_eigenvalue,
    "inverse_gaussian_cdf": _actual_inverse_gaussian_cdf,
}


def probe_kernel_paths(force_fallback: bool = False) -> Dict[str, str]:
    """Report the kernel path actually taken on this machine.

    Returns a mapping ``kernel name -> non-empty path label``.  With
    ``force_fallback=True`` (or the ``TP_KERNEL_PATH_FORCE_FALLBACK``
    environment variable set to a truthy value) the fallback label is
    reported for every kernel -- a fault-injection hook used by the
    negative-control test to prove the assertion cannot be satisfied by a
    fallback path.
    """
    forced = force_fallback or os.environ.get(_FORCE_FALLBACK_ENV, "") in ("1", "true", "yes")
    out: Dict[str, str] = {}
    for kernel, detector in _ACTUALS.items():
        fast, fallback = KERNELS[kernel]
        actual = detector()
        out[kernel] = fallback if (forced or actual == fallback) else actual
    return out


def expected_path(arch: str) -> Dict[str, str]:
    """Expected kernel path per kernel on the given ISA family.

    Both matrix legs (x86-64 and arm64) expect the accelerated path: the
    fast libraries ship wheels for both instruction-set families, so any
    other outcome is a regression, not an expectation.
    """
    arch = normalize_arch(arch)
    # The accelerated path is the expectation on every ISA family: the fast
    # libraries ship for the two matrix legs and for the third-ISA build
    # machines, so any other outcome is a regression, not an expectation.
    return {kernel: fast for kernel, (fast, _fallback) in KERNELS.items()}


def assert_kernel_paths(arch: str, force_fallback: bool = False) -> Dict[str, str]:
    """Assert the probed paths equal the expected paths on ``arch``.

    Raises ``AssertionError`` when

    * a kernel was not probed,
    * the actual path differs from the expected path (in particular, a
      scalar/fallback path can never satisfy the expectation), or
    * either side names a fallback path (token check, mirroring the
      TensorBench workload).

    Returns the actual path mapping on success.
    """
    actual = probe_kernel_paths(force_fallback=force_fallback)
    expected = expected_path(arch)
    for kernel in sorted(expected):
        if kernel not in actual:
            raise AssertionError(f"kernel {kernel!r} was not probed")
        want = expected[kernel]
        got = actual[kernel]
        if got != want:
            raise AssertionError(
                f"kernel {kernel!r} took {got!r}, expected {want!r} on {arch}"
            )
        for label, value in (("actual", got), ("expected", want)):
            if _contains_fallback_token(value):
                raise AssertionError(
                    f"kernel {kernel!r} {label} path {value!r} names a fallback path"
                )
    return actual


def main() -> int:
    """CLI: print the probe result as JSON (used by CI and local checks)."""
    import json

    arch = normalize_arch(platform.machine())
    actual = probe_kernel_paths()
    expected = expected_path(arch)
    ok = all(actual.get(k) == v for k, v in expected.items())
    print(
        json.dumps(
            {
                "arch": arch,
                "kernel_path_probe": actual,
                "kernel_path_expected": expected,
                "assertion": "pass" if ok else "fail",
            },
            indent=2,
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
