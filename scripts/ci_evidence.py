#!/usr/bin/env python3
"""CI evidence generator for the TP-CI-ARCH-MATRIX contract (W1-AG-10).

Produces one ``ci_evidence.json`` file holding a single record for the CI
leg that invoked this script:

* ``repo`` / ``commit``  -- repository name and the exact revision the leg
  ran (``$GITHUB_SHA`` in CI);
* ``arch``               -- instruction-set family, detected from
  ``platform.machine()`` unless ``--arch`` is given explicitly;
* ``tests_green``        -- boolean, true only when the core test suite
  actually ran and passed (defaults to false: an unconfirmed leg is not
  green);
* ``label``              -- ``run`` (tests executed) or ``compile-only``;
* ``kernel_path_probe``  -- the kernel paths actually taken at run time,
  reported by ``tensorphysics.kernel_path``;
* ``kernel_path_expected`` -- the paths that must be taken on this
  architecture (always the accelerated path);
* ``workflow``           -- the CI workflow file that produced the leg.

The file is uploaded as a CI artifact at the end of each leg.  A later
mission merges the per-leg artifacts into the TensorBench evidence file
(one record per (repository, architecture) pair) and runs the TensorBench
workload against it.  This script never fabricates a record: the commit,
architecture and probe values all come from the machine that ran the leg.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
from pathlib import Path

_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_SCHEMA_VERSION = "1.0.0"
_ALLOWED_LABELS = ("run", "compile-only")


def _bootstrap_repo_path() -> None:
    """Make the in-repo package importable when it is not installed.

    In CI the package is installed (``pip install -e .``); locally the
    script may run straight from a worktree, so prepend ``<repo>/src``.
    """
    repo_root = Path(__file__).resolve().parents[1]
    src = repo_root / "src"
    if src.is_dir() and str(src) not in sys.path:
        sys.path.insert(0, str(src))


def build_record(
    *,
    repo: str,
    commit: str,
    arch: str,
    tests_green: bool,
    label: str,
    workflow: str,
    explicit_arch: str | None = None,
) -> dict:
    """Assemble one evidence record; raise ``ValueError`` on bad input."""
    if not repo.strip():
        raise ValueError("repo must be a non-empty string")
    if not _COMMIT_RE.match(commit or ""):
        raise ValueError(
            "commit must be a 7-64 character hexadecimal revision, "
            f"got {commit!r}"
        )
    if label not in _ALLOWED_LABELS:
        raise ValueError(f"label must be one of {list(_ALLOWED_LABELS)}")

    _bootstrap_repo_path()
    from tensorphysics.kernel_path import expected_path, normalize_arch, probe_kernel_paths

    arch = normalize_arch(arch)
    # Anti-fabrication guard: an explicitly requested architecture must be
    # the one this machine actually is.  A leg may never be labelled with an
    # ISA it did not run on.
    if explicit_arch is not None:
        machine_arch = normalize_arch(platform.machine())
        if normalize_arch(explicit_arch) != machine_arch:
            raise ValueError(
                f"refusing to label a {machine_arch} run as "
                f"{normalize_arch(explicit_arch)!r}: the record must name the "
                "ISA the leg actually ran on"
            )
    probe = probe_kernel_paths()
    expected = expected_path(arch)
    return {
        "repo": repo.strip(),
        "commit": commit,
        "arch": arch,
        "tests_green": bool(tests_green),
        "label": label,
        "kernel_path_probe": probe,
        "kernel_path_expected": expected,
        "workflow": workflow,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default="TensorPhysics", help="repository name")
    parser.add_argument("--commit", required=True, help="hex revision the leg ran")
    parser.add_argument(
        "--arch",
        default=None,
        help="ISA family (x86-64/arm64); default: detected from platform.machine()",
    )
    parser.add_argument(
        "--tests-green",
        choices=("true", "false"),
        default="false",
        help="true only when the core test suite ran and passed",
    )
    parser.add_argument(
        "--label",
        choices=_ALLOWED_LABELS,
        default="run",
        help="run (tests executed) or compile-only (build leg)",
    )
    parser.add_argument("--workflow", default="tests.yml", help="CI workflow file")
    parser.add_argument("--out", required=True, help="output ci_evidence.json path")
    args = parser.parse_args(argv)

    arch = args.arch if args.arch else platform.machine()
    try:
        record = build_record(
            repo=args.repo,
            commit=args.commit,
            arch=arch,
            tests_green=args.tests_green == "true",
            label=args.label,
            workflow=args.workflow,
            explicit_arch=args.arch,
        )
    except ValueError as exc:
        print(f"ci_evidence: refusing to write record: {exc}", file=sys.stderr)
        return 2

    payload = {"schema_version": _SCHEMA_VERSION, "records": [record]}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        "ci_evidence: wrote "
        f"{out} repo={record['repo']} commit={record['commit']} "
        f"arch={record['arch']} tests_green={record['tests_green']} "
        f"label={record['label']} probe={record['kernel_path_probe']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
