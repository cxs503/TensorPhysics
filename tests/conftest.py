"""Test bootstrap: always import TensorPhysics from this working tree.

Several worktrees of this repository can be installed editable in the same
environment, in which case ``import tensorphysics`` would resolve to whichever
copy was installed last.  Putting this tree's ``src`` first on ``sys.path``
guarantees the tests exercise the code under test.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

# ---------------------------------------------------------------------------
# BLAS thread-pool guard (performance only, no numerical effect)
# ---------------------------------------------------------------------------
# The solid-FEM kernel solves thousands of tiny (3x3) systems per assembly; on a
# many-core host the BLAS/OpenMP thread-pool overhead dominates those calls by
# more than an order of magnitude.  Pinning the pool to one thread keeps the
# finite-element test cases fast.  ``setdefault`` so an operator can override it.
import os as _os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_var, "1")

import pytest as _pytest


@_pytest.fixture(scope="session")
def in12_p6_artifacts():
    """Generate the ignored campaign artifacts required by contract tests.

    ``artifacts/`` is intentionally not committed, so a clean CI checkout must
    rebuild the deterministic producer outputs before consuming them.
    """
    root = Path(__file__).resolve().parents[1]
    out = root / "artifacts" / "in12_p6"
    required = [
        "campaign_run_summary.json",
        "clock_decimal_clock.json",
        "geom_pc6.json",
        "failure_faces_pc6.json",
        "ledger_reconciliation.json",
    ]
    required.extend(
        f"ledger_decimal_clock_{quantity}_{side}.json"
        for quantity in ("mass", "energy", "impulse")
        for side in ("producer", "consumer")
    )
    if not all((out / name).is_file() for name in required):
        subprocess.run(
            [sys.executable, str(root / "scripts" / "run_in12_p6_campaign.py")],
            cwd=root,
            check=True,
        )
    return out


@_pytest.fixture(scope="session")
def criterion_drift_artifacts():
    """Generate the ignored drift-audit snapshots required by contract tests."""
    root = Path(__file__).resolve().parents[1]
    out = root / "artifacts" / "criterion_drift_audit"
    required = ("bench_v1_legacy.json", "bench_v2_hardened.json")
    if not all((out / name).is_file() for name in required):
        subprocess.run(
            [sys.executable, str(root / "benchmarks" / "criterion_drift_audit" / "generate.py")],
            cwd=root,
            check=True,
        )
    return out


@_pytest.fixture(scope="session")
def failure_taxonomy_external_audit():
    """Generate the ignored external-validity audit before its regression tests."""
    root = Path(__file__).resolve().parents[1]
    out = root / "artifacts" / "failure_taxonomy_external" / "audit.json"
    if not out.is_file():
        from tensorphysics.failure_taxonomy.audit import audit

        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(audit(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return out


@_pytest.fixture(scope="session")
def measured_adjudication_artifacts():
    """Generate the ignored measured-anchor adjudications before their tests."""
    root = Path(__file__).resolve().parents[1]
    jobs = (
        ("benchmarks/ice_resistance/measured/run_adjudication.py",
         "artifacts/ice_resistance/measured_adjudication.json"),
        ("benchmarks/ice_resistance/measured/run_adjudication_v2.py",
         "artifacts/ice_resistance/measured_adjudication_v2.json"),
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    for script, output in jobs:
        if not (root / output).exists():
            subprocess.run(
                [sys.executable, str(root / script)],
                cwd=root,
                env=env,
                check=True,
            )
    return tuple(root / output for _, output in jobs)


@_pytest.fixture(scope="session")
def failure_handoff_run():
    """One notched three-point-bend handoff run shared by the whole session.

    The mesh is the same one the published report uses, so the numbers asserted in
    the tests are the numbers in ``docs/reports/p154w2_n03/REPORT.md``.
    """
    from tensorphysics.failure_handoff import run_handoff

    return run_handoff(dims=(32, 12, 4), target_ratio=1.4)


@_pytest.fixture(scope="session")
def beam_theory_validation():
    """Plain-beam FEM vs Euler-Bernoulli / Timoshenko (the field-certification gate)."""
    from tensorphysics.failure_handoff import BeamSpec, verify_against_beam_theory

    spec = BeamSpec(length_m=0.60, height_m=0.03, thickness_m=0.02, E_pa=30.0e9, nu=0.20)
    return verify_against_beam_theory(spec, dims=(96, 12, 3), applied_displacement_m=2.0e-5)
