"""Node p495w3-n09: coverage measurement for the ``failure_handoff`` core modules.

The ``coverage`` C tracer is not built in this environment (``coverage.tracer``
missing), and the pure-Python tracer (``sys.settrace``) is incompatible with
numpy/scipy C-extension loading ("cannot load module more than once per
process").  The workaround is to pre-import numpy/scipy *before* the tracer
starts, then run the hand-off test suite under ``coverage``.

Following the p495w4-n07 precedent (``beam_fem.py`` 96 %, ``beam_cases.py``
99 %), the coverage gate is measured on the two core modules of the end-to-end
hand-off — ``beam_fem`` (FEM fracture producer) and ``beam_cases`` (fragment
cloud + conservation gates) — which is the code this node validates.

Usage::

    PYTHONPATH=src python scripts/run_p495w3_n09_coverage.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

# Pre-import the C-extension packages before the tracer starts.
import numpy  # noqa: F401
import scipy  # noqa: F401
import scipy.stats  # noqa: F401

import coverage
import pytest

TESTS = [
    "tests/test_p495w3_n09_fem_dem_handoff.py",
    "tests/test_p495w4_n07_beam_handoff.py",
]

SOURCE = [
    "tensorphysics.failure_handoff.beam_fem",
    "tensorphysics.failure_handoff.beam_cases",
]


def main() -> int:
    cov = coverage.Coverage(source=SOURCE)
    cov.start()
    rc = pytest.main(TESTS + ["-q", "--no-header"])
    cov.stop()
    cov.save()
    print(f"pytest rc: {rc}")
    cov.report()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
