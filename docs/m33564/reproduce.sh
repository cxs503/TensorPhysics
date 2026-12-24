#!/usr/bin/env bash
set -euo pipefail

# Reproduce the TensorPhysics tests workflow from a clean Python environment.
python3 -m venv .venv-ci
.venv-ci/bin/python -m pip install --upgrade pip
.venv-ci/bin/python -m pip install -e '.[test]'
.venv-ci/bin/python scripts/run_criterion_prereg_eval.py --check
.venv-ci/bin/python examples/minimal_run.py
.venv-ci/bin/python -m pytest -q
