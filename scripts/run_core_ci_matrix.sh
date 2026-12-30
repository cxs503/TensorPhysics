#!/usr/bin/env bash
# Run the historical suite and the modern SUBOFF regression in separate environments.
set -euo pipefail
regression=tests/test_suboff_ct_geom_grad_lbm_regression.py

# Preserve the existing full Python 3.10 gate (including its known unsupported
# LBM dependency). Do not report a green result for a runtime we did not test.
if ! python -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
    exec python -m pytest
fi

run_modern_suboff() {
    local pin envdir modern
    pin=$(python -c 'import json; from pathlib import Path; print(json.loads(Path("benchmarks/suboff_ct_geom_grad/pinned.json").read_text())["pinned_commits"]["TensorLBM"])') || return 1
    if [[ ! $pin =~ ^[0-9a-f]{40}$ ]]; then
        echo 'Invalid TensorLBM benchmark commit pin' >&2
        return 1
    fi
    # The benchmark supports legacy sibling checkouts. Reject those in CI so
    # they cannot shadow the explicitly installed, pinned solver.
    if [[ -e /root/tensor-ecosystem/TensorLBM/src ]]; then
        echo 'Unexpected sibling TensorLBM checkout; refusing ambiguous solver provenance' >&2
        return 1
    fi
    envdir=$(mktemp -d "${RUNNER_TEMP:-/tmp}/suboff-venv.XXXXXXXX") || return 1
    python -m venv "$envdir" || return 1
    modern="$envdir/bin/python"
    env -u PYTHONPATH "$modern" -m pip install -e '.[test]' "tensorlbm @ git+https://github.com/cxs503/TensorLBM.git@$pin" || return 1
    env -u PYTHONPATH "$modern" - "$pin" <<'PY' || return 1
import json
import sys
from importlib.metadata import distribution
from pathlib import Path
from tensorlbm import suboff_ad

record = json.loads(distribution("tensorlbm").read_text("direct_url.json"))
if record.get("vcs_info", {}).get("commit_id") != sys.argv[1]:
    raise RuntimeError("Installed TensorLBM does not match the benchmark pin")
if not Path(suboff_ad.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
    raise RuntimeError("SUBOFF import is outside the isolated virtual environment")
print(f"SUBOFF TensorLBM commit={sys.argv[1]} module={suboff_ad.__file__}")
PY
    env -u PYTHONPATH "$modern" -m pytest "$regression"
}

# Run both legs even when the historical leg fails. Neither leg alone is
# sufficient for tests_green; preserve the original nonzero pytest exit codes.
core_status=0
modern_status=0
python -m pytest --ignore="$regression" || core_status=$?
run_modern_suboff || modern_status=$?
printf 'frozen/core exit=%s; modern SUBOFF exit=%s\n' "$core_status" "$modern_status"
if (( core_status != 0 )); then
    exit "$core_status"
fi
exit "$modern_status"
