#!/usr/bin/env bash
# Run from a parent directory containing the checkouts in infra751_sources.json.
set -euo pipefail
export PYTHONPATH="$PWD/TensorPhysics/src:$PWD/TensorLBM/src:$PWD/TensorDG${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
out=$(mktemp -d "$PWD/infra751-results.XXXXXX")
echo "Evidence directory $out"
python - <<'PY'
import hashlib, json, pathlib
for project, pin in json.loads(pathlib.Path("TensorPhysics/tools/infra751_sources.json").read_text()).items():
    for path, expected in pin["sha256"].items():
        if hashlib.sha256((pathlib.Path(project) / path).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Wrong source for {project}/{path}")
PY

python -m pytest -q --junitxml="$out/shared.xml" \
  TensorPhysics/tests/test_cross_clock_{contract,interpolate,cases,face_transfer}.py \
  TensorPhysics/tests/test_mixed_vjp{,_rollout,_mpi}.py \
  TensorLBM/tests/test_shared_vjp_collision.py TensorDG/tests/test_shared_vjp_advection.py
python - "$out/shared.xml" <<'PY'
import sys, xml.etree.ElementTree as ET
cases = ET.parse(sys.argv[1]).findall(".//testcase")
if len(cases) < 82 or any(c.find("skipped") is not None for c in cases):
    raise SystemExit(f"incomplete CPU acceptance ({len(cases)} collected)")
PY

python TensorPhysics/examples/infra04_active_pcg.py TensorFVM > "$out/active-pcg.json"
for case in lbm-packed lbm-split dg-rk4; do
  python TensorPhysics/tools/verify_shared_vjp.py "$case" --root . --out "$out/$case.json"
done
mpiexec -n 2 python TensorPhysics/tools/verify_mixed_vjp_mpi.py --out "$out/mpi.json"
python TensorPhysics/tools/check_infra751_evidence.py --root . --evidence "$out" | tee "$out/registry.json"
