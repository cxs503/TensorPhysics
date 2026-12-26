#!/usr/bin/env bash
# Stage-0 CPU reproduction job for an x86_64 node (used when the A100 GPU
# gate fails: driver stuck). Runs inside the staged directory, which
# replaces the repo checkout. All outputs land in work/ for fetch.
#
# Staged layout (see manifest-cpu.json for the demo code digests):
#   examples/a100_full_compute/   demo code at the pinned commit
#   TensorFEM-a100/               pinned solver modules (digest-verified)
#   TensorData-a100/              pinned data checkout
#   TensorBench-a100/             pinned benchmark runner
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p work

# 1) Verify the demo code digests (staged copy of the pinned commit).
python3 - <<'PY'
import hashlib, json, pathlib
expected = json.loads(pathlib.Path("manifest-cpu.json").read_text())
bad = [rel for rel, d in expected.items()
       if not pathlib.Path(rel).exists()
       or hashlib.sha256(pathlib.Path(rel).read_bytes()).hexdigest() != d]
assert not bad, f"digest mismatch: {bad}"
print("DEMO_DIGESTS_OK", len(expected))
PY

# 2) Environment (pinned dependency checkouts, single-threaded BLAS).
export TENSORFEM_SOURCE="$(realpath TensorFEM-a100)"
export TENSORDATA_SOURCE="$(realpath TensorData-a100)"
export PYTHONPATH="$(realpath TensorBench-a100)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -c "import sys; print('python', sys.version.split()[0])" | tee work/python.txt
python3 -c "import numpy, scipy, torch; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__)" | tee work/libs.txt
python3 -c "import torch; print('cuda_available', torch.cuda.is_available())" | tee -a work/libs.txt

# 3) pytest (the demo test suite).
cd examples/a100_full_compute
python3 -m pytest -q . > ../../work/pytest.log 2>&1
rc=$?
cd ../..
tail -3 work/pytest.log | tee work/pytest-summary.txt
[[ $rc -eq 0 ]] || { echo PYTEST_FAILED; exit 1; }

# 4) TensorBench benchmark (acceptance: residual <= 1e-8, corrected <= 1e-7).
# 4a) Direct workload run first (diagnostic; full log preserved).
cd examples/a100_full_compute
bash benchmark.sh > ../../work/benchmark-direct.log 2>&1
rc=$?
cd ../..
echo "direct_rc=$rc" | tee work/benchmark-direct-rc.txt
cp examples/a100_full_compute/.a100-cpu.metrics.json work/ 2>/dev/null || true
# 4b) Official TensorBench runner (output inside work/ so it is fetched).
python3 - > work/benchmark-acceptance.json 2> work/benchmark.err <<'PY'
import json
from tensorbench.runner import run_benchmark
spec = json.load(open("examples/a100_full_compute/benchmark.json"))
result = run_benchmark(spec, "work/tensorbench-out", repetitions=2)
open("work/benchmark-full.json", "w").write(json.dumps(result, indent=1))
print(json.dumps(result["acceptance"], indent=1))
assert result["acceptance"]["status"] == "passed"
PY
echo BENCHMARK_OK | tee work/benchmark-status.txt

# 5) cpu_campaign (the long one: two meshes x three modes + calibration).
cd examples/a100_full_compute
python3 cpu_campaign.py --out ../../work/cpu-campaign > ../../work/cpu_campaign.log 2>&1
cd ../..
echo CPU_CAMPAIGN_OK | tee work/cpu-campaign-status.txt

# 6) Quarantined offline binding verification on one archive.
python3 examples/a100_full_compute/register_fields.py --data "$TENSORDATA_SOURCE" \
  --report work/cpu-campaign/mesh-8-04.json \
  --out work/cpu-campaign/mesh-8-04.binding.json --verify > work/register_fields.log 2>&1
echo REGISTER_FIELDS_OK | tee work/register-fields-status.txt

# 7) Summary for the report (zero hand-copy source).
python3 - <<'PY'
import json, pathlib
s = json.loads(pathlib.Path("work/cpu-campaign/cpu-verification.json").read_text())
rows = [{k: r[k] for k in ("mode", "n", "dofs", "cold_steps", "hybrid_steps",
                           "snapshot_steps", "corrected_max", "raw_max",
                           "max_true_residual", "field_digest")}
        for r in s["runs"]]
pathlib.Path("work/summary.json").write_text(json.dumps(
    {"schema": s["schema"], "seed": s["seed"], "runs": rows,
     "calibration": s.get("calibration")}, indent=1))
print(json.dumps(rows, indent=1))
PY
echo CPU_STAGE0_DONE
