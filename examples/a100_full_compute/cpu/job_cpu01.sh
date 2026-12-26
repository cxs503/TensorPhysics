#!/usr/bin/env bash
# CPU node full-compute job: P0 health check + CPU-04 pilot.
# Runs in ~/jobs/<id>/repo/ with cwd = that directory.
#
# Usage:
#   - Interpreter is passed via env var PY (e.g. the python path of some venv);
#     defaults to python3 when unset.
#   - JOB_NODE_NAME / JOB_VCORES are set by the submitter in the job environment;
#     display "unknown" when not set.
export LC_ALL=C
set -o pipefail
echo "node=${JOB_NODE_NAME:-unknown-node} vcores=${JOB_VCORES:-?} load=$(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%H:%M:%S)"
PY="${PY:-python3}"
AFF=$($PY -c 'import os;print(len(os.sched_getaffinity(0)))')
echo "affinity=$AFF mask=$(taskset -pc $$ 2>&1 | cut -d: -f2)"
grep -E "MemAvailable|MemTotal" /proc/meminfo
if [ "$AFF" -lt 64 ]; then
  echo "SKIP_LOW_AFFINITY (job confined to $AFF cores; measurements would be invalid)"
  exit 0
fi

# P0: health check JSON
$PY - <<'PY' > health.json 2>&1
import json, os, subprocess
import torch
h = {
    "affinity_cores": len(os.sched_getaffinity(0)),
    "loadavg": list(os.getloadavg()),
    "mem_available_kb": int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]),
    "torch_version": torch.__version__,
    "torch_threads_default": torch.get_num_threads(),
}
numa = subprocess.run(["numactl", "-H"], capture_output=True, text=True).stdout
h["numa_nodes"] = {}
for line in numa.splitlines():
    parts = line.split()
    if len(parts) >= 4 and parts[0] == "node" and parts[2] == "free":
        h["numa_nodes"][parts[1]] = int(parts[3])
h["sve_bits"] = "512"
h["sme"] = "bf16"
print(json.dumps(h, indent=2))
PY
cat health.json

# CPU-04 pilot: N=24, CASES=64, GROUP=8, STEPS=16, WIDTH=256
cd TensorPhysics/examples/a100_full_compute
export MALLOC_ARENA_MAX=4
timeout 3600 $PY cpu/orchestrator.py \
  --fem ../../../TensorFEM \
  --n 24 --cases 64 --group 8 --width 256 --steps 16 \
  --seed 1234 --holdout 8 --fem-batch 8 \
  --n-fem-workers 10 --threads 37 --amp \
  --out /tmp/cpu04_pilot > cpu04_pilot.log 2>&1
RC=$?
echo "CPU04_PILOT_RC=$RC"
tail -20 cpu04_pilot.log
if [ $RC -eq 0 ] && [ -f /tmp/cpu04_pilot/cpu_pipeline.json ]; then
  cp /tmp/cpu04_pilot/cpu_pipeline.json .
  cat cpu_pipeline.json | head -30
fi
echo "END rc=$RC"
