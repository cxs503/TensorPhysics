#!/usr/bin/env bash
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
echo "affinity=$AFF"
grep -E "MemAvailable|MemTotal" /proc/meminfo
if [ "$AFF" -lt 64 ]; then
  echo "SKIP_LOW_AFFINITY"
  exit 0
fi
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
h["numa_free_kb"] = {}
for line in numa.splitlines():
    parts = line.split()
    if len(parts) >= 4 and parts[0] == "node" and parts[2] == "free":
        h["numa_free_kb"][parts[1]] = int(parts[3])
print(json.dumps(h, indent=2))
PY
cat health.json
echo "END rc=0"
