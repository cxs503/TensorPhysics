#!/usr/bin/env bash
# Bind board facts to the same UUID the workload sees. No CPU pinning changes.
set -euo pipefail
OUT="${1:?environment output directory}"
mkdir -p "$OUT"
uid="${2:-}"
if [[ -z "$uid" ]]; then
  bash "$(dirname "$0")/gate.sh" "$OUT/gate"
  uid="$(cat "$OUT/gate/uuid.txt")"
fi
timeout -k 5s 30s nvidia-smi -i "$uid" -q > "$OUT/env-report.raw.txt"
for tool in nsys ncu; do
  if ! timeout -k 5s 20s "$tool" --version > "$OUT/$tool.txt" 2>&1; then
    echo "$tool unavailable" >> "$OUT/env-report.raw.txt"
    : > "$OUT/$tool.txt"
  fi
done
timeout -k 5s 120s python - "$OUT" "$uid" <<'PY'
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import torch

out = Path(sys.argv[1])
raw = (out / "env-report.raw.txt").read_text()
p = torch.cuda.get_device_properties(0)
if "GPU-" + str(p.uuid).removeprefix("GPU-") != sys.argv[2]:
    raise RuntimeError("device changed after preflight")


def fact(pattern, source=raw):
    result = re.search(pattern, source, re.M)
    return result.group(1).strip() if result else None


def number(value, divisor=1):
    return float(value) / divisor if value else None


def read(path):
    try:
        return Path(path).read_text()
    except OSError:
        return ""


affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
rep = {
    "schema": "tensorphysics.a100.env-report/1",
    "gpu_name": p.name,
    "memory_total_MiB": int(p.total_memory / 2**20),
    "power_limit_W": number(fact(r"Default Power Limit\s*:\s*([\d.]+)")),
    "driver_version": fact(r"Driver Version\s*:\s*([\d.]+)"),
    "cuda_version": fact(r"CUDA Version\s*:\s*([\d.]+)"),
    "torch_version": str(torch.__version__),
    "torch_cuda": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "cublas": None,
    "bf16_supported": torch.cuda.is_bf16_supported(),
    "nsys_version": read(out / "nsys.txt").strip() or None,
    "ncu_version": read(out / "ncu.txt").strip() or None,
    "pynvml": "installed" if importlib.util.find_spec("pynvml") else "missing",
    "restrict_profiling_to_admin": fact(
        r"RestrictProfilingToAdminUsers\s*:\s*(\d+)", read("/proc/driver/nvidia/params")
    ),
    "cpu_model": fact(r"model name\s*:\s*(.*)", read("/proc/cpuinfo")),
    "cpu_cores": os.cpu_count(),
    "cpu_allowed": affinity,
    "mem_total_GiB": number(fact(r"MemTotal:\s*(\d+)", read("/proc/meminfo")), 2**20),
}
text = json.dumps(rep, indent=2, allow_nan=False) + "\n"
(out / "env-report.json").write_text(text)
with (out / "env-report.raw.txt").open("a") as stream:
    stream.write(text)
print(text)
PY
