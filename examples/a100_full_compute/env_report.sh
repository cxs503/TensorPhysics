#!/usr/bin/env bash
# Environment facts for the A100 node: model, memory, power wall, CUDA,
# PyTorch, BF16, cuBLAS/cuDNN, Nsight versions, counter permissions.
#
# Usage: env_report.sh <out-dir>
# Writes env-report.raw.txt (full logs) and env-report.json (parsed summary;
# null when a fact is unavailable).
set -uo pipefail
OUT="${1:?out dir}"; mkdir -p "$OUT"
{
  echo "== nvidia-smi =="; timeout 30 nvidia-smi 2>&1
  echo "== nvidia-smi -q (selected) =="
  timeout 30 nvidia-smi -q 2>&1 | grep -E "Product Name|Product Architecture|FB Memory|Total|Used|Free|Default Power Limit|Max Power|Driver Version|CUDA Version" | head -40
  echo "== /proc/driver/nvidia/params =="; cat /proc/driver/nvidia/params 2>&1
  echo "== whoami =="; id 2>&1
  echo "== cpu =="; lscpu 2>/dev/null | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket" | head -10
  echo "== mem =="; grep -E "MemTotal|MemAvailable" /proc/meminfo 2>&1
  echo "== disk =="; df -h /workspace 2>/dev/null || df -h / 2>&1
  echo "== torch env =="; timeout 120 python3 -m torch.utils.collect_env 2>&1
  echo "== bf16 =="; timeout 120 python3 -c "import torch; print('bf16_supported=', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else 'no-cuda')" 2>&1
  echo "== nsys =="; nsys --version 2>&1 || echo "nsys: not installed"
  echo "== ncu =="; ncu --version 2>&1 || echo "ncu: not installed"
  echo "== nvidia-ml-py =="; python3 -c "import pynvml; print('pynvml ok')" 2>&1 || echo "pynvml: not installed"
} > "$OUT/env-report.raw.txt" 2>&1

python3 - "$OUT" <<'PY'
import json, os, re, sys
out = sys.argv[1]
raw = open(os.path.join(out, "env-report.raw.txt")).read()
def grab(pat, default=None):
    m = re.search(pat, raw, re.M)
    return m.group(1).strip() if m else default
def num(pat, cast=float, default=None):
    v = grab(pat)
    try:
        return cast(v) if v is not None else default
    except (TypeError, ValueError):
        return default
rep = {
    "schema": "tensorphysics.a100.env-report/1",
    "gpu_name": grab(r"Product Name\s*:\s*(\S+)"),
    "memory_total_MiB": num(r"FB Memory\s*\n\s*Total\s*:\s*(\d+)", int),
    "power_limit_W": num(r"Default Power Limit\s*:\s*([\d.]+)"),
    "driver_version": grab(r"Driver Version\s*:\s*([\d.]+)"),
    "cuda_version": grab(r"CUDA Version\s*:\s*([\d.]+)"),
    "torch_version": grab(r"PyTorch version:\s*([\d.]+)"),
    "torch_cuda": grab(r"torch\.version\.cuda\s*:\s*([\d.]+)"),
    "cudnn": grab(r"cuDNN\s*:\s*([\d.]+)"),
    "cublas": grab(r"cuBLAS\s*:\s*([\d.]+)"),
    "bf16_supported": grab(r"bf16_supported=\s*(\S+)"),
    "nsys_version": grab(r"Nsight Systems version\s*:\s*([\d.]+)"),
    "ncu_version": grab(r"NCU version\s*:\s*([\d.]+)"),
    "pynvml": "ok" if "pynvml ok" in raw else "missing",
    "restrict_profiling_to_admin": num(r"RestrictProfilingToAdminUsers\s*:\s*(\d+)", int),
    "user": os.environ.get("USER", "unknown"),
    "cpu_model": grab(r"Model name\s*:\s*(.+)"),
    "cpu_cores": num(r"^CPU\(s\)\s*:\s*(\d+)", int),
    "mem_total_GiB": round(num(r"MemTotal\s*:\s*(\d+)", int, 0) / 2**20, 1),
}
with open(os.path.join(out, "env-report.json"), "w") as f:
    json.dump(rep, f, indent=1)
print(json.dumps(rep, indent=1))
PY
