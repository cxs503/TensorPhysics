#!/usr/bin/env bash
# Verify the scheduler's selected device. Never widen an allocation.
set -euo pipefail
OUT="${1:?new gate output directory}"
mkdir -p "$OUT"
fail() { echo "GATE_FAIL $1" | tee -a "$OUT/gate.txt" >&2; exit 74; }
if [[ -v CUDA_VISIBLE_DEVICES && -z "$CUDA_VISIBLE_DEVICES" ]]; then
  fail "CUDA_VISIBLE_DEVICES is empty"
fi
# CUDA device 0 need not be NVML index 0. Bind the two views by UUID.
timeout -k 5s 120s python - "$OUT" > "$OUT/torch-cuda.txt" 2>&1 <<'PY' || fail "CUDA or hardware check failed, see torch-cuda.txt"
import sys
from pathlib import Path
import torch

out = Path(sys.argv[1])
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("require exactly one visible CUDA device")
p = torch.cuda.get_device_properties(0)
print(p.name, p.total_memory, torch.__version__, torch.version.cuda, flush=True)
if ("A100" not in p.name or "SXM" not in p.name or p.total_memory < 75 * 1024**3
        or not torch.cuda.is_bf16_supported()):
    raise RuntimeError("expected A100 SXM 80 GB with BF16")
uid = "GPU-" + str(getattr(p, "uuid", "")).removeprefix("GPU-")
if uid == "GPU-":
    raise RuntimeError("PyTorch did not expose the GPU UUID")
torch.cuda.synchronize()
(out / "uuid.txt").write_text(uid + "\n")
PY
uid="$(cat "$OUT/uuid.txt")"
timeout -k 5s 30s nvidia-smi -i "$uid" \
  --query-gpu=index,uuid,name,memory.total,driver_version,mig.mode.current \
  --format=csv,noheader,nounits > "$OUT/nvidia-smi.csv" 2> "$OUT/nvidia-smi.err" ||
  fail "nvidia-smi failed or timed out, see nvidia-smi.err"
python - "$OUT" "$uid" <<'PY' || fail "cannot bind CUDA UUID to one MIG-disabled board"
import csv, sys
from pathlib import Path
out = Path(sys.argv[1])
with (out / "nvidia-smi.csv").open() as f:
    (row,) = csv.reader(f, skipinitialspace=True)
if len(row) != 6 or row[1] != sys.argv[2] or row[5].strip() != "Disabled":
    raise RuntimeError("incompatible GPU or MIG mode")
(out / "index.txt").write_text(str(int(row[0])) + "\n")
PY
timeout -k 5s 30s nvidia-smi -i "$uid" --query-compute-apps=pid --format=csv,noheader \
  > "$OUT/other-processes.txt" 2> "$OUT/occupancy.err" || fail "occupancy unavailable"
if [[ -s "$OUT/other-processes.txt" ]]; then
  echo "GATE_FAIL card in use" | tee -a "$OUT/gate.txt" >&2
  exit 75
fi
echo "GATE_OK A100 SXM 80 GB" | tee -a "$OUT/gate.txt"
