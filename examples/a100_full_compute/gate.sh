#!/usr/bin/env bash
# A100 GPU gate — run on the node BEFORE any GPU command.
#
# The driver can be in a stuck state where every CUDA/NVML call hangs forever
# (host reboot required). Every probe below is therefore wrapped in timeout.
#
# Usage: gate.sh <out-dir>
# Exit codes: 0 healthy | 74 stuck or failed | 75 card not exclusive
set -uo pipefail
OUT="${1:?out dir}"; mkdir -p "$OUT"
fail() { echo "GATE_FAIL: $1" | tee -a "$OUT/gate.txt"; exit 74; }

# 1) NVML via nvidia-smi (hangs forever when the driver is stuck).
timeout 30 nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv \
  > "$OUT/nvidia-smi.csv" 2> "$OUT/nvidia-smi.err" \
  || fail "nvidia-smi timed out or failed (driver stuck?)"
grep -q "A100" "$OUT/nvidia-smi.csv" \
  || fail "no A100 visible: $(head -1 "$OUT/nvidia-smi.csv")"

# 2) CUDA context via PyTorch (second, independent probe).
timeout 120 python3 - > "$OUT/torch-cuda.txt" 2>&1 <<'PY' || fail "torch CUDA probe timed out (driver stuck?)"
import torch
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
p = torch.cuda.get_device_properties(0)
print(f"name={p.name} total_GiB={p.total_memory / 2**30:.1f} cuda={torch.version.cuda}")
PY
grep -q "A100" "$OUT/torch-cuda.txt" || fail "unexpected GPU: $(cat "$OUT/torch-cuda.txt")"

# 3) Exclusivity: no other process may hold the card during timed windows.
users=$(timeout 30 nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)
if [[ -n "$users" ]]; then
  echo "$users" > "$OUT/other-processes.txt"
  echo "GATE_FAIL: card not exclusive: $users" | tee -a "$OUT/gate.txt"
  exit 75
fi
echo "GATE_OK: $(sed -n 2p "$OUT/nvidia-smi.csv")" | tee -a "$OUT/gate.txt"
exit 0
