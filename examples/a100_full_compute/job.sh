#!/usr/bin/env bash
# Template for A100 GPU jobs on the node.
#
#   - exclusive-card lock (exit 75 when another job holds the card)
#   - gate.sh before any GPU command (driver-stuck detection)
#   - card occupancy sampled before every timed window; abort if another
#     process appears (board energy cannot isolate a co-tenant)
#
# Usage: job.sh <out-dir>
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:?out dir}"; mkdir -p "$OUT"

# --- exclusive-card lock ------------------------------------------------------
mkdir /tmp/gpu_locks/a100 2>/dev/null || { echo GPU_BUSY; exit 75; }
trap 'rmdir /tmp/gpu_locks/a100 2>/dev/null' EXIT

# --- gate (driver health + exclusivity) ---------------------------------------
bash "$HERE/gate.sh" "$OUT/gate"

# --- environment facts ---------------------------------------------------------
bash "$HERE/env_report.sh" "$OUT/env"

# --- card sampling -------------------------------------------------------------
: > "$OUT/card-samples.csv"
sample_card() {
  timeout 30 nvidia-smi --query-gpu=timestamp,memory.used,power.draw,utilization.gpu,utilization.memory --format=csv,noheader \
    >> "$OUT/card-samples.csv" 2>/dev/null || true
  others=$(timeout 30 nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)
  if [[ -n "$others" ]]; then
    echo "CARD_NOT_EXCLUSIVE: $others" | tee -a "$OUT/errors.txt"
    exit 76
  fi
}

# --- job body (replace with the actual run.py invocations) ---------------------
# Every timed window must be preceded by sample_card, e.g.:
#
#   sample_card
#   python3 run.py --fem "$FEM" --device cuda:0 ... --mode 03 --out "$OUT/pair-1-03.json"
#   sample_card
#   python3 run.py --fem "$FEM" --device cuda:0 ... --mode 04 --out "$OUT/pair-1-04.json"
#
# export CUDA_VISIBLE_DEVICES=0
# export OMP_NUM_THREADS=1
# FEM="${TENSORFEM_SOURCE:?}"
# ...
echo "JOB_TEMPLATE: replace the job body before running"
exit 0
