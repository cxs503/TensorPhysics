#!/usr/bin/env bash
# Platform entry point for the actual A100-01..07 workflow.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$(realpath -m "${1:?new output directory}")"
mkdir -- "$OUT"
stage=inputs
locked=0
finish() {
  rc=$?
  if (( locked )); then rmdir /tmp/gpu_locks/a100 || rc=74; fi
  printf '{"stage":"%s","exit_code":%d}\n' "$stage" "$rc" > "$OUT/job-status.json"
  exit "$rc"
}
trap finish EXIT
[[ -n "${TENSORFEM_SOURCE:-}" ]] || { echo "Set TENSORFEM_SOURCE" >&2; exit 64; }
FEM="$(realpath "$TENSORFEM_SOURCE")"
[[ "$(git -C "$FEM" rev-parse HEAD)" == a6d81d659c7a888e874fbc85dd89aaf96cc04062 ]] ||
  { echo "Use the pinned TensorFEM checkout" >&2; exit 64; }
git -C "$HERE" diff --exit-code HEAD -- .
git -C "$FEM" diff --exit-code HEAD -- src/tensorfem
limit="${A100_JOB_SECONDS:-14400}"
[[ "$limit" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid timeout" >&2; exit 64; }
stage=lock
mkdir -p /tmp/gpu_locks
mkdir /tmp/gpu_locks/a100 2>/dev/null || { echo "GPU lock unavailable" >&2; exit 75; }
locked=1
export SOAK_SECONDS="${SOAK_SECONDS:-1}"
stage=profile
timeout -k 15s "${limit}s" bash "$HERE/profile.sh" "$FEM" "$OUT/run" 2>&1 | tee "$OUT/run.log"
stage=verify
python "$HERE/job_receipt.py" "$OUT/run" "${PROFILE:-1}" "${SOAK_SECONDS:-0}"
stage=complete
