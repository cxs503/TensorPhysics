#!/usr/bin/env bash
# Run on an exclusive single A100 80GB GPU. No profiling measurements on CPU.
set -euo pipefail
FEM="$(realpath "${1:?path to pinned TensorFEM checkout}")"
OUT="$(realpath -m "${2:?new output directory}")"
N="${N:-12}"; CASES="${CASES:-32}"; GROUP="${GROUP:-4}"; WIDTH="${WIDTH:-256}"; STEPS="${STEPS:-8}"
mkdir "$OUT"
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1
nvidia-smi -q > "$OUT/gpu.txt"
python -m torch.utils.collect_env > "$OUT/env.txt"
git rev-parse HEAD > "$OUT/demo-revision.txt"
git -C "$FEM" rev-parse HEAD > "$OUT/fem-revision.txt"
nvidia-smi --query-gpu=timestamp,uuid,power.draw,utilization.gpu,utilization.memory,memory.used,temperature.gpu --format=csv -lms 200 > "$OUT/telemetry.csv" &
MON=$!
trap 'kill "$MON" 2>/dev/null || true' EXIT
args=(--fem "$FEM" --device cuda:0 --n "$N" --cases "$CASES" --group "$GROUP" --width "$WIDTH" --steps "$STEPS")
# Three unprofiled paired timings with same seeds; never mix NCU timings.
for i in 1 2 3; do
  for mode in 03 04; do
    python run.py "${args[@]}" --mode "$mode" --save-fields --out "$OUT/pair-$i-$mode.json"
  done
done
for mode in 01 02 05 06; do
  python run.py "${args[@]}" --mode "$mode" --out "$OUT/mode-$mode.json"
done
kill "$MON" 2>/dev/null || true
trap - EXIT
# Profile separately. Explicitly fail if profiling requested but unavailable.
if [[ "${PROFILE:-1}" == 1 ]]; then
  nsys --version > "$OUT/nsys-version.txt"
  ncu --version > "$OUT/ncu-version.txt"
  help="$(nsys profile --help)"
  if grep -q -- '--gpu-metrics-devices' <<< "$help"; then metric=(--gpu-metrics-devices=cuda-visible); else metric=(--gpu-metrics-device=0); fi
  nsys profile --trace=cuda,nvtx,osrt "${metric[@]}" --output="$OUT/overlap" python run.py "${args[@]}" --mode 04 --out "$OUT/profiled.json"
  nsys stats --report cuda_gpu_kern_sum,cuda_gpu_trace "$OUT/overlap.nsys-rep" > "$OUT/nsys-stats.txt"
  ncu --query-metrics > "$OUT/available-metrics.txt"
  # Replay can serialize kernels. Profile isolated modes for pipe identity only.
  for mode in 01 02; do
    if [[ "$mode" == 01 ]]; then range=FP64_FEM; else range=BF16_TRAIN; fi
    ncu --nvtx --nvtx-include "$range/" --set basic --section ComputeWorkloadAnalysis --section InstructionStats --launch-count 40 --export "$OUT/ncu-$mode" python run.py "${args[@]}" --mode "$mode" --out "$OUT/ncu-$mode.json"
  done
fi
python dashboard.py "$OUT"
