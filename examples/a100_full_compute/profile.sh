#!/usr/bin/env bash
# Run on an exclusive single A100 80GB GPU. No profiling measurements on CPU.
set -euo pipefail
FEM="$(realpath "${1:?path to pinned TensorFEM checkout}")"
OUT="$(realpath -m "${2:?new output directory}")"
N="${N:-12}"; CASES="${CASES:-32}"; GROUP="${GROUP:-4}"; WIDTH="${WIDTH:-256}"; STEPS="${STEPS:-8}"; CHECK_EVERY="${CHECK_EVERY:-8}"
ACCEPTANCE="${ACCEPTANCE:-strict-80g}"
SOAK_SECONDS="${SOAK_SECONDS:-0}"
[[ "$SOAK_SECONDS" =~ ^[0-9]+$ ]] || { echo "SOAK_SECONDS must be an integer >= 0" >&2; exit 1; }
mkdir "$OUT"
cd "$(dirname "$0")"
[[ "${PROFILE:-1}" =~ ^[01]$ ]] || { echo "PROFILE must be 0 or 1" >&2; exit 64; }
bash gate.sh "$OUT/gate"
uid="$(cat "$OUT/gate/uuid.txt")"
index="$(cat "$OUT/gate/index.txt")"
timeout -k 5s 360s bash env_report.sh "$OUT/env" "$uid"
sample_card() {
  local users
  users="$(timeout -k 5s 30s nvidia-smi -i "$uid" --query-compute-apps=pid --format=csv,noheader)" ||
    { echo "Occupancy unknown" >&2; exit 74; }
  [[ -z "$users" ]] || { echo "Card no longer exclusive" >&2; exit 76; }
  timeout -k 5s 30s nvidia-smi -i "$uid" --query-gpu=timestamp,memory.used,power.draw,utilization.gpu,utilization.memory \
    --format=csv,noheader >> "$OUT/card-samples.csv" || exit 74
}
export OMP_NUM_THREADS=1
timeout -k 5s 30s nvidia-smi -i "$uid" -q > "$OUT/gpu.txt"
cp "$OUT/env/env-report.raw.txt" "$OUT/env.txt"
git rev-parse HEAD > "$OUT/demo-revision.txt"
git -C "$FEM" rev-parse HEAD > "$OUT/fem-revision.txt"
nvidia-smi -i "$uid" --query-gpu=timestamp,uuid,power.draw,utilization.gpu,utilization.memory,memory.used,temperature.gpu --format=csv -lms 200 > "$OUT/telemetry.csv" &
MON=$!
trap 'kill "$MON" 2>/dev/null || true' EXIT
args=(--fem "$FEM" --device cuda:0 --n "$N" --cases "$CASES" --group "$GROUP" --width "$WIDTH" --steps "$STEPS" --model "${MODEL:-physics}" --holdout "${HOLDOUT:-8}" --check-every "$CHECK_EVERY" --acceptance "$ACCEPTANCE")
sample_card
python run.py "${args[@]}" --mode 05 --fem-layout "${FEM_LAYOUT:-auto}" --out "$OUT/mode-05.json"
selected=$(python -c 'import json,sys; plan=json.load(open(sys.argv[1]))["tuning"]; print(plan["selected_fem_batch"],plan["selected_fem_layout"])' "$OUT/mode-05.json")
read -r batch layout <<< "$selected"
args+=(--fem-batch "$batch" --fem-layout "$layout")
# Alternate 03/04 to damp ordering bias. Keep profiler timings separate.
for i in 1 2 3 4 5; do
  modes=(03 04)
  if (( i % 2 == 0 )); then modes=(04 03); fi
  for mode in "${modes[@]}"; do
    sample_card
    python run.py "${args[@]}" --mode "$mode" --save-fields --out "$OUT/pair-$i-$mode.json"
  done
done
for mode in 01 02 06; do
  sample_card
  python run.py "${args[@]}" --mode "$mode" --out "$OUT/mode-$mode.json"
done
if (( 10#$SOAK_SECONDS > 0 )); then
  sample_card
  python run.py "${args[@]}" --mode 07 --min-seconds "$SOAK_SECONDS" --out "$OUT/mode-07.json"
fi
kill "$MON" 2>/dev/null || true
trap - EXIT
python dashboard.py "$OUT" --require-pairs 5
if [[ "${PROFILE:-1}" != 1 ]]; then exit 0; fi

# Preserve paired results on profiling failure. Log issues, collect the other
# profiler independently, and return nonzero for an incomplete requested run.
status=0
incomplete() {
  echo "$1" | tee -a "$OUT/profile-errors.txt" >&2
  status=2
}
if nsys --version > "$OUT/nsys-version.txt" 2>&1; then
  help="$(nsys profile --help 2>&1 || true)"
  metric=()
  if grep -q -- '--gpu-metrics-devices' <<< "$help"; then
    metric=(--gpu-metrics-devices=cuda-visible)
  else
    metric=(--gpu-metrics-device="$index")
  fi
  trace_args=(profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none)
  cmd=(python run.py "${args[@]}" --mode 04 --out "$OUT/profiled.json")
  rep="$OUT/overlap.nsys-rep"
  sample_card
  if ! nsys "${trace_args[@]}" "${metric[@]}" --output="$OUT/overlap" "${cmd[@]}" > "$OUT/nsys.log" 2>&1; then
    incomplete "Nsight Systems failed. See nsys.log. Retrying timeline only."
    rep="$OUT/timeline.nsys-rep"
    sample_card
    nsys "${trace_args[@]}" --output="$OUT/timeline" "${cmd[@]}" > "$OUT/timeline.log" 2>&1 || {
      incomplete "Timeline retry failed. See timeline.log."
      rep=""
    }
  fi
  if [[ -n "$rep" ]]; then
    if nsys export --type=sqlite --output="$OUT/overlap.sqlite" "$rep" > "$OUT/nsys-export.log" 2>&1; then
      nsys stats --report cuda_gpu_kern_sum,cuda_gpu_trace "$OUT/overlap.sqlite" > "$OUT/nsys-stats.txt" 2>&1 ||
        incomplete "Trace statistics failed. See nsys-stats.txt."
    else
      incomplete "SQLite export failed. See nsys-export.log."
      if [[ -f "$OUT/overlap.sqlite" ]]; then mv "$OUT/overlap.sqlite" "$OUT/partial.sqlite"; fi
    fi
  fi
else
  incomplete "Nsight Systems unavailable. See nsys-version.txt."
fi
python trace_report.py "$OUT/overlap.sqlite" --out "$OUT/trace-overlap.json" ||
  incomplete "Stream overlap unverified. See trace-overlap.json."
if ncu --version > "$OUT/ncu-version.txt" 2>&1; then
  ncu --query-metrics > "$OUT/available-metrics.txt" 2>&1 || incomplete "NCU metric query failed."
  # Replay can serialize kernels. Profile isolated, timed modes for pipe identity only.
  for mode in 01 02; do
    if [[ "$mode" == 01 ]]; then range=FP64_FEM; else range=BF16_TRAIN; fi
    sample_card
    ncu --nvtx --nvtx-include "A100_MEASURE/$range" --set basic --section ComputeWorkloadAnalysis \
      --section InstructionStats --launch-count 40 --export "$OUT/ncu-$mode" \
      python run.py "${args[@]}" --mode "$mode" --out "$OUT/ncu-$mode.json" > "$OUT/ncu-$mode.log" 2>&1 ||
      incomplete "NCU mode $mode failed. See ncu-$mode.log."
    [[ -s "$OUT/ncu-$mode.ncu-rep" ]] || incomplete "Missing NCU report for $mode."
  done
else
  incomplete "Nsight Compute unavailable. See ncu-version.txt."
fi
python dashboard.py "$OUT"
exit "$status"
