# A100-09 · SUBOFF mixed precision adjoint

This is a short, discrete shape-sensitivity verification using the production
TensorLBM soft-wall bare-hull solver. Only the backward products of constant
collision matrices change precision. The forward trajectory, geometry and
drag probe stay in FP64. The primary observable is the derivative of mean
drag coefficient with respect to a length-to-diameter multiplier at 1.
The startup transient and under-resolved grids cannot establish physical
drag accuracy, high-Reynolds-number applicability or a successful design.

## Reproduce

Use Python 3.12, PyTorch, numpy, matplotlib, einops, tqdm and pytest.
Start from this directory with a clean checkout of TensorLBM.

```bash
git clone https://github.com/cxs503/TensorLBM.git ../../../TensorLBM-09
git -C ../../../TensorLBM-09 checkout ed45e78a3b1376480ed46f7191f2998481976c4f
export PYTHONPATH="$(realpath ../../../TensorLBM-09/src)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q test_suboff09.py test_trace_report.py
python suboff09.py --device cpu --L 8 --steps 3 --repeats 5 --output /tmp/suboff09-cpu.json
```

The checked-in CPU report uses Re 1000. Both centered differences
(h = 1e-4 and 5e-5) recompute the full forward objective on fresh geometries.
The maximum FP32 adjoint relative discrepancy was 2.10e-9 or less against
FP64 and 4.43e-8 or less against finite differences. The CPU timing ratio
was 0.984, with no demonstrated acceleration. Timings cover rollout, probe
and differentiation, excluding geometry construction and finite differences.

## A100 agent

Use an exclusive A100 SXM 80 GB allocation with one CUDA device visible.
Confirm the driver responds before starting. Keep the CUDA build of PyTorch
with BF16 matrix multiplication and FP32 output support. From the same
directory with the previous environment variables set, run the following
in Bash. Keep this output separate from the FEM campaign.

```bash
set -euo pipefail
out="$(mktemp -d)"
echo "$out"
timeout -k 5s 20s nvidia-smi -q > "$out/gpu.txt"
git rev-parse HEAD > "$out/demo-revision.txt"
git -C "$PYTHONPATH" rev-parse HEAD > "$out/lbm-revision.txt"
python suboff09.py --device cuda --L 8 --steps 3 --repeats 1 \
  --modes float64,float32,bfloat16 --output "$out/smoke.json"
python suboff09.py --device cuda --L 40 --steps 10 --repeats 5 \
  --modes float64,float32,bfloat16 --output "$out/suboff09.json"
```

CUDA enables gradient checkpoint replay. The CLI disables TF32. No precision
fallback is allowed. Each backend is warmed up separately, then repeated in
alternating order. Check absolute forward difference ≤ 1e-12 and relative
gradient errors against both differences and the paired FP64 result
≤ 1e-5 for FP64/FP32 and ≤ 1e-2 for BF16. A failed numerical gate writes the
negative report and exits nonzero. Unsupported hardware or an unresolved
difference aborts the experiment. Keep logs and raw JSON in the evidence PR.
Report the median paired time ratio only after all gates and at least five
repetitions. These comparisons run sequentially and do not measure overlap.

## Nsight Systems trace analysis

The FEM default is unchanged. For a separate TGV run with one A100_MEASURE
window and disjoint FP64_TGV and BF16_TRAIN streams use

```bash
python trace_report.py dual.sqlite --solver-range FP64_TGV --out trace-overlap.json
```

A missing trace, ambiguous mapping or unexpected stream returns unverified
and exits with status 2. Kernel overlap alone cannot establish useful
throughput or instruction-pipe utilization.
