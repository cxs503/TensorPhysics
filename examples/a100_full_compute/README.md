# A100 Full-Compute Demo v0.3

One clamped elastic cube with a bonded material interface at y = 0.5. Each
case varies the two positive isotropic Young moduli and all three components
of uniform traction on x = 1. Poisson ratio is 0.3 and units are nondimensional.
The output is the three-component nodal displacement. This experiment targets
**one A100 SXM 80 GB**. Only CPU verification has been obtained so far.

For the separate SUBOFF mixed-adjoint experiment and simulator-specific Nsight
analysis see [A100-09 and trace analysis](SUBOFF09.md).

## Reproduce

From the TensorPhysics root, prepare clean checkouts of these public dependencies.
Python 3.12, NumPy, SciPy, pytest and PyTorch are required. Use a CUDA build on
A100. The demo checks the source digests of all directly loaded solver modules.

```bash
git clone https://github.com/cxs503/TensorFEM.git ../TensorFEM-a100
git -C ../TensorFEM-a100 checkout a6d81d659c7a888e874fbc85dd89aaf96cc04062
export TENSORFEM_SOURCE="$(realpath ../TensorFEM-a100)"
git clone https://github.com/cxs503/TensorData.git ../TensorData-a100
git -C ../TensorData-a100 checkout 3572e8dd8e846d569db16c64043ccf0f97466ba9
export TENSORDATA_SOURCE="$(realpath ../TensorData-a100)"
git clone https://github.com/cxs503/TensorBench.git ../TensorBench-a100
git -C ../TensorBench-a100 checkout c3992f272f2a24e32e5ae054236f55bf51c33435
export PYTHONPATH="$(realpath ../TensorBench-a100)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python - <<'PY'
import json
from tensorbench.runner import run_benchmark
spec = json.load(open("examples/a100_full_compute/benchmark.json"))
result = run_benchmark(spec, "/tmp/a100-bench", repetitions=2)
print(result["acceptance"])
assert result["acceptance"]["status"] == "passed"
PY
cd examples/a100_full_compute
python -m pytest -q . --ignore=test_suboff09.py  # SUBOFF dependencies in SUBOFF09.md
python cpu_campaign.py --out /tmp/a100-cpu-new
python dashboard.py /tmp/a100-cpu-new
```

The optional TensorData checkout adds a quarantined offline binding to each
CPU field archive. Reverify one with the command below. It checks training and
holdout digests separately. No external catalog or model service is written.
TensorBench writes a local metrics file in its working directory. Use a clean
checkout for each concurrent benchmark process.

```bash
python register_fields.py --data "$TENSORDATA_SOURCE" \
  --report /tmp/a100-cpu-new/mesh-8-04.json \
  --out /tmp/a100-cpu-new/mesh-8-04.binding.json --verify
```

## Single-card runbook

Only TensorFEM is required for this path. Use a fresh output directory on a full
exclusive GPU with counter permissions. Install Nsight Systems and Compute.
The optional nvidia-ml-py package enables UUID-bound board energy samples.

```bash
export CUDA_VISIBLE_DEVICES=0
N=12 CASES=32 GROUP=4 WIDTH=256 STEPS=8 HOLDOUT=8 MODEL=physics \
  bash profile.sh "$TENSORFEM_SOURCE" /tmp/a100-pilot
# In another terminal after the directory exists, open dashboard.html locally.
python dashboard.py /tmp/a100-pilot --watch
# Longer workload after the pilot succeeds. Adjust N to actual memory headroom.
N=24 CASES=64 GROUP=8 WIDTH=256 STEPS=16 SOAK_SECONDS=1800 \
  bash profile.sh "$TENSORFEM_SOURCE" /tmp/a100-long
```

The pilot is a diagnostic starting size. No optimal GPU batch size, occupancy
or throughput is assumed. Set MODEL=coordinate for the earlier neural-only model.
PROFILE=0 requests timing only. When profiling is requested, missing tools,
no counter access or an uninterpretable trace return a nonzero status and retain
the timing results and diagnostics. Preserve the entire directory including
NPZ weights, raw fields, manifests, logs and independent trace reports.

| Mode | Measured work |
| --- | --- |
| 01 | Cold FP64 FEM only |
| 02 | Online training on the same accepted labels, generated before timing |
| 03 | Serial combined work, first solve to last update |
| 04 | Two workers on separate CUDA streams, training the previous group while solving the next |
| 05 | Calibration on a separate seed with unchanged examples, optimizer groups and updates |
| 06 | Serial neural warm start, including prediction and FP64 correction costs |
| 07 | Online continuation of the same mesh, weights, optimizer and bounded history across fresh seeds |

Mode 05 selects the minimum median parallel time over three repeats per candidate.
Only the FEM microbatch changes. Each candidate is checked against scalar CG
for every field (relative L2 at most 1e-7) and for comparable held-out error.
The script then runs **five alternating serial/parallel pairs** on the evaluation
seed. A failed check aborts promotion. Use total accepted cases per timed
second at the same training budget. Compare 03 against 04 to isolate scheduling.
05 is pre-run calibration, not dynamic mid-kernel scheduling. 07 counts timed
windows only, including pipeline fill and drain, excluding holdout verification
and file writes. There is no process restart support. The 72 GiB limit is a
post-run PyTorch allocation gate and does not prevent out-of-memory errors.

### Hardware evidence

The dashboard requires matched hardware, model, solver pin, tasks, update count,
seeds, rehashed fields, equivalent reference fields and comparable prediction
quality. It reports no A100 ratio for CPU runs. A timing improvement alone
does not prove kernel overlap. `trace_report.py` uses the A100_MEASURE NVTX
range in the [Nsight Systems SQLite export](https://docs.nvidia.com/nsight-systems/AnalysisGuide/).
It correlates host launches to the FP64_FEM and BF16_TRAIN streams and computes
the intersection of kernel time intervals divided by the shorter stream's active
time. Ambiguous attribution is unverified. This measures kernel concurrency.
Inspect [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
separately for instruction types and execution pipelines. Replay can change
timing. No timeline, occupancy or utilization can be inferred from data types.
[Board energy](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)
is the difference of cumulative NVML counters around each synchronized window.
An unavailable or unresolved counter remains null. Neither whole-board energy nor
the nvidia-smi telemetry isolates another process sharing the card.

### Numerical controls and limits

TensorFEM supplies HEX8 quadrature, sparse assembly, original scalar CG and
independent batched Jacobi-PCG. For each column j the phase contributions
apply E1[j] K1 x[j] + E2[j] K2 x[j] with clamped rows replaced by identity.
Two sparse matrix–matrix operations share the sparsity patterns. Coefficients,
residuals and convergence masks are per column. This is independent PCG,
not a block Krylov recurrence. Every 8 steps by default the solver checks
the true residual and can restart a prematurely converged column. The demo
rechecks true per-case residuals at 1e-8. Independent NumPy quadrature and
SciPy direct solves exercise 81 and 375 DOF, reaction and energy balance.
The larger holdouts compare to scalar CG using the same discretization.

The physics model is an experimental control variate. Its neural component
is linear in the traction and homogeneous of degree -1 in the joint stiffness
scale. It corrects a degree-12 polynomial fit in the normalized modulus
contrast using only the last 64 accepted labels. Each batch is assimilated
after training. The inference rule is N(p) + W(p)[U - N(P)]. A separate
W(p)U ablation quantifies the snapshot contribution. GPU training uses
BF16 autocast with FP32 optimizer/loss and FP64 snapshot fits. With --save-fields
the archive includes numeric weights and the online window. Use
`reload_operator(record, archive_path)` to replay inference on CPU.

[CPU verification](cpu-verification.json), seed 86327, 64 training cases,
256 updates, 32 untouched cases per grid. Modes 03 and 04 returned identical
training fields on this CPU. The two grids use the same held-out parameters.

| DOF | Cold CG total | Snapshot only | Hybrid | Max hybrid L2 before correction | Max after correction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 375 | 2279 | 138 | 138 | 3.17e-8 | 5.48e-10 |
| 2187 | 4521 | 261 | 261 | 2.23e-8 | 5.92e-10 |

The snapshot fit explains the iteration reduction on these holdouts. There is
no incremental neural benefit in the iteration totals. These counts exclude
training and inference time. They do not establish end-to-end acceleration.
The fixed geometry, two phases, linear loads and narrow parameter range favor
interpolation. No generalization to arbitrary material fields, high-order FEM,
mesh convergence, experimental validation or engineering qualification is claimed.
The earlier `cpu.json`, `cpu-training.json` and `verification.json` retain the
original v1 experiment results. TensorAI4S cylinder-specific weights and private
source are not dependencies of this public experiment.
