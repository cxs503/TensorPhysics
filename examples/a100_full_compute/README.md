# A100 Full-Compute Demo v0.1

**Status:** real CPU correctness, CUDA path unexecuted, no GPU utilization/acceleration claim.
TensorPhysics owns the campaign, TensorFEM owns the discretization. The demo directly
uses pinned TensorFEM HEX8 quadrature, sparse assembly, sparse matvec and CG.
Two phase moduli and three end-face traction components vary per case; fixed unit
cube with clamped x=0 and perfectly bonded y=0.5 interface, Poisson ratio 0.3.
This is nondimensional linear elasticity, not a qualified engineering composite model.
The learned coordinate-conditioned branch/trunk operator predicts displacement,
and its guess is corrected by the same FP64 CG; no unverified prediction is
accepted as an engineering result. A100 BF16 autocast applies to training; no FP8.

## Run

```bash
git clone https://github.com/cxs503/TensorFEM.git ../TensorFEM-a100
git -C ../TensorFEM-a100 checkout 32727acf858ee68ad5d6c3f7fdebc98b1219dd08
export TENSORFEM_SOURCE="$(realpath ../TensorFEM-a100)"
cd examples/a100_full_compute
python -m pytest -q test_demo.py
python run.py --fem "$TENSORFEM_SOURCE" --out cpu-replay.json
python dashboard.py .
# Exclusive single A100 80GB (check nvidia-smi -q for SXM, MIG disabled).
N=12 CASES=32 GROUP=4 WIDTH=256 STEPS=8 bash profile.sh "$TENSORFEM_SOURCE" /tmp/a100-evidence
# Sustained series of complete campaigns, not a continuous single training job:
python run.py --fem "$TENSORFEM_SOURCE" --device cuda:0 --mode 07 --n 12 --cases 32 --width 256 --min-seconds 1800 --out sustained.json
```

Dependencies: Python 3.12, PyTorch (CPU or A100-compatible CUDA build), NumPy,
SciPy, pytest. CUDA profiling requires Nsight Systems/Compute and hardware counter
permissions. If refused, retain failure logs and run PROFILE=0 for timing only.
Use an exclusive full GPU (not MIG); CUDA visible device count checked at runtime.
The script does not verify SXM vs PCIe automatically; validate hardware manifest.
NVIDIA references: [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics),
[Nsight Compute](https://docs.nvidia.com/nsight-compute/ComputeTriage/).

## Evidence protocol

01 FP64 solves; 02 low-precision training (same labels produced before timing);
03 serial combined; 04 two CPU submission workers with CUDA streams, consumes
previous accepted group while solving next; 05 scan group sizes with *matched*
serial controls (different group sizes are separate learning workloads);
06 serial warm start; 07 repeated campaigns, not yet a persistent learner.
The final training group drains the pipeline. Startup/warmup/holdout excluded
from timed work; warm-up is a real solve/train on a separate seed then discarded.
All holdout cases use a separate seed and are never trained on. Report loss,
holdout field error, corrected cold/warm difference, iteration count, elapsed
time, peak allocated bytes and data checksum. A checksum difference on CUDA is
not necessarily invalid; compare fields, and do not promote without independent
GPU numerical verification. The CPU suite separately assembles quadrature in
NumPy/SciPy and checks two meshes, reaction balance, energy, and dense FEM oracle.

03/04 must match work counts, parameters, model, data ordering and stopping
criteria. Require five or more warm repeated paired runs for a publication
claim; three pairs are an initial screening. Group scan does not automatically
select a winner: choose only among matched comparisons with validated holdout
quality. The profile script saves paired raw NPZ fields; the dashboard refuses
a timing ratio without matched work, displacement equivalence (relative L2
<=1e-7 per case), and comparable holdout errors. Use separate tuning and final evaluation seeds before publication.
Do not compare 01 versus 04 as equivalent work. A100-06 cannot claim speedup
if cold/warm iterations do not improve or training overhead dominates.
For GPU launch overlap use Nsight timeline and sampled device-wide GPU metrics;
NCU replay is for isolating instruction pipes, never proof of concurrent execution.
The raw nvidia-smi CSV is whole-process telemetry, not phase-integrated energy.
Do not add utilization percentages or conflate dtype with physical execution pipe.
No forced FP32/INT8 or dummy work; these pipelines are observed, not guaranteed.
Current sparse CG synchronizes on residual each iteration; PCIe/control overhead
and sparse bandwidth may prevent GPU saturation. First hardware experiment decides
whether to move to block-CG/high-order element operators or a different workload.
No claim of full GPU resource usage until hardware evidence supports it.

## Ecosystem audit and boundaries

- TensorFEM main pinned above; `solid3d.py` / `sparse_core.py` hash checked.
- TensorPhysics `pcg.py` and `examples/infra04_active_pcg.py` examined;
  keep sparse solver in TensorFEM, reuse pinned upstream loading pattern.
- TensorAI4S `neural/rom.py` uses snapshot-based training/holdout/feedback;
  its cylinder-specific model is not a reusable elasticity operator; new demo
  model is experimental, move to TensorAI4S only after qualification.
- TensorData README describes immutable dataset and model registry; not yet
  registered by this demo. Data checksum is provisional, not a registry ID.
- TensorBench `examples/hello-benchmark.json` confirms command-based runner;
  local spec below wraps the demo. No claim of registration or service write.
- Dashboard is offline evidence viewer, not real-time hardware monitoring.

## CPU evidence (2026-12-26)

Two tests passed; four independent comparisons at 81 and 375 DOF have
maximum relative displacement L2 8.09e-11. The 8-case pipeline has
maximum true residual 9.18e-10. Initial training with normalized inputs
(64 cases, 375 DOF, 256 updates) gives held-out L2 errors of 32.6% and 7.23%;
cold CG 72/72 iterations vs neural warm CG 73/73. **No neural acceleration.**
This motivates a more physical parameterization and reduced-basis baseline.
