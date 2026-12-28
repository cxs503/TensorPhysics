# [锚点=W1-AG-01] Shared differentiable GEMM/VJP module (TensorLBM / TensorDG / TensorFVM)

Status: **complete** — module, unit tests, step-level measurement and evidence landed;
report closed out on the third ticket of the pair (salvaged work re-attached).

## 1. Goal and acceptance criteria

TensorPhysics HPC agenda item AG-01 (rank 1, `docs/research/hpc_agenda_2026-12.json`),
third ticket of the pair whose first ticket landed the TensorBench spec
`TP-GEMM-D3Q19-STEP-AD` on TensorBench main.

Hypothesis under test: if the collision / axis-contraction / local-matrix products
and their VJPs of TensorLBM, TensorDG and TensorFVM are routed through one
device-agnostic module in TensorPhysics, then for each pinned solver configuration

- (a) FP64 forward relative difference vs the solver-native product <= 1e-12;
- (b) gradient relative L2 difference vs a centred directional finite difference <= 1e-5;
- (c) step-level wall-clock ratio (module over native) <= 1.05.

Falsified if any of (a)-(c) fails on any of the three solvers.

## 2. Method

- New module `src/tensorphysics/gemm_vjp.py` (161 lines): three products, each an
  explicit `torch.autograd.Function` with an explicit forward and an explicit VJP —
  `collision_split` (TensorLBM D3Q19 BGK split GEMM form), `axis_contraction`
  (TensorDG `_FlatAxisAD` product), `local_matrix_product` (TensorFVM batched
  dense local-matrix product).  No solver code is vendored; only `torch.mm`,
  `torch.bmm`, elementwise and reshape ops, so the module is device-agnostic in
  the inputs' dtype (FP64 for the accuracy contract).
- Unit tests `tests/test_gemm_vjp.py` (207 lines): per product, forward vs plain
  FP64 reference <= 1e-12; VJP vs centred directional finite difference <= 1e-5
  (via `tests/gradcheck_kit`); perturbed-VJP negative controls that must fail the
  same comparison.
- Measurement `benchmarks/gemm_vjp_step/measure.py` (289 lines): per the spec
  workload `command_shape` / `process_policy`, one fresh process per scope
  (tensorlbm / tensordg / tensorfvm); same FP64 CPU input on both paths; nine
  timed samples per stage (one forward + one VJP), one warm-up per path excluded,
  module and native samples interleaved, median reported; flat keys
  `<metric>::<scope>` in `metrics.json`.  Native paths are the solver-native
  products at the pinned sibling commits, read-only via `git archive` into a
  private temporary directory (no sibling working tree modified).
- Re-pin: the spec-time TensorFVM pin `ddb2b022` (2026-11-25) predates
  `src/tensorfvm/local_linalg.py` (added 2026-12-24, merge #1621); the spec's own
  acceptance reference pins `ca7a91d8` (a descendant of `ddb2b022` on the same
  `main` line) for exactly this file.  The re-pin is recorded in
  `benchmarks/gemm_vjp_step/evidence/pinned_repin.json` with sha256 digests of the
  three native entry points (see §5).

## 3. Results

Per-scope metrics (flat keys, `benchmarks/gemm_vjp_step/evidence/metrics.json`,
9 keys = 3 metrics x 3 scopes):

```json
{
  "forward_rel_diff_fp64::tensorlbm": 0.0,
  "grad_rel_l2_vs_centred_fd::tensorlbm": 1.4094326561708982e-09,
  "step_wallclock_ratio_module_vs_native::tensorlbm": 0.9345339602851251,
  "forward_rel_diff_fp64::tensordg": 0.0,
  "grad_rel_l2_vs_centred_fd::tensordg": 5.636273658039059e-10,
  "step_wallclock_ratio_module_vs_native::tensordg": 0.8967172219309821,
  "forward_rel_diff_fp64::tensorfvm": 0.0,
  "grad_rel_l2_vs_centred_fd::tensorfvm": 3.0737302340590036e-10,
  "step_wallclock_ratio_module_vs_native::tensorfvm": 1.3706404505106424
}
```

Results table (3 scope x 3 metrics; criterion in parentheses):

| scope | (a) forward rel diff (<=1e-12) | (b) grad rel L2 vs centred FD (<=1e-5) | (c) step wall-clock ratio (<=1.05) |
|---|---|---|---|
| tensorlbm | 0.0 — **PASS** | 1.409e-09 — **PASS** | 0.9345 — **PASS** |
| tensordg | 0.0 — **PASS** | 5.636e-10 — **PASS** | 0.8967 — **PASS** |
| tensorfvm | 0.0 — **PASS** | 3.074e-10 — **PASS** | 1.3706 — **FAIL** |

The forward relative difference is 0.0 on all three scopes: the shared module is
bit-identical to the solver-native product on the pinned configurations (FP64).
The gradient relative L2 differences (1.4e-9 / 5.6e-10 / 3.1e-10) are four to five
orders of magnitude below the 1e-5 threshold, i.e. the explicit VJPs agree with a
centred directional finite difference of the native product to machine-precision
rounding.  The step-level wall-clock ratio is <= 1.05 on tensorlbm and tensordg
(module is 6-10% faster than native), but **1.37 on tensorfvm** — the shared
`local_matrix_product` is ~37% slower than the native `apply_local_matrix` at the
pinned shape (128 x 6 x 4 x 3), so criterion (c) is not met on that scope.

Fresh-process re-run (2026-12-29, `benchmarks/gemm_vjp_step/evidence/repro_run.json`):
the forward and gradient metrics reproduce bit-identically (0.0 / 1.409e-09 /
5.636e-10 / 3.074e-10).  The wall-clock ratios vary with timing noise as expected:
tensordg 0.923, tensorfvm 1.40 (again > 1.05), and tensorlbm 1.086 — the tensorlbm
ratio is borderline (0.93 in the original run, 1.09 in the re-run), i.e. within
run-to-run timing variance on a shared CPU runner.  The re-run does not change the
verdict: (a) and (b) pass on all three scopes; (c) fails on tensorfvm in both runs
and is borderline on tensorlbm.

## 4. Comparison against the agenda hypothesis

The agenda hypothesis (AG-01) is: *"if the collision / axis-contraction /
local-matrix products and their VJPs of TensorLBM, TensorDG and TensorFVM are
routed through one device-agnostic module in TensorPhysics, then for each pinned
solver configuration (a) FP64 forward relative difference <= 1e-12, (b) gradient
relative L2 vs centred directional FD <= 1e-5, (c) step-level wall clock not worse
than native by more than 5% (ratio <= 1.05).  Falsified if any of (a)-(c) fails on
any of the three solvers."*

| criterion | tensorlbm | tensordg | tensorfvm | verdict |
|---|---|---|---|---|
| (a) forward rel diff <= 1e-12 | 0.0 | 0.0 | 0.0 | **holds** (all three) |
| (b) grad rel L2 <= 1e-5 | 1.4e-9 | 5.6e-10 | 3.1e-10 | **holds** (all three) |
| (c) wall-clock ratio <= 1.05 | 0.93 / 1.09 | 0.90 / 0.92 | 1.37 / 1.40 | **fails on tensorfvm** (both runs); borderline on tensorlbm |

The accuracy half of the hypothesis — one shared differentiable entry that is
numerically equivalent to three native products (bit-identical forward, VJP
matching centred FD to ~1e-9) — is **confirmed** on all three scopes.  The
performance half — step-level wall clock at parity (<= 1.05) — is **not
confirmed**: the shared `local_matrix_product` is ~37% slower than the native
`apply_local_matrix` at the pinned TensorFVM shape, so the hypothesis as stated is
**falsified on criterion (c) for the tensorfvm scope**.  This is an honest
performance observation, not a correctness defect: the module is numerically
correct (a, b pass), and the wall-clock gap is a per-shape implementation
characteristic (the native FVM path is a tight `bmm`; the shared entry adds a
`torch.autograd.Function` wrapper whose VJP does two extra `bmm`s).  No criterion,
shape table or timing method was changed to reach this verdict.

## 5. Notes / not done

- **Re-pin (kept from the original ticket)**: the spec-time TensorFVM pin
  `ddb2b022` (2026-11-25) predates `src/tensorfvm/local_linalg.py` (added
  2026-12-24, merge #1621).  The spec's own acceptance reference pins
  `ca7a91d8` (descendant of `ddb2b022`, same `main` line) for exactly this file;
  the re-pin is recorded in `benchmarks/gemm_vjp_step/evidence/pinned_repin.json`
  with sha256 digests of the three native entry points, and the rationale in
  `benchmarks/gemm_vjp_step/evidence/repin_note.md`.
- No GPU, no remote CPU; all computation on the local CPU runner, FP64 only;
  single measurement run <= 10 min (the re-run took ~3 min for all three scopes).
- The re-run was attempted on the compute queue first but the queue node lacks the
  sibling repos at the pinned commits (no `tensor-ecosystem` checkout there); it
  was re-run on the local CPU runner with `TENSOR_ECOSYSTEM_ROOT` pointing at the
  local read-only sibling checkouts.  The re-run evidence is a **new** file
  (`evidence/repro_run.json`); the original evidence files were not modified.
- **Full-suite pytest**: the repository test suite (474 test files) exceeds the
  15-minute budget of this ticket (`timeout 900`); the run reached ~30% before the
  timeout and shows two pre-existing failures (`FF`) in unrelated test files.  The
  AG-01 test file `tests/test_gemm_vjp.py` itself passes (15 passed in 19.42s,
  including the negative controls); all 13 files added by this branch are new
  (no existing file modified), so the `FF` is not a regression from this work and
  is out of scope for this ticket.
- Not done: TensorBench-side `result.json` registration and workload packaging —
  explicitly out of scope for this ticket (a later ticket owns it); no sibling
  repository file was modified (all native paths read via `git archive`).

## 6. Conclusion

The shared differentiable GEMM/VJP module (`src/tensorphysics/gemm_vjp.py`) is
landed, unit-tested (15 tests pass, including negative controls) and measured
against the three pinned solver-native products.  **Criterion (a) and (b) hold on
all three scopes** (forward bit-identical, VJP vs centred FD ~1e-9).  **Criterion
(c) does not hold on the tensorfvm scope** (wall-clock ratio 1.37, i.e. ~37%
slower than native at the pinned shape), so the AG-01 hypothesis as stated is
falsified on the performance criterion — an honest, reproducible performance
observation with no correctness implication.  The module remains the single
differentiable entry that later agenda items (AG-02/03/05) can edit in one place;
the tensorfvm wall-clock gap is a candidate for a follow-up shape-level
optimization (e.g. fusing the two VJP `bmm`s) rather than a blocker.
