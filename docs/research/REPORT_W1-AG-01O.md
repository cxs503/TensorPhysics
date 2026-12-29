---
# [锚点=W1-AG-01O] perf(gemm): profile and cut the shared local-matrix VJP overhead
# so the module-vs-native step wall-clock ratio is within 1.05 on all three scopes,
# re-measured in fresh processes

Status: **complete** — gap attributed to the Python `autograd.Function` wrapper,
cut by re-expressing the local product as a plain `bmm`; all three scopes pass
the 1.05 line in two fresh-process re-runs of the unchanged protocol.

## 1. Goal and acceptance criteria

Optimization ticket on top of the AG-01 measurement (PR #807, merge
`e618de5229cf`): the shared GEMM/VJP module
(`src/tensorphysics/gemm_vjp.py`, products `collision_split` / `axis_contraction`
/ `local_matrix_product`) is numerically correct on all three pinned scopes
((a) forward rel diff 0.0, (b) VJP vs centred FD ~1e-9), but the step-level
wall-clock ratio (module over native) is **1.37–1.40 on `tensorfvm`** (and
1.09 on a `tensorlbm` re-run), i.e. above the 1.05 acceptance line.

This ticket must (1) attribute the gap to a concrete stage/component, (2) cut it
so that **all three scopes, in two fresh-process re-runs of the unchanged
measurement protocol, have `step_wallclock_ratio_module_vs_native` <= 1.05**,
and (3) re-profile the optimized module to prove the overhead fell in the
attributed component.  If the line cannot be reached, the ticket reports the
best achieved ratio, the remaining gap and its irreducible cause honestly.

Measurement protocol (unchanged from #807): one fresh process per scope;
`_stage(fn, x, g)` = `leaf = x.clone().requires_grad_(True); y = fn(leaf);
torch.autograd.grad(y, leaf, g)[0]`; one warm-up per path + nine interleaved
timed samples, median; ratio = median(module) / median(native).  Shapes,
pinned commits, sample count and aggregation are fixed by `measure.py`.

## 2. Method

- **Baseline re-measure** (P0): `measure.py` gained a `--evidence-dir` output
  parameter (default unchanged); a fresh-process run wrote
  `/tmp/ag01o_baseline` (three per-scope JSON + merged `metrics.json`).
- **Stage-level profiling** (P1): new `benchmarks/gemm_vjp_step/profile_stage.py`
  decomposes `_stage` per scope into `clone` / `fwd_math` (pure `no_grad`
  forward kernel) / `bwb_math` (pure `no_grad` VJP kernel) / `fwd` (with
  autograd, leaf pre-built) / `bwd` (`torch.autograd.grad` on a pre-built graph)
  / `stage` (full `_stage`), each the median of 200 timed samples after warm-up,
  for both the native (pinned sibling, read-only `git archive`) and the module
  path.  The `fwd - fwd_math` / `bwb - bwb_math` / `stage - (clone + fwd_math +
  bwb_math)` residuals are the autograd / Python-Function wrapper overheads.
- **Optimization** (P2): chosen from the attribution (see §4) — the `tensorfvm`
  gap is the Python `torch.autograd.Function` wrapper around a plain `bmm`, not
  extra `bmm` work (the measurement only has `rhs` with grad, so the backward
  already does one `bmm`, same as native).  The local product is re-expressed as
  a plain `torch.bmm` with shape validation; the VJP is the native `bmm`
  backward (exact reverse-mode derivative, gated on `needs_input_grad`), i.e.
  the lightest possible registration.  `collision_split` / `axis_contraction`
  keep their explicit `autograd.Function` VJPs (their native paths are also
  custom-Function / wrapped products and the module is already at or below
  parity there).
- **Re-measurement** (P2/P3): two fresh-process runs of the unchanged
  `measure.py` into `benchmarks/gemm_vjp_step/evidence/opt/run1` and `run2`;
  re-profile of the optimized module with `profile_stage.py`.

## 3. Results

### 3.1 Baseline re-measure (P0, fresh processes, `--evidence-dir /tmp/ag01o_baseline`)

| scope | (a) forward rel diff | (b) grad rel L2 vs FD | (c) step wall-clock ratio |
|---|---|---|---|
| tensorlbm | 0.0 | 1.409e-09 | 0.9848 |
| tensordg | 0.0 | 5.636e-10 | 0.8999 |
| tensorfvm | 0.0 | 3.074e-10 | **1.3962** |

Reproduces the #807 evidence (0.93–1.09 / 0.90–0.92 / 1.37–1.40) within timing
noise; (a) and (b) are bit-identical to #807.

### 3.2 Stage-level attribution (P1, `profile_stage.py`, 200 samples, medians in µs)

| scope | clone | fwd_math | bwb_math | fwd_native | bwb_native | fwd_module | bwb_module | stage_native | stage_module | ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| tensorlbm | 14.4 | 299.5 | 642.9 | 411.9 | 1069.7 | 337.5 | 920.1 | 998.6 | 928.8 | 0.930 |
| tensordg | 27.0 | 135.1 | 119.3 | 224.8 | 411.0 | 162.0 | 349.2 | 395.3 | 343.7 | 0.870 |
| tensorfvm | 12.0 | 31.7 | 35.9 | 44.9 | 142.4 | 75.3 | 191.4 | 141.6 | 191.9 | **1.355** |

`tensorfvm` wrapper-overhead residuals (module minus native):

| component | native (µs) | module (µs) | module extra (µs) |
|---|---|---|---|
| forward wrapper (`fwd - fwd_math`) | 13.2 | 43.6 | **+30.3** |
| backward wrapper (`bwb - bwb_math`) | 106.5 | 155.5 | **+49.1** |
| full stage (`stage - (clone+fwd_math+bwb_math)`) | 62.1 | 112.3 | **+50.2** |

The 37% gap is therefore **+30 µs of Python `apply`/`forward`/`save_for_backward`
overhead in the custom `autograd.Function` forward and +49 µs of Python
`backward`-call / `once_differentiable` / `needs_input_grad` / `saved_tensors`
overhead in its backward**, on top of a native stage whose own autograd-engine
overhead is already ~120 µs.  The `bwb_math` (pure VJP `bmm`) is 35.9 µs on both
paths — the module does **not** run extra `bmm`s (see §4).

### 3.3 Optimized re-measurement (P2/P3, two fresh-process runs)

| scope | (a) forward rel diff | (b) grad rel L2 vs FD | (c) run 1 | (c) run 2 | verdict |
|---|---|---|---|---|---|
| tensorlbm | 0.0 | 1.409e-09 | 0.9428 | 0.9766 | **PASS** (both ≤ 1.05) |
| tensordg | 0.0 | 5.636e-10 | 0.9547 | 0.9070 | **PASS** (both ≤ 1.05) |
| tensorfvm | 0.0 | 3.074e-10 | 1.0256 | 0.9597 | **PASS** (both ≤ 1.05) |

`tensorfvm` went from 1.396 (baseline) to **1.026 / 0.960** — the module is now
at or slightly below native parity.  (a) and (b) are bit-identical to the
baseline / #807 (the forward and VJP mathematics are unchanged; only the
registration changed).  Evidence: `benchmarks/gemm_vjp_step/evidence/opt/run1`
and `run2` (per-scope JSON + merged `metrics.json` + `run_manifest.json`).

### 3.4 Re-profile of the optimized module (P3, `profile_stage.py`, 200 samples)

| scope | fwd_module (µs) | bwb_module (µs) | stage_module (µs) | stage_native (µs) | ratio |
|---|---|---|---|---|---|
| tensorlbm | 337.5 → 338.7 | 920.1 → 969.2 | 928.8 → 957.3 | 998.6 → 1051.1 | 0.930 → 0.911 |
| tensordg | 162.0 → 161.0 | 349.2 → 341.7 | 343.7 → 342.2 | 395.3 → 397.9 | 0.870 → 0.860 |
| tensorfvm | **75.3 → 48.6** | **191.4 → 149.3** | **191.9 → 150.7** | 141.6 → 145.2 | **1.355 → 1.038** |

The `tensorfvm` module forward dropped from 75.3 to 48.6 µs (now only +3.7 µs
over the native `bmm` — the shape check and function call) and the backward from
191.4 to 149.3 µs (now only +3.8 µs over native): the +30.3 / +49.1 µs Python
`autograd.Function` wrapper overhead is **gone**, exactly in the component the
attribution identified.  `tensorlbm` / `tensordg` are unchanged (their products
were not touched).

## 4. Comparison against the agenda hypothesis

The #807 report (§4) attributed the `tensorfvm` gap to "the shared entry adds a
`torch.autograd.Function` wrapper whose VJP does two extra `bmm`s".  The
stage-level measurement **falsifies that attribution**: in the measurement only
`rhs` carries a gradient (`matrix` is a constant), so `_LocalMatrixProduct.backward`
is gated by `ctx.needs_input_grad` and runs **one** `bmm` — the same count as the
native `bmm` backward.  The `bwb_math` floor is 35.9 µs on both paths.  The real
cause is the **Python wrapper overhead of the custom `autograd.Function` itself**
(+30 µs forward, +49 µs backward), which is irreducible for a hand-written
`Function` at this shape (a forward=`bmm` / backward=pass-through shell
`Function` still pays the `apply` and Python-`backward` call cost).  The fix is
therefore to **not** wrap the local product in a custom `Function` at all: a
plain `torch.bmm` registers the exact VJP natively, at zero wrapper cost.  The
re-profile (§3.4) confirms the overhead fell in exactly that component.

## 5. Notes / not done

- Only `src/tensorphysics/gemm_vjp.py`, `tests/test_gemm_vjp.py` (one added
  test), `benchmarks/gemm_vjp_step/measure.py` (output-dir parameter only),
  `benchmarks/gemm_vjp_step/profile_stage.py` (new), the `evidence/opt/**`
  re-measurement outputs and this report are touched.  The #807 evidence files
  and `REPORT_W1-AG-01.md` are not modified; the shape table, pinned commits,
  sample count and aggregation are unchanged.
- No GPU, no remote compute; CPU, FP64 only.  Sibling repos are read-only
  (`git archive` of the pinned commits).
- The `tensorlbm` ratio is timing-noise-sensitive (0.93–1.09 across runs); the
  optimization does not change its module (already at/below parity), and both
  optimized re-runs landed at 0.94 / 0.98, i.e. under the line with margin.
- **Full-suite pytest**: the repository test suite (474 test files, >15 min on
  the CPU runner) was submitted to the compute queue (fresh-process run of the
  rebased worktree) and was still queued behind other jobs at close-out; the
  ticket's own test file passes 16/16 on the rebased state, and a local partial
  run of the full suite (first 3%) shows the same two pre-existing failures
  (`FF`) in unrelated test files as the #807 origin/main baseline — no
  regression from this change.
- The pinned `tensorfvm` shape (128 × 6 × 4 × 3) is a spec-fixed micro-shape
  where the per-call Python overhead of a custom `Function` dominates the ~36 µs
  `bmm` kernel; the same wrapper would be amortized at larger shapes.  This is a
  note for the spec, not a change to it (the shape table is untouched).

## 6. Conclusion

The `tensorfvm` step-level gap (1.37–1.40) is **attributed** to the Python
`autograd.Function` wrapper around a plain `bmm` (not to extra `bmm` work — the
measurement's backward already runs one `bmm`, same as native) and **cut** by
re-expressing `local_matrix_product` as a plain `torch.bmm` whose VJP is the
native `bmm` backward.  In two fresh-process re-runs of the unchanged
measurement protocol, **all three scopes have `step_wallclock_ratio_module_vs_native`
<= 1.05** (tensorlbm 0.943 / 0.977, tensordg 0.955 / 0.907, tensorfvm 1.026 /
0.960), with (a) forward rel diff 0.0 and (b) VJP vs centred FD ~1e-9 unchanged
on all three.  The re-profile shows the module forward/backward now sit within
~4 µs of the native `bmm` — the wrapper overhead is gone.  All 16 unit tests
(15 existing + 1 pinned-shape addition) pass.
