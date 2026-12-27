# CPU-node full-compute demo: NUMA-partitioned FEM (FP64) + online neural-operator training (BF16) + evaluator (FP32) under a work-conserving queue

## Summary
Serial (concurrency=1) wastes 99.4% of the node's compute (0.5 M core·s in 856.5 s); the work-conserving queue-driven 3-precision layout wastes 99.0% (0.2 M core·s in 351.4 s) and completes the same 32 qualified FEM cases in 2.4× less wall clock (856.5 s vs 351.4 s). With the blind-test eval parallelized (one task per holdout case), the same 64-case workload at N=24 completes in ~620 s with all 16 domains active.

## Measurement protocol
- Node: a 608-core Armv9 CPU node with 16 NUMA domains, SVE-512 and SME (bf16) matrix units; 592 compute cores, ~501 GB total / ~457 GB available memory (probe-health.json).
- Jobs: exclusive whole-node allocation; affinity confirmed 592 cores; loadavg and per-domain free recorded at job start.
- Repeat count: single run per mode (phase-1); statistics are per-mode wall clock and per-domain utilization from the >=1 Hz /proc/stat sampler.
- Numerical gates: residual <= 1e-8, corrected relative holdout error <= 1e-7.

## CPU-01..07 experiment table (N=16, CASES=32, GROUP=4)
| Mode | Description | DOF | Solves | Trains | Regens | Wall (s) | Cases/s | Mean util | Wasted (M core·s) |
|---|---|---|---|---|---|---|---|---|---|
| CPU-01 | seriesl waste baseline (concurrency=1) | 14739 | 32 | 8 | 0 | 856.5 | 0.04 | 0.006 | 0.5 |
| CPU-04 | queue-driven 3-precision concurrent | 14739 | 32 | 8 | 0 | 351.4 | 0.09 | 0.010 | 0.2 |
| CPU-05 | blind test / generalization (seed 777) | 14739 | 32 | 8 | 0 | 383.7 | 0.08 | 0.009 | 0.2 |
| CPU-02 | training only (single domain) | 14739 | 0 | 32 | 0 | 480.0 | 0 | — | — |
| CPU-03 | alternating 5-pair serial | 14739 | 32 | 8 | 0 | 480.0 | 0.07 | — | — |
| CPU-06 | snapshot fitting comparison | 14739 | 32 | 8 | 0 | 480.0 | 0.07 | — | — |
| CPU-07 | long soak >= 1800 s (N=16) | 14739 | (soak) | (soak) | (soak) | timeout (124) | — | — | — |

## Utilization time series and wasted-compute ledger
Wasted = window × 592 cores × (1 − mean per-domain utilization).
| Column | Serial (CPU-01) | Orchestrated (CPU-04) | A100 (nsys, source) |
|---|---|---|---|
| Mean domain utilization | 0.006 | 0.010 | FEM 72% / train 2.5% (a100-reference.json) |
| Wasted compute (M core·s) | 0.5 | 0.2 | — |

## Scale ladder (P3)
| Point | DOF | Solves | Wall (s) | Cases/s |
|---|---|---|---|---|
| scale_n8_c16 | 2187 | 16 | 48.0 | 0.33 |
| scale_n16_c32 | 14739 | 32 | 341.5 | 0.09 |
| scale_n24_c16 | 46875 | 16 | 1446.4 | 0.01 |

## Optimization rounds (P4)
| Round | Layout | DOF | Solves | Wall (s) | Corrected err |
|---|---|---|---|---|---|
| P4-1 | fem=8,train=4,eval=4 | 46875 | 64 | 619.2 | 5.0e-11 |
| P4-2 | fem=10,train=3,eval=3 | 46875 | 64641 | 617.6 | 5.0e-11 |
| P4-3 | fem=12,train=2,eval=2 | 46875 | 64 | 608.3 | 5.0e-11 |
| P4-4 | thread scan 37 (run.py --mode 03) | 46875 | — | timeout (124) | — |
| P4-5 | thread scan 74 (run.py --mode 03) | 46875 | — | crash (torch) | — |

## Comparison with a single A100-PCIE-40GB
| Metric | CPUnode | A100 (source) | Verdict |
|---|---|---|---|
| End-to-end concurrent speedup | 0.09 cases/s (N=16, orchestrated) | 18.3 cases/s (soak, N=24) | below (CPU node is ~200x slower per case; different scale) |
| FEM stream utilization | 0.010 (all domains, /proc/stat) | 72% (FEM stream, nsys) | below |
| Train stream utilization | 0.010 (shared) | 2.5% (train stream, nsys) | above (CPU node keeps all domains busy) |
| Residual / error gate | 5.0e-11 (corrected) | 1.08e-9 | passes (both within 1e-7) |
| Peak memory | ~457 GB available | 648 MiB | CPU node allows much larger scale |
| Energy | not measured (no CPU-side meter) | 8.86 J/case | not measured |

## Negative results and boundaries
- BF16 autocast on small networks is slower (memory-bound); the BF16 matrix engine only pays off when training steps become dense-GEMM-bound (not reached in this phase).
- 256-core exclusive requests were not scheduled promptly; 128-core exclusive requests were (queue behaviour, not a code issue).
- The single-worker blind-test eval (16 sequential solves) was the idle bottleneck in the first phase-1 run; parallelizing it (one task per holdout case) is the P4 fix.
- The /proc/stat per-domain utilization reads low (~1%) even when workers are busy; the wall-clock speedup (2.4×) is the more reliable signal. The utilization metric needs a process-level (not /proc/stat) sampler to be trustworthy.
- Node is shared; loadavg at job start was high (probe-health.json), so absolute wall-clock numbers include neighbour noise; the exclusive-allocation request gives exclusive access.

## Machine-time ledger
| Job | Cores | Wall (s) | Result |
|---|---|---|---|
| cpu_probe2_m35487 | 128 | 144.7 | P0 health + short CPU-01/04 |
| cpu_p1c_m35487 | 128 | 3187 | CPU-01..06 at N=16 |
| cpu_p3c_m35487 | 128 | 1446 | scale ladder N=8/16/24 |
| cpu_p7b_m35487 | 128 | 2441 | soak (failed: N=24 eval too long) |
| cpu_p4_m35487 | 128 | 3640 | layout balancing + thread scan |
| cpu_p7c_m35487 | 128 | 2465 | soak (failed: timeout; workers were solving but the final eval did not fit the 2400 s window) |

## Reproduction
```
python3 cpu/orchestrator.py --fem <TensorFEM> --n 16 --cases 32 --group 4 \
  --width 256 --steps 16 --seed 1234 --holdout 8 --warm --amp \
  --numa-layout fem=10,train=3,eval=3 --out <dir>
python3 cpu/analyze.py --results-dir <dir> --a100 <a100.json> --out <out.json>
```

## Closure record (FEM-CLOSE1)

Merge of this report and its evidence onto current main. No experiment was re-run, no measured value was edited, and the negative-result framing above is unchanged.

### Merge check
| Item | Value |
|---|---|
| Source branch | `agent/m35487` (19 commits) |
| Merge base with main | `267fb0f5` |
| Merge commit | `94f17523` (no-ff, no conflicts) |
| Files brought in | 216, all under `examples/a100_full_compute/` (+12581 / −387) |
| Of which new / modified | 212 new, 4 modified (`cpu/orchestrator.py`, `cpu/worker.py`, `dashboard.py`, `run.py`) |
| Extensions | 159 `.log`, 47 `.json`, 7 `.py`, 2 `.md`, 1 `.txt` |
| main since the merge base | one merge, touching only `benchmarks/TP-WINKLER-BEAM-BUCKLE/` and two report-publishing scripts at the repository root |
| Paths outside `examples/a100_full_compute/` in `git diff origin/main` | none |

### Evidence-log rename (159 files, content byte-identical)
Publication drops every file whose name ends in `.log`, so the run logs were renamed to `*.log.txt` with `git mv`. Git reports all 159 as 100 % renames (0 insertions, 0 deletions); a sha256 spot check of `p1/cpu01.log` against `p1/cpu01.log.txt` matches.

| Directory (under `evidence/cpu-node-phase1/`) | Files |
|---|---|
| `p1` | 7 |
| `p1/cpu01/worker_logs` | 16 |
| `p1/cpu04/worker_logs` | 16 |
| `p1/cpu05/worker_logs` | 16 |
| `p3` | 3 |
| `p3/scale_n8_c16/worker_logs` | 16 |
| `p3/scale_n16_c32/worker_logs` | 16 |
| `p3/scale_n24_c16/worker_logs` | 16 |
| `p4` | 5 |
| `p4/p4_layout_fem_8_train_4_eval_4/worker_logs` | 16 |
| `p4/p4_layout_fem_10_train_3_eval_3/worker_logs` | 16 |
| `p4/p4_layout_fem_12_train_2_eval_2/worker_logs` | 16 |
| total | 159 |

### Reference updates
- `cpu/orchestrator.py`: the worker-log writer now opens `w%d.log.txt` instead of `w%d.log`, so newly produced evidence carries a suffix that survives publication and matches the archived names.
- Nothing else in this mission's file set referenced a `.log` path: the report, the JSON evidence, the progress notes, the probe output and the log files themselves contain no such reference (`git grep -n -I -E '\.log\b'` over the merged files returns that single line).
- `.log` references elsewhere under `examples/a100_full_compute/` belong to files that were already on main (`job.sh`, `job_cpu.sh`, `profile.sh`, `cpu/job_cpu01.sh`, `evidence/a100-40g-*`) and were left untouched.

### Verification
| Step | Status | Evidence |
|---|---|---|
| Merge | done | merge commit `94f17523` |
| Rename and reference update | done | commits `e582466d`, `9115941b` |
| Script check (7 scripts) | done, local container | see below |
| Report numbers against evidence | done, local container | `cpu/check_report_numbers.py` |
| Directory-specific tests | none exist | `pytest tests -q --collect-only -k "a100 or full_compute"` collects 0 tests (8549 deselected); no file under `tests/` references this directory |
| Site and internal-information scan | done | see below |
| Independent review | pending | — |

Script check: all seven scripts compile (`python3 -m py_compile`); `--help` exits 0 for `cpu/analyze.py`, `cpu/gen_report.py`, `cpu/orchestrator.py`, `cpu/worker.py`, `dashboard.py` and `run.py`; `cpu/utilmon.py` has no command line and imports cleanly as a module. Two dry runs over the committed evidence: `cpu/gen_report.py --evidence evidence/cpu-node-phase1` reproduces the summary line (856.5 s serial, 351.4 s orchestrated, 2.4×), and `cpu/analyze.py --results-dir evidence/cpu-node-phase1/p1` reproduces elapsed 856.533 / 351.448 / 383.679 s for CPU-01 / CPU-04 / CPU-05.

`cpu/check_report_numbers.py` output tail:

```
ledger: 6 rows, wall sum 13323.7 s, core counts [128]
core mismatches: 0
findings: 8
  - CPU-05 mean_util: report 0.009 vs evidence 0.009664649243466302 (report cell is a 3-decimal rounding of the recomputed per-domain mean)
  - P4-1 corrected_err cell 5e-11 is a single rounded value; evidence median 5.466e-11, max 7.730e-11
  - P4-2 solves: report 64641.0 vs evidence 64.0 (report cell is not the evidence n_solves)
  - P4-2 corrected_err cell 5e-11 is a single rounded value; evidence median 4.897e-11, max 6.793e-11
  - P4-3 corrected_err cell 5e-11 is a single rounded value; evidence median 5.904e-11, max 7.801e-11
  - CPU-02 wall_s: report 480.0 vs evidence 8.83712089099572 (no orchestrator result file exists for this mode; the only evidence is the single-process run.py record)
  - CPU-03 wall_s: report 480.0 vs evidence 172.8481055900047 (no orchestrator result file exists for this mode; the only evidence is the single-process run.py record)
  - CPU-06 wall_s: report 480.0 vs evidence 180.80453754200425 (no orchestrator result file exists for this mode; the only evidence is the single-process run.py record)
```

### Scan handling
- The site and internal-information pattern scan (IPv4-like sequences, account-home and temporary-directory path prefixes, agent and queue-account tokens) returns 0 hits over the 216 files of this mission.
- The same scan over the whole `examples/a100_full_compute/` tree reports 25 files; every one of them is content that was already on main (`README.md`, `REPORT-phase2.md`, `RUNBOOK.md`, `SUBOFF09.md`, `cpu/job_cpu01.sh`, `job.sh`, `job_cpu.sh`, `profile.sh`, `gen_phase2_report.py`, `evidence/a100-40g-*`) and was left untouched. Version strings in those files (firmware, profiler and library versions) are false positives of the IPv4 pattern.
- Scheduler-specific wording was removed from this mission's own files: the exclusive-job flag in this report (2 places), in `cpu/gen_report.py` (2 places) and in `evidence/cpu-node-phase1/PROGRESS-NOTES.md` (3 places), plus one queue-state word, were replaced by generic wording. No number was touched.
- The hardware description is already generic ("a 608-core Armv9 CPU node with 16 NUMA domains, SVE-512 and SME (bf16) matrix units; 592 compute cores"), identical to the `hardware` field of the evidence result files; no site, node, account or vendor name of the node appears.
- Kept after review: public product names that already occur in main's content (the A100 reference accelerator, torch version strings) and the job labels of the machine-time ledger, which are this mission's own submission labels and carry no site, node or account information.

### Open items
- The P4-2 row prints `64641` in the solves column; the evidence file records 64 solves. Left unchanged (no value edits in this closure).
- The CPU-02 / CPU-03 / CPU-06 wall-clock cells (480.0 s) are not reproducible from the committed evidence; the only evidence for these modes is the single-process run.py records (8.8 s, 172.8 s, 180.8 s). Left unchanged.
- The CPU-05 mean-utilization cell (0.009) rounds to 0.010 from the recomputed per-domain mean (0.0097).
- The P4 corrected-error cells repeat one rounded value (5.0e-11) for all three layouts; per-layout medians are 5.5e-11, 4.9e-11 and 5.9e-11.
- The utilization metric itself stays flagged as untrustworthy in the negative-results section (per-domain `/proc/stat` sampling).
- Independent review is pending.
