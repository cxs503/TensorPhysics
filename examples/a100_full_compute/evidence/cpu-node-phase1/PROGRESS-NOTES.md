# CPU-node phase-1 progress notes (m35487)

## Timeline
- 2026-12-27 05:00 UTC+8: merged agent/m35462 (orchestrator/worker/utilmon/run.py --numa-layout).
- Fixed run.py dispatch (orchestrator out_dir vs results file; missing args).
- Fixed AF_UNIX socket path too long (short temp dir for worker sockets).
- Probe job (128-core exclusive allocation): P0 health OK (affinity=592, torch 2.9.1+cpu,
  ~501 GB total / ~457 GB available), short CPU-01/04 OK.
- 256-core exclusive-allocation requests were NOT scheduled (queued >25 min, cancelled by the scheduler);
  128-core exclusive-allocation requests schedule in ~1 min. Used 128 cores for all jobs.
- N=24 single FEM solve (37 threads, 1 domain) = ~100 s (probe). N=16 = ~17 s.
  => P1 experiments use N=16 / CASES=32 / GROUP=4 to fit the wall clock.

## Jobs
| job | state | notes |
|---|---|---|
| cpu_probe2_m35487 | done | P0 + short CPU-01/04 (N=8) |
| cpu_p1c_m35487 | running | CPU-01..06 at N=16 (started 06:15) |
| cpu_p3c_m35487 | running | scale ladder N=8/16/24 (started 06:19) |
| cpu_p7b_m35487 | running | CPU-07 soak >=1800 s (started 05:55) |

## Open issue: orchestrator parallelism
- scale_n16_c32: 32 solves (each ~17 s per task_ms) but elapsed = 341.5 s.
  Expected ~54 s with 10 FEM workers in parallel. Workers each got 2-3 tasks
  (16 workers all doing solves via work-conserving fallback), so the wall
  clock is ~6x the busy time. Likely cause: worker startup (mesh assembly)
  serialized by one-at-a-time _accept, or shared-memory/NUMA contention.
  To investigate after the P1c/P3c results come back.
