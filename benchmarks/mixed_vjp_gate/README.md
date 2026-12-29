# TP-MIXED-VJP-GATE-L40L60 — mixed-precision VJP admission gate (AG-03)

Runs the mixed-precision VJP admission gate on the SUBOFF hull trajectory
(L in {8, 40, 60}, steps {3, 10, 10}, 5 repeats): FP64 reference forward,
float64 centred finite difference, fp32/bf16 VJP, gate decisions and a
negative control (deterministic 5% perturbation of the bf16 VJP output).

## Files
- `workload.py` — the workload (phases: `fwd` / `fd` / `vjp` / `reference` / `all`).
- `pinned.json` — pins the three trajectory files (relative path + sha256)
  and the spec/implementation commits.
- `metrics.json` — aggregated metrics, keys `<metric>::<scope>`.
- `evidence/` — per-repeat evidence (`<scope>_r<repeat>.json` plus
  `_fwd.json` / `_fd.json` reference phases).

## Run (CPU)
```bash
# one-shot (fast scopes)
python3 workload.py --phase all --scopes l8 --repeats 5 --out metrics.json \
    --evidence-dir evidence
# phased (per-repeat, for scopes where a full repeat exceeds the budget)
python3 workload.py --phase fwd  --scopes l60 --repeats 1 --start-repeat 0 ...
python3 workload.py --phase fd   --scopes l60 --repeats 1 --start-repeat 0 ...
python3 workload.py --phase vjp  --scopes l60 --repeats 1 --start-repeat 0 ...
# aggregate all evidence
python3 workload.py --phase vjp --scopes l8,l40,l60 --repeats 0 --out metrics.json ...
```

bf16 on CPU uses `mixed_mm_bf16_cpu` (torch.mm with bf16 operands, FP64 output);
the CUDA `out_dtype=float32` accumulation is not available on CPU in the
installed torch release.  See `docs/research/REPORT_W1-AG-03.md`.
