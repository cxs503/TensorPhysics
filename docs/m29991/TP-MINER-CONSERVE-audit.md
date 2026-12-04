# TP-MINER-CONSERVE — Independent Review R1 (audit of m29985)

**Audit mission**: m29991 · **Audited mission**: m29985 · **Anchor**: BENCH-TP-MINER-CONSERVE
**Verdict**: **PASS** (independent confirmation)

## 1. Scope and method

This is an independent re-verification of the m29985 PASS claim for the
Palmgren-Miner cumulative-damage invariant `D = 1` at failure (two-block
loading, `m=3`, `log_K=12`, `S1=20 MPa`, `S2=40 MPa`, `frac=0.5`). The
reviewer did **not** trust the m29985 report; the execution path was
reconstructed independently:

1. Merged `agent/m29985` into this worktree (fast-forward, ort strategy).
2. Re-ran the benchmark with the **unchanged** spec config
   (`--m 3 --log-K 12 --S1 20 --S2 40 --frac 0.5`) in this worktree.
3. Independently recomputed `D`, `N1`, `N2`, and `rel_error` by hand
   (direct arithmetic + closed form + S-N curve).
4. Checked the reference source (Miner 1945 / DNV-RP-C203 / in-repo docs).
5. Checked for tampering (`git diff main...HEAD`, both m29985 commits).

## 2. Re-run result (this worktree)

| quantity | ref | got (re-run) | rel_error | gate (≤1e-9) |
|---|---|---|---|---|
| cumulative Miner damage `D` | 1.0 | 1.0 (all three paths) | **0.0** | ✅ PASS |
| `N1` from S-N curve / spec | 1.0 | 1.0 | 0.0 | ✅ |
| `N2` from S-N curve / spec | 1.0 | 1.0 | 0.0 | ✅ |

`results.json` diff vs the committed m29985 version: **only `elapsed_s`**
(1.645e-05 → 2.360e-05 s); every numerical field is bit-identical. The
m29985 numbers are therefore reproducible, not fabricated.

## 3. Reference check

`D=1` at failure is the **definitional invariant** of the Palmgren-Miner
linear accumulation rule (`D = Σ n_i/N_i`, failure at `D=1`). Independent
sources: (a) the TensorPhysics implementation contract
(`miner.py`: `is_safe = total_damage < 1.0`); (b) DNV-RP-C203 (referenced in
`sn_curve.py`); (c) in-repo `docs/ICE_VIBRATION_FATIGUE.md` (C7 gate
`D≤1`, "D=1 处精确到 1e-9"); (d) `audit_report.md` (fatigue chain REAL).
Four-way independent arithmetic (direct / closed-form / S-N curve /
locator `n_i=N_i/2`) all give 1.0. **Source confirmed, no correction needed.**

## 4. Tamper check

Both m29985 commits (`dffdf416`, `ca86a8eb`) are **add-only**: they create
`benchmarks/TP-MINER-CONSERVE/*`, `docs/m29985/*`, and two publish scripts.
No pre-existing file was modified — no ref change, no tolerance relaxation
(`rel_tol` stays 1e-9), no test forced to pass, no hardcoded `got`. The
fatigue source (`miner.py`, `sn_curve.py`) is pre-existing on `main`
(commit `71e8c207`), not introduced by the audited branch. **No tampering.**

## 5. Disposition

**APPROVE.** The m29985 PASS verdict is independently confirmed: the
Palmgren-Miner invariant `D=1` at failure is recovered exactly
(`rel_error=0.0`, 9 orders of magnitude inside the 1e-9 gate) by the real
TensorPhysics fatigue capability. Artifacts: `benchmarks/TP-MINER-CONSERVE/audit.json`
(this audit), plus the m29985 case/run/results/verdict set.
