# Independent Review — TP-ICE-CONDUCTIVITY-BOUNDS (m32914)

**Headline: PASS** — independent review of the m32898 R1 PASS claim for
`BENCH-TP-ICE-CONDUCTIVITY-BOUNDS` (effective thermal conductivity of porous
ice: geometric-mean vs exact Voigt/Reuss bounds).

## 1. Problem + reference provenance
The brine-saturated rubble keel is a two-phase composite (ice skeleton +
brine pores). The gated quantities are the geometric-mean conductivity
`k_eff = k_ice^(1-phi) * k_brine^phi` and the Maxwell-Eucken bound
(ice matrix + spherical brine inclusions), both required to lie strictly
inside the exact Voigt (upper) / Reuss (lower) bounds at `phi = 0.40`
(`k_ice = 2.1`, `k_brine = 0.55` W/(m K)).

Reference provenance (independent):
- Standard composite theory (Hashin & Shtrikman 1963; Maxwell 1873 / Eucken
  1915) as cited in `case.json`.
- In-repo cross-check: `docs/reports/in13_w3n05/IN13_W3N05_ridge_consolidation.md`
  line 61 reports `phi=0.40 -> k_eff=1.229, k_Voigt=1.480, k_Reuss=0.987,
  k_Maxwell=1.373` W/(m K) — consistent with the exact values.
- Module `PARAMETER_PROVENANCE` cites Timco & Weeks (2010) for `k_ice=2.1`
  (1.6–2.3) and `k_brine=0.55` (seawater ≈0.56) W/(m K).

## 2. Method
1. Fast-forward merge of `agent/m32898` (86f229ef) onto the worktree.
2. Re-run the predeclared `repro_cmd` (config unchanged):
   `python benchmarks/TP-ICE-CONDUCTIVITY-BOUNDS/run.py --porosity 0.4 --k_ice 2.1 --k_brine 0.55`.
3. Independent pure-math closed-form evaluation (no import of the module
   under test) of all four quantities.
4. Tamper check: `git diff --name-status 68541825 86f229ef`.

## 3. Parameter table
| quantity | unit | ref (spec) | got (module) | rel_error |
|---|---|---|---|---|
| k_eff (geometric mean) | W/(m K) | 1.2287871260823426 | 1.2287871260823426 | 0.0 |
| k_maxwell (Maxwell-Eucken) | W/(m K) | 1.3726256983240221 | 1.3726256983240221 | 0.0 |
| k_voigt (upper bound) | W/(m K) | 1.48 | 1.48 | 0.0 |
| k_reuss (lower bound) | W/(m K) | 0.9871794871794871 | 0.9871794871794871 | 0.0 |

## 4. Ref vs got + error
All four quantities agree to machine precision (rel_error = 0.0), well
inside `rel_tol = 0.02`. Bounds hold: `k_reuss < k_eff < k_voigt` and
`k_reuss < k_maxwell < k_voigt` at `phi=0.40` and across the 21-point
porosity sweep `0.30–0.50`.

## 5. Sensitivity / convergence
- Porosity sweep `0.30–0.50` (21 points): bounds hold at every point
  (`sweep_bounds_ok = true`); `k_eff` and `k_maxwell` both stay strictly
  inside `[k_reuss, k_voigt]`.
- Determinism: re-running the repro_cmd produces byte-identical
  `results.json` / `verdict.json` (git status clean after re-run), i.e. the
  committed artifacts are genuine script outputs, not hand-edited.

## 6. Failure modes / artifacts
- No failure mode triggered. The only tooling hiccup: `tools/kb_probe.py`
  `oss_solutions` SQL probe has a `%s`-placeholder syntax error (psql
  rejects the query); the capability and negative-knowledge ledger probes
  returned 200 and showed no adverse entry for this case.
- Artifacts: `benchmarks/TP-ICE-CONDUCTIVITY-BOUNDS/audit.json`,
  `results.json`, `verdict.json`, `figures/keel_conductivity_bounds.png`.

## Disposition
**Approve.** The m32898 R1 PASS is real: independent re-run + independent
closed-form evaluation + in-repo reference cross-check + clean tamper
inspection all agree.
