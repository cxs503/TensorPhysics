# Re-pin record — TP-GEMM-D3Q19-STEP-AD (AG-01)

The case `pinned.json` (spec-time pin, 2026-12-28) pins TensorFVM at
`ddb2b022976d261ac6d4b398c2e8565269513f91`.  The workload configuration of the
spec names the native product as "local matrix product (batched dense) as in
TensorFVM/src/tensorfvm/local_linalg.py", but that file does **not exist** at
`ddb2b022` (verified: `git ls-tree -r ddb2b022 -- src/tensorfvm` contains no
`local_linalg.py`, and `git grep apply_local_matrix ddb2b022` matches nothing).

The spec's own acceptance reference (TensorPhysics `docs/infra751.md`, cited by
the spec's `acceptance.reference` block) pins TensorFVM at
`ca7a91d8ae96634f5a2651de8b31d954044c28ee` for exactly this file
(`src/tensorfvm/local_linalg.py` uses batched dense products).  `ca7a91d8` is a
descendant of `ddb2b022` (verified with `git merge-base --is-ancestor`), i.e. a
later state of the same `main` line; the spec-time pin was taken from a stale
local `origin/main`.

Per the spec's `scope_note` ("the implementation ticket may re-pin when the
shared module lands, but every run of this case must use one single set of
pinned commits, and any re-pin has to be recorded next to the case
specification"), this run uses:

| scope | repo | commit | native product |
|---|---|---|---|
| tensorlbm | TensorLBM | `fb02d68305eb8d877ec5bfafa2ad9ce580327c9d` (unchanged) | `collide_gemm(f, P, M, split=True)` in `src/tensorlbm/gemm_step.py` |
| tensordg | TensorDG | `523d3d55c0a61da73c102ae067900a3392fac30b` (unchanged) | `apply_axis(..., backend="custom_ad")` → `_FlatAxisAD` in `tensordg/gemm.py` |
| tensorfvm | TensorFVM | `ca7a91d8ae96634f5a2651de8b31d954044c28ee` (**re-pinned** from `ddb2b022`) | `apply_local_matrix` in `src/tensorfvm/local_linalg.py` |

All three native packages were extracted read-only (`git archive <sha> <path>`)
into a private temporary directory; no sibling working tree was modified.
