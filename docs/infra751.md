# Shared operator verification for issue 751

TensorPhysics owns the numerical checks and the transfer between solver clocks.
The solvers keep their physical operators, defaults and boundary conditions.
No package dependency is added. The optional verification workflow needs separate
checkouts. Do not vendor upstream solver code here.

## Source audit for the public acceptance paths

The baseline for this change is TensorPhysics `7eb1086a2047f3aa8a683cc7375ad59105e5d09c`
(MIT). `src/tensorphysics/mixed_vjp.py` already supplies a constant-left FP64
forward GEMM and optional first-order mixed VJP. The existing PCG, GMRES,
multigrid and implicit operators stay in place.

| Checkout and source revision | Existing contract and reuse decision |
| --- | --- |
| TensorLBM (GPL v3), `c25d5718ab4a368712c912d15bd3e5cafd6e19e0` | `src/tensorlbm/gemm_step.py` runs D3Q19 collision. `mixed_ad.py` provides both local and opt-in shared GEMM. Keep local FP64 as the reference. |
| TensorDG (MIT), `58c171c0117cb85fd78f5c5e18184ec012d0d679` | `tensordg/gemm.py` flattens independent fibers for `apply_axis`. Compare `differentiable.py` RK4 to the native matmul backend. |
| TensorFVM (GPL v3), `ca7a91d8ae96634f5a2651de8b31d954044c28ee` | `src/tensorfvm/local_linalg.py` uses batched dense products and `sparse_linalg.py` uses sparse products. These have different layout and gradient contracts. Exercise the public field operator in `immersed/projection.py` without porting its implementation. |
| TensorBench (Apache 2.0), `c3992f272f2a24e32e5ae054236f55bf51c33435` | Validate four individual runs against `schemas/benchmark-result.schema.json`. |
| TensorPlatform (MIT), `378e13096b9f7e95c34f9cde6c07a8f129583c8e` | Exercise `backend/services/capability_registry.py` with a temporary local SQLite file. Preserve `WITHHELD` when recording evidence. |

The two solver repositories already check their own opt-in integrations in
`.github/workflows/shared-vjp-integration.yml`. This cross-check verifies both
against the same TensorPhysics checkout and includes their original regression
tests. The separate Krylov workflow exercises 70 tests including masked fields.
TensorFVM maintains its own `local-matrix-regression.yml` checks.

## Reproduce on Linux

Use sibling directories named TensorPhysics and the five projects pinned in
`tools/infra751_sources.json`. Use the PR version of TensorPhysics. For a
clean parent directory with TensorPhysics already checked out, the following
commands fetch only the listed public revisions.

```bash
set -eu
python - <<'PY'
import json, pathlib, subprocess
for name, pin in json.loads(pathlib.Path('TensorPhysics/tools/infra751_sources.json').read_text()).items():
    if pathlib.Path(name).exists():
        raise SystemExit(f"Use a clean directory for {name}")
    subprocess.run(['git', 'init', '-q', name], check=True)
    subprocess.run(['git', '-C', name, 'fetch', '--depth=1',
                    f'https://github.com/cxs503/{name}.git', pin['revision']], check=True)
    subprocess.run(['git', '-C', name, 'checkout', '--detach', 'FETCH_HEAD'], check=True)
PY
# Use Python 3.12, CPU PyTorch, NumPy, SciPy, pytest, jsonschema[format],
# mpi4py and a matching OpenMPI launcher with at least two local slots.
bash TensorPhysics/tools/run_infra751.sh
```

The run writes a new `infra751-results.*` directory. File hashes cover the
selected entry points. CI also verifies the external checkout revisions.
A missing dependency, skipped CPU case, unexpected execution path, failed
numerical check or invalid result fails the workflow.

## Interpretation

- Each solver case runs in a fresh process. FP64 forward agreement uses absolute
  and relative tolerances of 1e-12. Both gradient relative L2 and a centered
  directional finite difference must agree within 1e-5 for every input. The
  direction follows the native gradient. This is one directional test per input.
  The checkpoint replay uses the same shared mode and must match exactly.
- Profile only the warmup. Require 2, 3 and 80 forward and backward calls for
  packed collision, split collision and the 20-step RK4 run respectively.
  Report nine timed samples per stage and their medians. Peak RSS is for the
  entire case, including both backends and checkpoint replay.
- Masked PCG checks the active residual after restoring prescribed values.
  PCG raises `FloatingPointError` if a nonzero vector yields a zero norm,
  or a norm or stopping threshold becomes nonfinite.
  The external Poisson comparison runs both SuperLU and the native iterative
  route. It checks a manufactured discrete field.
- Face transfer assumes a stationary line, common units, matching extent and
  explicitly oriented integrated fluxes. The D2Q9 to staggered grid handoff
  checks one-way mass exchange. Curved moving meshes, bidirectional stability,
  cylinder AMR convergence and ice-load validation remain open.
- MPI splits the output rows and reduces input gradients. Nonblocking reduction
  of the first tile is issued before computing the second tile. A single timed
  sample cannot establish asynchronous progress or a speedup. GPU and multi-node
  runs remain unverified.
- The JSON records retain their pre-validation state. The separate
  `registry.json` receipt binds the schema checks to all four result hashes.
  A local register/update/read cycle does not publish or certify a capability.
  No remote registry, inventory snapshot or solver default is changed.
