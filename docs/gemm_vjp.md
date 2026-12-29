# Shared differentiable GEMM/VJP module (`tensorphysics.gemm_vjp`)

One device-agnostic differentiable entry for the three local dense products that
TensorLBM, TensorDG and TensorFVM each implement natively (W1-AG-01, TensorPhysics
HPC agenda wave-1).  Every operation is a plain dense linear-algebra call that runs
on whatever device the inputs live on (CPU or CUDA) in the inputs' dtype (FP64 for
the accuracy contract); no solver code is vendored.

## API

```python
from tensorphysics.gemm_vjp import (
    collision_split,        # TensorLBM D3Q19 BGK collision, split GEMM form
    axis_contraction,       # TensorDG flattened-fiber axis contraction
    local_matrix_product,   # TensorFVM batched dense local matrix product
)
```

Collision and axis contraction are `torch.autograd.Function` subclasses with an explicit VJP; local matrix product uses native `torch.bmm` autograd. They are usable through
`torch.autograd` (`torch.autograd.grad`, `loss.backward()`,
`torch.utils.checkpoint`) on any device.

### `collision_split(f, P, M) -> f_col`

D3Q19 BGK collision in split GEMM form.  `f` is `(19, ...)` populations, `P` is
`(4, 19)` and `M` is `(19, 29)` (built per relaxation time by the solver; either may require gradients).  The forward follows the solver-native operation sequence:

```
[rho, J] = P @ f2                      (4, N)
K_ij     = J_i J_j / rho               (6, N)   # [jx^2, jy^2, jz^2, jx jy, jx jz, jy jz]
f_col    = M[0,0] f2 + M[:, 19:23] @ [rho, J] + M[:, 23:] @ K
```

The VJP with respect to `f` is exact: it back-propagates through the two split GEMMs
and through `K = q / rho` (including the `-K d(rho)/rho` term), then through
`[rho, J] = P @ f2`. First-order VJPs for `P` and `M` are also supported when requested. Only the actually read entries of `M` receive gradients: `M[0,0]` and columns 19–28. This preserves tau connectivity through the LBM moment-matrix builder. Double backward remains unsupported.

### `axis_contraction(values, operator) -> y`

One matrix multiply over the flattened independent fibers: `values` is `(..., K)`,
`operator` is `(out, K)`, the result is `(..., out)`.  This is the TensorDG
`_FlatAxisAD` product (the `custom_ad` backend of `tensordg.gemm.apply_axis`).
Both operands are differentiable: `dx = grad @ operator`,
`da = grad.T @ values_fibers`.

### `local_matrix_product(matrix, rhs) -> Y`

Batched dense product `Y = bmm(matrix, rhs)` with `matrix` `(B, R, C)` and `rhs`
`(B, C, F)`.  This is the TensorFVM `apply_local_matrix` product.  Both operands
are differentiable: `dA = bmm(grad, rhs.T)`, `dX = bmm(matrix.T, grad)`.

## Device-agnosticism

There is no device-specific code path: the module contains only `torch.mm`,
`torch.bmm`, elementwise and reshape operations, which dispatch to the device of
the inputs.  The accuracy contract (forward relative difference <= 1e-12 against
the solver-native product, VJP relative L2 against a centred directional finite
difference <= 1e-5) is stated for FP64 and was verified on the CPU runner; the same
code runs unchanged on CUDA.

## Switching a solver to the shared module

The native products are the references; the shared module re-expresses the same
mathematics, so the switch is a one-line routing change per product:

* **TensorLBM** (`src/tensorlbm/gemm_step.py`): replace the split-form body of
  `collide_gemm` (or call `collision_split(f, P, M)` from the autograd step) —
  `P`, `M` come from `build_mats(tau)` unchanged.
* **TensorDG** (`tensordg/gemm.py`): `apply_axis(values, operator, axis,
  backend="custom_ad")` becomes `axis_contraction(values.movedim(axis, -1),
  operator)` (plus the inverse `movedim`), or a new backend that calls the shared
  entry.
* **TensorFVM** (`src/tensorfvm/local_linalg.py`): `apply_local_matrix(matrix,
  rhs)` becomes `local_matrix_product(matrix, rhs)`.

Because the FP64 forward is bit-identical to the native product on the pinned
configurations (measured relative difference 0.0, see
`benchmarks/gemm_vjp_step/evidence/metrics.json`), the switch changes no numerics;
the historical measured effect is the step-level wall clock (retest after this VJP change; do not infer current-version timing parity) (see the W1-AG-01 report,
`docs/research/REPORT_W1-AG-01.md`).

## Verification

* `tests/test_gemm_vjp.py` — per product: forward vs plain FP64 reference <= 1e-12;
  VJP vs centred directional finite difference <= 1e-5 (via `tests/gradcheck_kit`);
  perturbed-VJP negative controls that must fail the same comparison.
* `benchmarks/gemm_vjp_step/measure.py` — step-level measurement against the
  solver-native products at the pinned sibling commits (fresh process per scope,
  nine timed samples per stage, median).
