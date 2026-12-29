"""Device-agnostic differentiable GEMM products shared by TensorLBM, TensorDG and TensorFVM.

This is the single differentiable entry for the three local dense products that the
solver repositories each implement natively:

* **collision product** (TensorLBM D3Q19 BGK, split form) --
  ``[rho, J] = P @ f``, ``K_ij = J_i J_j / rho``,
  ``f_col = c0 f + M12 @ [rho, J] + M23 @ K`` with ``c0 = M[0, 0]``,
  ``M12 = M[:, 19:23]``, ``M23 = M[:, 23:]``;
* **axis-contraction product** (TensorDG ``_FlatAxisAD``) -- one matrix multiply over
  the flattened independent fibers, ``y = (x_fibers @ A.T)``;
* **local matrix product** (TensorFVM ``apply_local_matrix``) -- batched dense
  ``Y = bmm(A, X)``.

The collision and axis-contraction products are :class:`torch.autograd.Function`
with an **explicit forward** and an **explicit VJP** (the ``backward`` method),
because their VJPs are multi-step (a chain of ``mm`` / elementwise / reshape
passes) and their solver-native counterparts are themselves custom-Function or
wrapped products.  The local matrix product is a **plain ``torch.bmm``**: its
VJP is exactly the native ``bmm`` backward (``dA = bmm(g, X^T)``,
``dX = bmm(A^T, g)``, gated on ``needs_input_grad``), which is the lightest
possible registration and is bit-identical to the solver-native path — a
hand-written ``autograd.Function`` wrapper around ``bmm`` only added Python-call
overhead at the pinned step shape without changing the mathematics (see
``docs/research/REPORT_W1-AG-01O.md`` §4).

All products are device-agnostic: every operation is a plain dense linear-algebra
call that runs on whatever device the inputs live on (CPU or CUDA), in the
inputs' dtype (FP64 for the accuracy contract).  No solver code is vendored; the
module only re-expresses the same mathematics so that one entry serves all three
solvers.  The forward of each product follows the solver-native operation
sequence, so on a given device the FP64 forward agrees with the native product to
rounding (relative difference at or below the 1e-12 contract).  The VJP is the
exact reverse-mode derivative of that forward; it is checked against a centred
directional finite difference in the tests.
"""
from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

__all__ = [
    "collision_split",
    "axis_contraction",
    "local_matrix_product",
]


# --------------------------------------------------------------------------- #
# collision product (TensorLBM D3Q19 BGK, split form)
# --------------------------------------------------------------------------- #
class _CollisionSplit(torch.autograd.Function):
    """BGK collision in split GEMM form with first-order VJPs for all operands.

    ``P`` (4, 19) and ``M`` (19, 29) may be constants or differentiable.
    Gradients are computed only for requested operands.
    """

    @staticmethod
    def forward(ctx, f, P, M):
        q = f.shape[0]
        f2 = f.reshape(q, -1)
        rho_j = torch.mm(P, f2)                      # (4, N)
        jx, jy, jz = rho_j[1], rho_j[2], rho_j[3]
        k = torch.stack([jx * jx, jy * jy, jz * jz,
                         jx * jy, jx * jz, jy * jz]) / rho_j[0]   # (6, N)
        f_col = f2 * M[0, 0] + torch.mm(M[:, 19:23], rho_j) + torch.mm(M[:, 23:], k)
        ctx.save_for_backward(f2, P, M, rho_j, k)
        return f_col.reshape(f.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        f2, P, M, rho_j, k = ctx.saved_tensors
        g2 = g.reshape(f2.shape)
        rho = rho_j[0]
        jx, jy, jz = rho_j[1], rho_j[2], rho_j[3]
        # VJP through the two split GEMMs.
        g_rho_j = torch.mm(M[:, 19:23].T, g2)        # (4, N)
        g_k = torch.mm(M[:, 23:].T, g2)              # (6, N)
        # VJP through k = q / rho, q = [jx^2, jy^2, jz^2, jx jy, jx jz, jy jz].
        g_q = g_k / rho                               # (6, N)
        g_rho_div = -(g_k * k).sum(0) / rho           # (N,)
        g_jx = 2.0 * jx * g_q[0] + jy * g_q[3] + jz * g_q[4]
        g_jy = 2.0 * jy * g_q[1] + jx * g_q[3] + jz * g_q[5]
        g_jz = 2.0 * jz * g_q[2] + jx * g_q[4] + jy * g_q[5]
        g_rho_j = g_rho_j + torch.stack([g_rho_div, g_jx, g_jy, g_jz])   # (4, N)
        g_f = g_p = g_m = None
        if ctx.needs_input_grad[0]:
            g_f = (M[0, 0] * g2 + torch.mm(P.T, g_rho_j)).reshape(g.shape)
        if ctx.needs_input_grad[1]:
            g_p = torch.mm(g_rho_j, f2.T)
        if ctx.needs_input_grad[2]:
            # The split expression reads only M[0,0] and M[:,19:].
            # All other entries have zero derivative; do not differentiate
            # the unused packed collision matrix coefficients.
            g_m = torch.zeros_like(M)
            g_m[0, 0] = (g2 * f2).sum()
            g_m[:, 19:23] = torch.mm(g2, rho_j.T)
            g_m[:, 23:] = torch.mm(g2, k.T)
        return g_f, g_p, g_m


def collision_split(f: torch.Tensor, P: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """D3Q19 BGK collision (split form) as a differentiable product.

    ``f`` is ``(19, ...)`` populations, ``P`` is ``(4, 19)`` and ``M`` is ``(19, 29)``.
    Returns the collided populations with the same shape as ``f``. First-order
    VJPs are exact for all three operands of the split expression, including
    relaxation-time dependence carried through ``M``. No double backward.
    """
    if f.shape[0] != 19 or P.shape != (4, 19) or M.shape != (19, 29):
        raise ValueError("collision_split expects f (19, ...), P (4, 19), M (19, 29)")
    return _CollisionSplit.apply(f, P, M)


# --------------------------------------------------------------------------- #
# axis-contraction product (TensorDG _FlatAxisAD)
# --------------------------------------------------------------------------- #
class _AxisContraction(torch.autograd.Function):
    """One matrix multiply over flattened fibers, with an explicit VJP for both operands."""

    @staticmethod
    def forward(ctx, values, operator):
        ctx.save_for_backward(values, operator)
        fibers = values.reshape(-1, operator.shape[1])
        return (fibers @ operator.T).reshape(*values.shape[:-1], operator.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        values, operator = ctx.saved_tensors
        grad = grad_output.reshape(-1, operator.shape[0])
        dx = da = None
        if ctx.needs_input_grad[0]:
            dx = (grad @ operator).reshape_as(values)
        if ctx.needs_input_grad[1]:
            da = grad.T @ values.reshape(-1, operator.shape[1])
        return dx, da


def axis_contraction(values: torch.Tensor, operator: torch.Tensor) -> torch.Tensor:
    """Contract the last axis of ``values`` with ``operator[out, in]``.

    ``values`` is ``(..., K)`` and ``operator`` is ``(out, K)``; the result is
    ``(..., out)``.  Both operands are differentiable.
    """
    if operator.ndim != 2 or operator.shape[1] != values.shape[-1]:
        raise ValueError("axis_contraction expects operator (out, K) matching values (..., K)")
    return _AxisContraction.apply(values, operator)


# --------------------------------------------------------------------------- #
# local matrix product (TensorFVM apply_local_matrix)
# --------------------------------------------------------------------------- #
def local_matrix_product(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Apply ``(batch, rows, cols)`` to ``(batch, cols, fields)`` -> ``(batch, rows, fields)``.

    Both operands are differentiable.  The VJP is the native ``bmm`` backward
    (``dA = bmm(g, rhs^T)``, ``dX = bmm(matrix^T, g)``, gated on
    ``needs_input_grad``) — the exact reverse-mode derivative of the forward and
    the lightest possible registration: a hand-written ``autograd.Function``
    wrapper around ``bmm`` only added Python-call overhead at the pinned step
    shape without changing the mathematics (see ``REPORT_W1-AG-01O`` §4).
    """
    if matrix.ndim != 3 or rhs.ndim != 3 or matrix.shape[0] != rhs.shape[0] \
            or matrix.shape[2] != rhs.shape[1]:
        raise ValueError("local_matrix_product expects (B, R, C) and (B, C, F)")
    return torch.bmm(matrix, rhs)
