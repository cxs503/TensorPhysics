"""Implicit first-order differentiation of converged dense linear systems."""
import torch
from torch.autograd.function import once_differentiable
from .linear_solve import solve_linear


def _solve(a,b,method,rtol,maxiter):
    result = solve_linear(a,b,method=method,rtol=rtol,maxiter=maxiter)
    if not result.converged:
        raise RuntimeError(f"implicit solve failed: residual={result.residual_norm}")
    return result.x


class _ImplicitSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx,a,b,method,rtol,maxiter):
        x = _solve(a,b,method,rtol,maxiter)
        ctx.save_for_backward(a,x)
        ctx.options = (method,rtol,maxiter)
        return x

    @staticmethod
    @once_differentiable
    def backward(ctx,g):
        a,x = ctx.saved_tensors
        lam = _solve(a.T,g,*ctx.options)
        da = -torch.outer(lam,x) if ctx.needs_input_grad[0] else None
        db = lam if ctx.needs_input_grad[1] else None
        return da,db,None,None,None


def implicit_solve(a,b,*,method="gmres",rtol=1e-12,maxiter=1000):
    """Solve A x=b and differentiate via A.T lambda=g, not iteration history.

    Dense real FP64 only; PCG requires SPD. First-order gradients only.
    Both forward and adjoint must meet the true residual tolerance.
    """
    if a.layout != torch.strided or a.ndim != 2 or b.ndim != 1:
        raise ValueError("dense matrix and vector required")
    if a.dtype != torch.float64 or b.dtype != torch.float64 or a.device != b.device:
        raise ValueError("same-device FP64 required")
    if a.shape != (b.numel(),b.numel()):
        raise ValueError("incompatible matrix and RHS")
    return _ImplicitSolve.apply(a,b,method,rtol,maxiter)
