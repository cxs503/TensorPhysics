"""First-order implicit differentiation for parameterized linear operators."""
import torch
from torch.autograd.function import once_differentiable
from .linear_solve import solve_linear


class _ImplicitOperator(torch.autograd.Function):
    @staticmethod
    def forward(ctx, theta, b, matvec, transpose, method, rtol, maxiter):
        result = solve_linear(lambda v: matvec(theta, v), b,
                              method=method, rtol=rtol, maxiter=maxiter)
        if not result.converged:
            raise RuntimeError("matrix-free forward solve did not converge")
        ctx.save_for_backward(theta, result.x)
        ctx.options = (matvec, transpose, method, rtol, maxiter)
        return result.x

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        theta, x = ctx.saved_tensors
        matvec, transpose, method, rtol, maxiter = ctx.options
        result = solve_linear(lambda v: transpose(theta, v), g,
                              method=method, rtol=rtol, maxiter=maxiter)
        if not result.converged:
            raise RuntimeError("matrix-free adjoint solve did not converge")
        lam = result.x
        dtheta = None
        if ctx.needs_input_grad[0]:
            with torch.enable_grad():
                t = theta.detach().requires_grad_(True)
                ax = matvec(t, x.detach())
                if ax.requires_grad:
                    (dtheta,) = torch.autograd.grad(ax, t, -lam, allow_unused=True)
        return dtheta, lam if ctx.needs_input_grad[1] else None, None, None, None, None, None


def implicit_operator(theta, b, matvec, transpose, *, method="gmres",
                      rtol=1e-12, maxiter=1000):
    """Callbacks must be pure, linear in v and exact transposes of each other.

    All differentiable operator parameters must be in theta; first-order only.
    PCG requires SPD. Both solves must satisfy true residual tolerance.
    """
    if theta.dtype != torch.float64 or b.dtype != torch.float64 or theta.device != b.device:
        raise ValueError("same-device FP64 tensors required")
    return _ImplicitOperator.apply(theta,b,matvec,transpose,method,rtol,maxiter)
