"""Common forward-only Krylov interface for FP64 linear systems."""
import torch
from .pcg import pcg, PCGResult
from .bicgstab import bicgstab
from .gmres import gmres

LinearSolveResult = PCGResult


def as_matvec(operator):
    """Accept a callable or square dense/COO/CSR FP64 matrix."""
    if callable(operator):
        return operator
    if not isinstance(operator, torch.Tensor):
        raise TypeError("expected tensor or callable")
    if operator.ndim != 2 or operator.shape[0] != operator.shape[1]:
        raise ValueError("square matrix required")
    if operator.dtype != torch.float64:
        raise ValueError("FP64 matrix required")
    if operator.layout == torch.strided:
        return lambda v: operator @ v
    if operator.layout in (torch.sparse_coo, torch.sparse_csr):
        return lambda v: torch.sparse.mm(operator, v[:, None])[:, 0]
    raise ValueError("unsupported matrix layout")


def solve_linear(operator, b, *, method="gmres", preconditioner=None,
                 x0=None, rtol=1e-10, atol=0., maxiter=1000, restart=30):
    """Explicit method selection; PCG requires caller-certified SPD operator."""
    methods = {"pcg": pcg, "bicgstab": bicgstab, "gmres": gmres}
    if method not in methods:
        raise ValueError("unknown linear solver")
    if isinstance(operator, torch.Tensor):
        if operator.device != b.device or operator.shape != (b.numel(), b.numel()):
            raise ValueError("matrix and RHS incompatible")
    kwargs = dict(preconditioner=preconditioner, x0=x0, rtol=rtol,
                  atol=atol, maxiter=maxiter)
    if method == "gmres":
        kwargs["restart"] = restart
    return methods[method](as_matvec(operator), b, **kwargs)


def jacobi(diagonal):
    """Build inverse diagonal preconditioner without densifying sparse matrices."""
    if diagonal.ndim != 1 or diagonal.dtype != torch.float64:
        raise ValueError("FP64 diagonal vector required")
    if not torch.isfinite(diagonal).all() or (diagonal == 0).any():
        raise ValueError("finite nonzero diagonal required")
    inv = diagonal.detach().reciprocal()
    return lambda v: inv * v
