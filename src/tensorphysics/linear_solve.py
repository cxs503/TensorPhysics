"""Common forward-only Krylov interface for FP64 linear systems."""
import math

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


@torch.no_grad()
def solve_active_spd(operator, b, active, *, fixed=None, diagonal=None,
                     x0=None, rtol=1e-10, atol=0., maxiter=1000):
    """Solve a matrix-free FP64 field problem on a nonempty Boolean mask.

    The callable takes and returns full fields. It must be linear and SPD on
    the active subspace. Inactive values are prescribed by `fixed` (default
    zero). Only active entries of b, x0 and the optional Jacobi diagonal are
    used. Every supplied field must have the shape, device and dtype of b.

    Solve P^T A P u = P^T (b - A g), with P inserting active unknowns and
    g containing only prescribed values. Return the full field P u + g and
    the true active residual norm. Relative tolerance uses the reduced RHS.
    """
    if (not isinstance(b, torch.Tensor) or b.layout != torch.strided
            or b.dtype != torch.float64 or not b.ndim):
        raise ValueError("dense FP64 field required")
    if not callable(operator):
        raise TypeError("field operator must be callable")

    def check(field, name, dtype=b.dtype):
        if (not isinstance(field, torch.Tensor) or field.layout != torch.strided
                or field.shape != b.shape or field.device != b.device
                or field.dtype != dtype):
            raise ValueError(f"incompatible {name} field")

    check(active, "active", torch.bool)
    indices = active.reshape(-1).nonzero().flatten()
    if not indices.numel():
        raise ValueError("empty active mask")

    def restrict(field):
        return field.reshape(-1).index_select(0, indices)

    def expand(vector):
        return b.new_zeros(b.numel()).index_copy_(0, indices, vector).view(b.shape)

    def apply(field):
        out = operator(field)
        check(out, "operator output")
        return restrict(out)

    rhs = restrict(b)
    if fixed is not None:
        check(fixed, "fixed")
        lift = fixed.masked_fill(active, 0.)
        if not torch.isfinite(lift).all():
            raise ValueError("nonfinite prescribed values")
        rhs = rhs - apply(lift)
    preconditioner = None
    if diagonal is not None:
        check(diagonal, "diagonal")
        diag = restrict(diagonal)
        if (diag <= 0).any():
            raise ValueError("positive active diagonal required")
        preconditioner = jacobi(diag)
    if x0 is not None:
        check(x0, "initial")
        x0 = restrict(x0)
        if not torch.isfinite(x0).all():
            raise ValueError("nonfinite active initial state")

    result = pcg(lambda v: apply(expand(v)), rhs, preconditioner=preconditioner,
                 x0=x0, rtol=rtol, atol=atol, maxiter=maxiter)
    x = expand(result.x)
    if fixed is None:
        # PCG already evaluated the true residual on this identical field.
        return LinearSolveResult(x, result.iterations, result.residual_norm, result.converged)
    x = x + lift
    norm = float((restrict(b) - apply(x)).norm())
    if not math.isfinite(norm):
        raise FloatingPointError("nonfinite active residual")
    threshold = max(atol, rtol * float(rhs.norm()))
    return LinearSolveResult(x, result.iterations, norm, norm <= threshold)
