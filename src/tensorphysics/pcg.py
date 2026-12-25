"""Matrix-free PCG for real symmetric positive definite systems.

Forward numerical solver only; implicit differentiation is a separate contract.
"""
from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class PCGResult:
    x: torch.Tensor
    iterations: int
    residual_norm: float
    converged: bool


@torch.no_grad()
def pcg(matvec, b, *, preconditioner=None, x0=None, rtol=1e-10,
        atol=0.0, maxiter=1000):
    """Solve A x = b; preconditioner applies an SPD approximate inverse."""
    if b.ndim != 1 or b.dtype != torch.float64 or not b.numel():
        raise ValueError("nonempty FP64 vector required")
    if not all(math.isfinite(t) and t >= 0 for t in (rtol, atol)) or maxiter < 0:
        raise ValueError("invalid stopping criteria")
    if x0 is not None and (x0.shape != b.shape or x0.dtype != b.dtype or x0.device != b.device):
        raise ValueError("incompatible initial state")

    def checked(op, v):
        y = op(v)
        if y.shape != b.shape or y.dtype != b.dtype or y.device != b.device:
            raise ValueError("operator output incompatible with RHS")
        if not torch.isfinite(y).all():
            raise FloatingPointError("nonfinite operator output")
        return y

    if not torch.isfinite(b).all():
        raise ValueError("nonfinite RHS")
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - checked(matvec, x)
    threshold = max(atol, rtol * float(b.norm()))
    rn = float(r.norm())
    if rn <= threshold or maxiter == 0:
        return PCGResult(x, 0, rn, rn <= threshold)
    apply = preconditioner if preconditioner is not None else lambda v: v
    z = checked(apply, r)
    p = z.clone()
    rz = torch.dot(r, z)
    for i in range(1, maxiter + 1):
        ap = checked(matvec, p)
        pap = torch.dot(p, ap)
        if not torch.isfinite(rz) or not torch.isfinite(pap) or rz <= 0 or pap <= 0:
            raise RuntimeError("PCG breakdown: nonpositive or nonfinite curvature")
        alpha = rz / pap
        x = x + alpha * p
        r = r - alpha * ap
        if float(r.norm()) <= threshold:
            r = b - checked(matvec, x)
            rn = float(r.norm())
            if rn <= threshold:
                return PCGResult(x, i, rn, True)
            z = checked(apply, r)
            p = z.clone()
            rz = torch.dot(r, z)
            continue
        z = checked(apply, r)
        next_rz = torch.dot(r, z)
        p = z + (next_rz / rz) * p
        rz = next_rz
    rn = float((b - checked(matvec, x)).norm())
    return PCGResult(x, maxiter, rn, rn <= threshold)
