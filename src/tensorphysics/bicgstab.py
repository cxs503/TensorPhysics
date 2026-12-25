"""Matrix-free real FP64 BiCGSTAB, with explicit true-residual acceptance."""
import math
import torch
from .pcg import PCGResult


@torch.no_grad()
def bicgstab(matvec, b, *, preconditioner=None, x0=None,
             rtol=1e-10, atol=0.0, maxiter=1000):
    if b.ndim != 1 or b.dtype != torch.float64 or not b.numel():
        raise ValueError("nonempty FP64 vector required")
    if not all(math.isfinite(t) and t >= 0 for t in (rtol, atol)) or maxiter < 0:
        raise ValueError("invalid stopping criteria")
    if x0 is not None and (x0.shape != b.shape or x0.dtype != b.dtype or x0.device != b.device):
        raise ValueError("incompatible initial state")
    def checked(op, v):
        y = op(v)
        if y.shape != b.shape or y.dtype != b.dtype or y.device != b.device:
            raise ValueError("incompatible operator output")
        if not torch.isfinite(y).all():
            raise FloatingPointError("nonfinite operator output")
        return y
    def nonzero(v):
        if not torch.isfinite(v) or v == 0:
            raise RuntimeError("BiCGSTAB breakdown")
        return v
    if not torch.isfinite(b).all():
        raise ValueError("nonfinite RHS")
    apply = preconditioner if preconditioner is not None else lambda v: v
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    r = b - checked(matvec, x)
    shadow = r.clone()
    threshold = max(atol, rtol * float(b.norm()))
    rn = float(r.norm())
    if rn <= threshold or maxiter == 0:
        return PCGResult(x, 0, rn, rn <= threshold)
    p = v = torch.zeros_like(b)
    rho_old = alpha = omega = b.new_tensor(1.)
    for i in range(1, maxiter + 1):
        rho = nonzero(torch.dot(shadow, r))
        beta = (rho / rho_old) * (alpha / omega)
        p = r + beta * (p - omega * v)
        ph = checked(apply, p)
        v = checked(matvec, ph)
        alpha = rho / nonzero(torch.dot(shadow, v))
        s = r - alpha * v
        if float(s.norm()) <= threshold:
            trial = x + alpha * ph
            rn = float((b - checked(matvec, trial)).norm())
            if rn <= threshold:
                return PCGResult(trial, i, rn, True)
        sh = checked(apply, s)
        t = checked(matvec, sh)
        omega = nonzero(torch.dot(t, s) / nonzero(torch.dot(t, t)))
        x = x + alpha * ph + omega * sh
        r = s - omega * t
        if float(r.norm()) <= threshold:
            rn = float((b - checked(matvec, x)).norm())
            if rn <= threshold:
                return PCGResult(x, i, rn, True)
        rho_old = rho
    rn = float((b - checked(matvec, x)).norm())
    return PCGResult(x, maxiter, rn, rn <= threshold)
