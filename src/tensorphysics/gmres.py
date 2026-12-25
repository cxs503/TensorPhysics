"""Restarted real FP64 GMRES with right preconditioning."""
import math
import torch
from .pcg import PCGResult


@torch.no_grad()
def gmres(matvec, b, *, preconditioner=None, x0=None,
          rtol=1e-10, atol=0., maxiter=1000, restart=30):
    if b.ndim != 1 or b.dtype != torch.float64 or not b.numel():
        raise ValueError("nonempty FP64 vector required")
    if not all(math.isfinite(t) and t >= 0 for t in (rtol, atol)) or maxiter < 0 or restart < 1:
        raise ValueError("invalid stopping criteria")
    if x0 is not None and (x0.shape != b.shape or x0.dtype != b.dtype or x0.device != b.device):
        raise ValueError("incompatible initial state")
    if not torch.isfinite(b).all():
        raise ValueError("nonfinite RHS")
    def checked(op, v):
        y = op(v)
        if y.shape != b.shape or y.dtype != b.dtype or y.device != b.device:
            raise ValueError("incompatible operator output")
        if not torch.isfinite(y).all():
            raise FloatingPointError("nonfinite operator output")
        return y
    apply = preconditioner if preconditioner is not None else lambda v: v
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    threshold = max(atol, rtol * float(b.norm()))
    count = 0
    while True:
        r = b - checked(matvec, x)
        beta = r.norm()
        rn = float(beta)
        if rn <= threshold or count >= maxiter:
            return PCGResult(x, count, rn, rn <= threshold)
        m = min(restart, maxiter-count, b.numel())
        q = [r / beta]
        z = []
        h = b.new_zeros((m+1,m))
        rhs = b.new_zeros(m+1)
        rhs[0] = beta
        for j in range(m):
            z.append(checked(apply, q[j]).clone())
            w = checked(matvec, z[-1]).clone()
            scale = w.norm()
            # Twice-modified Gram-Schmidt for loss of orthogonality.
            for _ in range(2):
                for k in range(j+1):
                    c = torch.dot(q[k], w)
                    h[k,j] += c
                    w = w-c*q[k]
            h[j+1,j] = w.norm()
            breakdown = bool(h[j+1,j] <= torch.finfo(b.dtype).eps * scale)
            # SVD handles rank-deficient projected problems on CPU and CUDA.
            y = torch.linalg.pinv(h[:j+2,:j+1]) @ rhs[:j+2]
            trial = x + torch.stack(z, dim=1) @ y
            count += 1
            rn = float((b-checked(matvec,trial)).norm())
            if rn <= threshold:
                return PCGResult(trial,count,rn,True)
            if breakdown:
                return PCGResult(trial,count,rn,False)
            q.append(w/h[j+1,j])
        x = trial
