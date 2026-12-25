"""Dense mixed-precision iterative refinement; FP64 residual and state."""
import math
import torch
from .pcg import PCGResult


@torch.no_grad()
def refine(a, b, *, rtol=1e-12, atol=0., maxiter=20):
    if a.layout != torch.strided or b.ndim != 1 or not b.numel() or a.shape != (b.numel(), b.numel()):
        raise ValueError("dense square matrix and nonempty vector required")
    if a.dtype != torch.float64 or b.dtype != torch.float64 or a.device != b.device:
        raise ValueError("same-device FP64 inputs required")
    if not all(math.isfinite(t) and t >= 0 for t in (rtol, atol)) or maxiter < 0:
        raise ValueError("invalid stopping criteria")
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("nonfinite input")
    with torch.autocast(device_type=b.device.type, enabled=False):
        x = torch.zeros_like(b)
        threshold = max(atol, rtol*float(b.norm()))
        rn = float(b.norm())
        if rn <= threshold or maxiter == 0:
            return PCGResult(x, 0, rn, rn <= threshold)
        low = a.float()
        if not torch.isfinite(low).all():
            raise FloatingPointError("FP32 matrix overflow")
        lu, piv = torch.linalg.lu_factor(low)
        for i in range(1, maxiter+1):
            r = b-a@x
            scale = r.abs().max()
            if not torch.isfinite(scale):
                raise FloatingPointError("nonfinite residual")
            if scale == 0:
                return PCGResult(x, i-1, 0., True)
            correction = torch.linalg.lu_solve(lu,piv,(r/scale).float()[:,None])[:,0].double()*scale
            trial = x+correction
            if not torch.isfinite(trial).all():
                raise FloatingPointError("nonfinite correction")
            rn = float((b-a@trial).norm())
            if rn <= threshold:
                return PCGResult(trial,i,rn,True)
            if torch.equal(trial,x):
                return PCGResult(trial,i,rn,False)
            x = trial
        return PCGResult(x,maxiter,rn,False)
