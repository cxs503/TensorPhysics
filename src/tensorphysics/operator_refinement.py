"""Matrix-free iterative refinement with explicit low-precision correction."""
import math
import torch
from .pcg import PCGResult


@torch.no_grad()
def refine_operator(matvec, correction, b, *, rtol=1e-10, atol=0., maxiter=30):
    """FP64 matvec and FP32 approximate inverse callback; no silent fallback."""
    if b.ndim != 1 or not b.numel() or b.dtype != torch.float64:
        raise ValueError("nonempty FP64 vector required")
    if not torch.isfinite(b).all() or not all(math.isfinite(t) and t >= 0 for t in (rtol,atol)) or maxiter < 0:
        raise ValueError("invalid RHS or stopping criteria")
    def checked(op,v,dtype):
        y = op(v)
        if y.shape != b.shape or y.device != b.device or y.dtype != dtype:
            raise ValueError("incompatible operator output")
        if not torch.isfinite(y).all():
            raise FloatingPointError("nonfinite operator output")
        return y
    with torch.autocast(device_type=b.device.type,enabled=False):
        x = torch.zeros_like(b)
        threshold = max(atol,rtol*float(b.norm()))
        for i in range(maxiter+1):
            r = b-checked(matvec,x,torch.float64)
            rn = float(r.norm())
            if rn <= threshold or i == maxiter:
                return PCGResult(x,i,rn,rn <= threshold)
            scale = r.abs().max()
            d = checked(correction,(r/scale).float(),torch.float32).double()*scale
            trial = x+d
            if not torch.isfinite(trial).all():
                raise FloatingPointError("nonfinite corrected state")
            if torch.equal(trial,x):
                return PCGResult(x,i+1,rn,False)
            x = trial
