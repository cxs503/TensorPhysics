"""FP64 variable-coefficient diffusion on uniform 1D Dirichlet grids."""
import torch
from .multigrid import restrict, prolong


def diffusion1d(face):
    """Return conservative -div(k grad) operator; face has n+1 positive values."""
    if face.ndim != 1 or face.numel() < 2 or face.dtype != torch.float64:
        raise ValueError("FP64 face coefficients required")
    if not torch.isfinite(face).all() or (face <= 0).any():
        raise ValueError("positive finite coefficients required")
    face = face.detach().clone()
    n = face.numel()-1
    scale = (n+1)**2
    def op(v):
        if v.shape != (n,) or v.dtype != face.dtype or v.device != face.device:
            raise ValueError("incompatible vector")
        p = torch.nn.functional.pad(v,(1,1))
        flux = face*(p[1:]-p[:-1])
        return scale*(flux[:-1]-flux[1:])
    return op


def diffusion_vcycle(face, *, sweeps=2, omega=2/3):
    """Galerkin coarse operators, tridiagonal storage, symmetric Jacobi V-cycle."""
    op = diffusion1d(face)
    n = face.numel()-1
    if ((n+1)&n) or sweeps < 1 or not 0 < omega < 1:
        raise ValueError("require n=2**k-1 and valid smoother")
    f = face.detach().clone()
    diag = (f[:-1]+f[1:])*(n+1)**2
    off = -f[1:-1]*(n+1)**2
    def build(d,e):
        size = d.numel()
        if size == 1:
            return (d,e,None)
        # P columns have support [1/2, 1, 1/2]; R=P.T/2.
        cd = (d[:-2:2]*0.25+d[1::2]+d[2::2]*0.25
              +e[::2]+e[1::2])*0.5
        ce = (0.25*d[2:-1:2]+0.5*e[1:-1:2]+0.5*e[2::2])*0.5
        return (d,e,build(cd,ce))
    levels = build(diag,off)
    def cycle(b,level):
        d,e,coarse = level
        if coarse is None:
            return b/d
        def mv(x):
            y = d*x
            y[:-1] += e*x[1:]
            y[1:] += e*x[:-1]
            return y
        x = torch.zeros_like(b)
        for _ in range(sweeps):
            x = x+omega*(b-mv(x))/d
        x = x+prolong(cycle(restrict(b-mv(x)),coarse))
        for _ in range(sweeps):
            x = x+omega*(b-mv(x))/d
        return x
    @torch.no_grad()
    def apply(b):
        if b.shape != (n,) or b.dtype != f.dtype or b.device != f.device:
            raise ValueError("incompatible vector")
        return cycle(b,levels)
    return apply
