"""Symmetric geometric V-cycle for 1D uniform Dirichlet Poisson grids.

Interior sizes are 2**k-1. Restriction is half the transpose of
linear interpolation; equal pre/post weighted Jacobi sweeps.
"""
import torch


def poisson1d(v):
    h = 1.0 / (v.numel()+1)
    p = torch.nn.functional.pad(v, (1,1))
    return (2*v-p[:-2]-p[2:]) / h**2


def restrict(v):
    return (v[:-2:2] + 2*v[1::2] + v[2::2]) * 0.25


def prolong(v):
    p = torch.nn.functional.pad(v, (1,1))
    out = v.new_empty(2*v.numel()+1)
    out[1::2] = v
    out[::2] = (p[:-1]+p[1:])*0.5
    return out


def poisson_vcycle(n, *, sweeps=2, omega=2/3):
    """Return a fixed linear approximate inverse for the 1D Poisson operator."""
    if n < 1 or ((n+1)&n) or sweeps < 1 or not 0 < omega < 1:
        raise ValueError("require n=2**k-1, positive sweeps, 0<omega<1")

    def cycle(b):
        size = b.numel()
        h = 1.0/(size+1)
        inv_diag = h*h/2
        if size == 1:
            return b*inv_diag
        x = torch.zeros_like(b)
        for _ in range(sweeps):
            x = x + omega*inv_diag*(b-poisson1d(x))
        x = x + prolong(cycle(restrict(b-poisson1d(x))))
        for _ in range(sweeps):
            x = x + omega*inv_diag*(b-poisson1d(x))
        return x

    @torch.no_grad()
    def apply(b):
        if b.shape != (n,) or b.dtype != torch.float64:
            raise ValueError("incompatible FP64 RHS")
        return cycle(b)
    return apply
