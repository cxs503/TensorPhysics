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


def poisson_nd(v):
    """Negative Laplacian on a uniform unit square/cube, zero Dirichlet."""
    out = torch.zeros_like(v)
    for axis, n in enumerate(v.shape):
        moved = v.movedim(axis, -1)
        padded = torch.nn.functional.pad(moved, (1, 1))
        term = (2*moved-padded[..., :-2]-padded[..., 2:])*(n+1)**2
        out = out + term.movedim(-1, axis)
    return out


def _transfer_nd(v, up):
    for axis in range(v.ndim):
        w = v.movedim(axis, -1)
        if up:
            p = torch.nn.functional.pad(w, (1,1))
            out = w.new_empty((*w.shape[:-1], 2*w.shape[-1]+1))
            out[..., 1::2] = w
            out[..., ::2] = (p[..., :-1]+p[..., 1:])*0.5
        else:
            out = (w[..., :-2:2]+2*w[..., 1::2]+w[..., 2::2])*0.25
        v = out.movedim(-1, axis)
    return v


def poisson_vcycle_nd(n, dim, *, sweeps=2, omega=2/3):
    """Fixed V-cycle on equal-sized 2D/3D grids; flattened PCG interface."""
    if dim not in (2,3) or n < 1 or ((n+1)&n) or sweeps < 1 or not 0 < omega < 1:
        raise ValueError("require dim=2 or 3, n=2**k-1 and valid smoother")
    def cycle(b):
        size = b.shape[0]
        inv_diag = 1/(2*dim*(size+1)**2)
        if size == 1:
            return b*inv_diag
        x = torch.zeros_like(b)
        for _ in range(sweeps):
            x = x + omega*inv_diag*(b-poisson_nd(x))
        x = x + _transfer_nd(cycle(_transfer_nd(b-poisson_nd(x), False)), True)
        for _ in range(sweeps):
            x = x + omega*inv_diag*(b-poisson_nd(x))
        return x
    @torch.no_grad()
    def apply(b):
        if b.shape != (n**dim,) or b.dtype != torch.float64:
            raise ValueError("incompatible flattened FP64 RHS")
        return cycle(b.reshape((n,)*dim)).reshape(-1)
    return apply
