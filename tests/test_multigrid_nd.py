import pytest
torch = pytest.importorskip("torch")
from tensorphysics.multigrid import poisson_nd, poisson_vcycle_nd, _transfer_nd
from tensorphysics.pcg import pcg


@pytest.mark.parametrize("dim,n", [(2,15),(2,31),(2,63),(3,7),(3,15)])
def test_nd_pcg(dim,n):
    gen = torch.Generator().manual_seed(751)
    b = torch.randn(n**dim,dtype=torch.float64,generator=gen)
    def op(v):
        return poisson_nd(v.reshape((n,)*dim)).reshape(-1)
    baseline = pcg(op,b,rtol=1e-9,maxiter=1000)
    accelerated = pcg(op,b,preconditioner=poisson_vcycle_nd(n,dim),
                      rtol=1e-9,maxiter=1000)
    assert baseline.converged and accelerated.converged
    assert accelerated.iterations < baseline.iterations
    assert accelerated.residual_norm <= 1e-9*float(b.norm())
    torch.testing.assert_close(accelerated.x,baseline.x,rtol=1e-6,atol=1e-9)


@pytest.mark.parametrize("dim",[2,3])
def test_transfer_and_symmetry(dim):
    gen = torch.Generator().manual_seed(751)
    fine = torch.randn((7,)*dim,dtype=torch.float64,generator=gen)
    coarse = torch.randn((3,)*dim,dtype=torch.float64,generator=gen)
    torch.testing.assert_close((_transfer_nd(fine,False)*coarse).sum(),
                               (fine*_transfer_nd(coarse,True)).sum()/2**dim)
    a = fine.reshape(-1)
    b = torch.randn(a.shape,dtype=a.dtype,generator=gen)
    m = poisson_vcycle_nd(7,dim)
    torch.testing.assert_close(torch.dot(a,m(b)),torch.dot(m(a),b))
    assert torch.dot(a,m(a)) > 0
