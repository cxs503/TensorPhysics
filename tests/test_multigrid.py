import pytest
torch = pytest.importorskip("torch")
from tensorphysics.multigrid import poisson1d, poisson_vcycle, restrict, prolong
from tensorphysics.pcg import pcg


def test_transfer_adjoint():
    gen = torch.Generator().manual_seed(751)
    fine = torch.randn(31,dtype=torch.float64,generator=gen)
    coarse = torch.randn(15,dtype=torch.float64,generator=gen)
    torch.testing.assert_close(torch.dot(restrict(fine),coarse),
                               0.5*torch.dot(fine,prolong(coarse)))


@pytest.mark.parametrize("n", [31,127,511])
def test_multigrid_pcg(n):
    gen = torch.Generator().manual_seed(751)
    b = torch.randn(n,dtype=torch.float64,generator=gen)
    baseline = pcg(poisson1d,b,maxiter=4*n,rtol=1e-9)
    accelerated = pcg(poisson1d,b,preconditioner=poisson_vcycle(n),
                      maxiter=4*n,rtol=1e-9)
    assert baseline.converged and accelerated.converged
    assert accelerated.residual_norm <= 1e-9*float(b.norm())
    assert accelerated.iterations < baseline.iterations
    torch.testing.assert_close(accelerated.x,baseline.x,rtol=1e-7,atol=1e-9)


def test_vcycle_symmetry():
    gen = torch.Generator().manual_seed(751)
    a,b = [torch.randn(63,dtype=torch.float64,generator=gen) for _ in range(2)]
    m = poisson_vcycle(63)
    torch.testing.assert_close(torch.dot(a,m(b)),torch.dot(m(a),b))
    assert torch.dot(a,m(a)) > 0
