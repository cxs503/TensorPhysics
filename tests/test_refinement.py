import pytest
torch = pytest.importorskip("torch")
from tensorphysics.refinement import refine


@pytest.mark.parametrize("condition",[10.,1000.,100000.])
def test_refinement(condition):
    gen = torch.Generator().manual_seed(751)
    q,_ = torch.linalg.qr(torch.randn(24,24,dtype=torch.float64,generator=gen))
    a = (q*torch.logspace(0,torch.log10(torch.tensor(condition)).item(),24,dtype=q.dtype))@q.T
    b = torch.randn(24,dtype=q.dtype,generator=gen)
    result = refine(a,b,rtol=1e-10,maxiter=30)
    assert result.converged
    assert result.residual_norm <= 1e-10*float(b.norm())
    torch.testing.assert_close(result.x,torch.linalg.solve(a,b),rtol=1e-7,atol=1e-9)


def test_zero_and_budget():
    a = torch.eye(3,dtype=torch.float64)
    b = torch.ones(3,dtype=a.dtype)
    assert refine(a,b*0).iterations == 0
    assert not refine(a,b,maxiter=0).converged


def test_singular_low_precision():
    a = torch.tensor([[1.,1.],[1.,1.+1e-10]],dtype=torch.float64)
    with pytest.raises(RuntimeError):
        refine(a,torch.ones(2,dtype=a.dtype))
