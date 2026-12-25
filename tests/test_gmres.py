import pytest
torch = pytest.importorskip("torch")
from tensorphysics.gmres import gmres


@pytest.mark.parametrize("restart", [2, 5, 20])
def test_nonsymmetric(restart):
    n = 20
    a = 4*torch.eye(n, dtype=torch.float64)
    a += torch.diag(torch.ones(n-1, dtype=a.dtype), 1)
    a -= 2*torch.diag(torch.ones(n-1, dtype=a.dtype), -1)
    b = torch.arange(1,n+1,dtype=a.dtype)
    result = gmres(lambda v: a@v,b,restart=restart,maxiter=300,
                   preconditioner=lambda v: v/a.diag())
    assert result.converged
    assert result.residual_norm <= 1e-10 * float(b.norm())
    torch.testing.assert_close(result.x,torch.linalg.solve(a,b),rtol=1e-8,atol=1e-9)


def test_happy_and_unhappy_breakdown():
    b = torch.ones(4,dtype=torch.float64)
    assert gmres(lambda v: v,b).iterations == 1
    assert not gmres(torch.zeros_like,b).converged
    assert gmres(lambda v: v,torch.zeros_like(b)).iterations == 0
    assert not gmres(lambda v: v,b,maxiter=0).converged
