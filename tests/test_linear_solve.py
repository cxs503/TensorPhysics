import pytest
torch = pytest.importorskip("torch")
from tensorphysics.linear_solve import solve_linear, jacobi


@pytest.mark.parametrize("method", ["pcg", "bicgstab", "gmres"])
@pytest.mark.parametrize("layout", ["dense", "coo", "csr", "callable"])
def test_linear_dispatch(method, layout):
    n = 12
    a = 4*torch.eye(n,dtype=torch.float64)
    a -= torch.diag(torch.ones(n-1,dtype=a.dtype),1)
    a -= torch.diag(torch.ones(n-1,dtype=a.dtype),-1)
    b = torch.arange(1,n+1,dtype=a.dtype)
    operator = {"dense":lambda:a, "coo":a.to_sparse,
                "csr":a.to_sparse_csr, "callable":lambda:lambda v:a@v}[layout]()
    result = solve_linear(operator,b,method=method,preconditioner=jacobi(a.diag()))
    assert result.converged
    assert result.residual_norm <= 1e-10*float(b.norm())
    torch.testing.assert_close(result.x,torch.linalg.solve(a,b),rtol=1e-8,atol=1e-9)


def test_invalid_inputs():
    b = torch.ones(3,dtype=torch.float64)
    with pytest.raises(ValueError):
        solve_linear(torch.eye(2,dtype=b.dtype),b)
    with pytest.raises(ValueError):
        solve_linear(lambda v:v,b,method="unknown")
    with pytest.raises(ValueError):
        jacobi(torch.zeros_like(b))
