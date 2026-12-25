import pytest
torch = pytest.importorskip("torch")
from tensorphysics.pcg import pcg


@pytest.mark.parametrize("n", [32, 128, 512])
def test_poisson(n):
    h = 1 / (n + 1)
    grid = torch.arange(1, n + 1, dtype=torch.float64) * h
    exact = torch.sin(torch.pi * grid)
    def matvec(v):
        padded = torch.nn.functional.pad(v, (1, 1))
        return (2*v - padded[:-2] - padded[2:]) / h**2
    b = torch.pi**2 * exact
    result = pcg(matvec, b, maxiter=2*n)
    assert result.converged
    assert result.residual_norm <= 1e-10 * float(b.norm())
    assert (result.x-exact).norm()/exact.norm() < h*h


def test_jacobi_and_dense_reference():
    diagonal = torch.logspace(0, 4, 64, dtype=torch.float64)
    b = torch.ones_like(diagonal)
    result = pcg(lambda v: diagonal*v, b, preconditioner=lambda v: v/diagonal)
    assert result.converged and result.iterations == 1
    torch.testing.assert_close(result.x, torch.linalg.solve(torch.diag(diagonal), b))


def test_breakdown_and_nonconvergence():
    b = torch.ones(4, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="breakdown"):
        pcg(lambda v: -v, b)
    result = pcg(lambda v: v, b, maxiter=0)
    assert not result.converged
    assert pcg(lambda v: v, torch.zeros_like(b)).iterations == 0
