import pytest
torch = pytest.importorskip("torch")
from tensorphysics.bicgstab import bicgstab


@pytest.mark.parametrize("n", [16, 32, 64])
def test_advection_diffusion(n):
    h = 1 / (n + 1)
    grid = torch.arange(1, n + 1, dtype=torch.float64) * h
    exact = torch.sin(torch.pi * grid)
    diffusion, speed = 0.1, 1.0
    def matvec(v):
        p = torch.nn.functional.pad(v, (1, 1))
        return diffusion * (2*v-p[:-2]-p[2:])/h**2 + speed*(v-p[:-2])/h
    b = matvec(exact)
    result = bicgstab(matvec, b, maxiter=10*n)
    assert result.converged
    assert result.residual_norm <= 1e-10 * float(b.norm())
    torch.testing.assert_close(result.x, exact, rtol=1e-7, atol=1e-8)


def test_dense_reference():
    a = torch.tensor([[4., 2., 0.], [-1., 5., 1.], [0., -2., 3.]], dtype=torch.float64)
    b = torch.tensor([1., 2., 3.], dtype=torch.float64)
    result = bicgstab(lambda v: a@v, b, preconditioner=lambda v: v/a.diag())
    assert result.converged
    torch.testing.assert_close(result.x, torch.linalg.solve(a,b), rtol=1e-9, atol=1e-10)


def test_failure_and_zero_rhs():
    b = torch.ones(4, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="breakdown"):
        bicgstab(torch.zeros_like, b)
    assert not bicgstab(lambda v: v, b, maxiter=0).converged
    assert bicgstab(lambda v: v, torch.zeros_like(b)).converged
