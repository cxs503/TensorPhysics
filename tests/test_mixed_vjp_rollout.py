import pytest
torch = pytest.importorskip("torch")
from tensorphysics.mixed_vjp import mixed_mm


@pytest.mark.parametrize("steps", [1, 10, 50, 100])
def test_contracting_rollout(steps):
    gen = torch.Generator().manual_seed(751)
    a = torch.randn(19, 19, generator=gen, dtype=torch.float64)
    a = a / torch.linalg.matrix_norm(a, ord=2) * 0.99
    x = torch.randn(19, 64, generator=gen, dtype=torch.float64).requires_grad_()
    w = torch.randn(19, 64, generator=gen, dtype=torch.float64)
    results = []
    for mode in ("float64", "float32"):
        y = x
        for _ in range(steps):
            y = mixed_mm(a, y, mode)
        (dx,) = torch.autograd.grad(y, x, w)
        results.append((y, dx))
    y, dx = results[0]
    yy, dd = results[1]
    torch.testing.assert_close(y, yy, rtol=0, atol=0)
    assert dx.norm() > 0
    assert (dx - dd).norm() / dx.norm() < 1e-5
