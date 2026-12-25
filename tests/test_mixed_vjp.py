import pytest
torch = pytest.importorskip("torch")
from tensorphysics.mixed_vjp import mixed_mm


@pytest.mark.parametrize("mode", ["float64", "float32"])
def test_forward_and_vjp(mode):
    gen = torch.Generator().manual_seed(751)
    a = torch.randn(19, 9, generator=gen, dtype=torch.float64)
    x = torch.randn(9, 64, generator=gen, dtype=torch.float64).requires_grad_()
    g = torch.randn(19, 64, generator=gen, dtype=torch.float64)
    y = mixed_mm(a, x, mode)
    torch.testing.assert_close(y, a @ x, rtol=0, atol=0)
    (dx,) = torch.autograd.grad(y, x, g)
    tol = 1e-12 if mode == "float64" else 2e-5
    torch.testing.assert_close(dx, a.T @ g, rtol=tol, atol=tol)


def test_exact_trainable_matrix():
    a = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
    x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(mixed_mm, (a, x))


def test_reject_unsupported():
    a = torch.eye(2, dtype=torch.float64)
    with pytest.raises(RuntimeError):
        mixed_mm(a, a, "bfloat16")
    with pytest.raises(ValueError):
        mixed_mm(a.requires_grad_(), a, "float32")
    with pytest.raises(ValueError):
        mixed_mm(a, a.float())
