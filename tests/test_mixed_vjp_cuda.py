import pytest
torch = pytest.importorskip("torch")
from tensorphysics.mixed_vjp import mixed_mm


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_bf16_cuda_vjp():
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 hardware unavailable")
    if not any("out_dtype" in str(getattr(torch.ops.aten.mm, n)._schema)
               for n in torch.ops.aten.mm.overloads()):
        pytest.skip("Torch mm out_dtype unavailable")
    gen = torch.Generator(device="cuda").manual_seed(751)
    a = torch.randn(19, 19, device="cuda", dtype=torch.float64, generator=gen)
    x = torch.randn(19, 1024, device="cuda", dtype=torch.float64,
                    generator=gen).requires_grad_()
    g = torch.randn_like(x)
    y = mixed_mm(a, x, "bfloat16")
    torch.testing.assert_close(y, a @ x, rtol=0, atol=0)
    (dx,) = torch.autograd.grad(y, x, g)
    ref = a.T @ g
    assert dx.dtype == torch.float64
    assert torch.isfinite(dx).all()
    assert (dx-ref).norm() / ref.norm() < 0.02
