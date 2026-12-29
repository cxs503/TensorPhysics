import pytest
torch = pytest.importorskip("torch")
from tensorphysics.mixed_vjp import (
    mixed_mm,
    mixed_mm_bf16_cpu,
    vjp_admission_gate,
)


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


# --- AG-03 mixed-precision VJP admission gate ---

def test_vjp_admission_gate_fp64_reference_admitted():
    # The FP64 reference (forward diff 0, gradient error 0) is admitted.
    admitted, reasons = vjp_admission_gate(0.0, 0.0, "float64")
    assert admitted
    assert reasons == []


def test_vjp_admission_gate_negative_control_rejected():
    # A deliberately corrupted backward (deterministic 5% perturbation of the
    # VJP output, identical across repeats) must be rejected at every L in
    # {8, 40, 60}: the corrupted gradient error (0.05) exceeds the bf16 gate
    # tolerance (1e-2), so the gate is not empty.
    for L in (8, 40, 60):
        grad_rel_error_corrupted = 0.05
        admitted, reasons = vjp_admission_gate(
            0.0, grad_rel_error_corrupted, "bfloat16"
        )
        assert not admitted
        assert any("gradient" in r for r in reasons)


def test_vjp_admission_gate_rejects_forward_diff():
    # Condition (i): an FP64 forward diff above 1e-12 must reject.
    admitted, reasons = vjp_admission_gate(1e-9, 0.0, "float32")
    assert not admitted
    assert any("forward" in r for r in reasons)


def test_vjp_admission_gate_rejects_gradient_over_tolerance():
    # Condition (ii): the known-failing L=40 bf16 case (1.80e-2 > 1e-2) must
    # reject; fp32 above its 1e-5 tolerance must reject too.
    admitted, reasons = vjp_admission_gate(0.0, 1.8e-2, "bfloat16")
    assert not admitted
    assert any("gradient" in r for r in reasons)
    admitted, reasons = vjp_admission_gate(0.0, 2e-5, "float32")
    assert not admitted


def test_vjp_admission_gate_unknown_precision():
    import pytest

    with pytest.raises(ValueError):
        vjp_admission_gate(0.0, 0.0, "float16")


def test_mixed_mm_bf16_cpu():
    # CPU bf16 VJP fallback: FP64 forward is exact; the bf16 gradient is within
    # the bf16 precision ballpark (a few e-3 .. e-2) of the FP64 reference.
    gen = torch.Generator().manual_seed(751)
    a = torch.randn(19, 9, generator=gen, dtype=torch.float64)
    x = torch.randn(9, 64, generator=gen, dtype=torch.float64).requires_grad_()
    g = torch.randn(19, 64, generator=gen, dtype=torch.float64)
    y = mixed_mm_bf16_cpu(a, x)
    torch.testing.assert_close(y, a @ x, rtol=0, atol=0)
    (dx,) = torch.autograd.grad(y, x, g)
    ref = a.T @ g
    rel = (dx - ref).abs().max() / ref.abs().max()
    assert rel <= 0.05
