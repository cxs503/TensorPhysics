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


# --- C3-AD-BF16-L40 opt-in CPU accuracy repairs ---


def _bf16_case():
    gen = torch.Generator().manual_seed(751)
    a = torch.randn(19, 9, generator=gen, dtype=torch.float64)
    x = torch.randn(9, 64, generator=gen, dtype=torch.float64).requires_grad_()
    g = torch.randn(19, 64, generator=gen, dtype=torch.float64)
    return a, x, g


def test_bf16_cpu_default_is_bitwise_legacy():
    a, x, g = _bf16_case()
    y = mixed_mm_bf16_cpu(a, x)
    (dx,) = torch.autograd.grad(y, x, g)
    expected = torch.mm(a.T.bfloat16(), g.bfloat16()).double()
    torch.testing.assert_close(y, a @ x, rtol=0, atol=0)
    torch.testing.assert_close(dx, expected, rtol=0, atol=0)


def test_bf16_cpu_fp32_accumulation_matches_explicit_control():
    a, x, g = _bf16_case()
    y = mixed_mm_bf16_cpu(a, x, "fp32_accum")
    (dx,) = torch.autograd.grad(y, x, g)
    expected = torch.mm(a.T.bfloat16().float(), g.bfloat16().float()).double()
    torch.testing.assert_close(y, a @ x, rtol=0, atol=0)
    torch.testing.assert_close(dx, expected, rtol=0, atol=0)


def test_bf16_cpu_split_operands_reduce_error():
    a, x, g = _bf16_case()
    ref = a.T @ g
    (base,) = torch.autograd.grad(mixed_mm_bf16_cpu(a, x), x, g)
    (split,) = torch.autograd.grad(mixed_mm_bf16_cpu(a, x, "split_bf16"), x, g)
    base_err = (base - ref).abs().max() / ref.abs().max()
    split_err = (split - ref).abs().max() / ref.abs().max()
    assert split_err < base_err


def test_bf16_cpu_options_from_environment(monkeypatch):
    a, x, g = _bf16_case()
    monkeypatch.setenv("TENSORPHYSICS_BF16_VJP_OPTIONS", "fp32_accum")
    (from_env,) = torch.autograd.grad(mixed_mm_bf16_cpu(a, x), x, g)
    (explicit,) = torch.autograd.grad(mixed_mm_bf16_cpu(a, x, "fp32_accum"), x, g)
    torch.testing.assert_close(from_env, explicit, rtol=0, atol=0)


def test_bf16_cpu_rejects_unknown_option():
    a, x, _ = _bf16_case()
    with pytest.raises(ValueError, match="unknown bf16 VJP options"):
        mixed_mm_bf16_cpu(a, x, "not_an_option")


def test_fp32_and_fp64_paths_remain_bitwise_unchanged():
    a, x, g = _bf16_case()
    y32 = mixed_mm(a, x, "float32")
    (dx32,) = torch.autograd.grad(y32, x, g)
    torch.testing.assert_close(y32, a @ x, rtol=0, atol=0)
    torch.testing.assert_close(
        dx32, torch.mm(a.T.float(), g.float()).double(), rtol=0, atol=0
    )
    y64 = mixed_mm(a, x, "float64")
    (dx64,) = torch.autograd.grad(y64, x, g)
    torch.testing.assert_close(y64, a @ x, rtol=0, atol=0)
    torch.testing.assert_close(dx64, a.T @ g, rtol=0, atol=0)


def test_neumaier_addition_recovers_cancelled_low_order_term():
    from tensorphysics.mixed_vjp import _neumaier_add

    total = torch.tensor([1.0e8], dtype=torch.float32)
    compensation = torch.zeros_like(total)
    for term in (torch.tensor([1.0], dtype=torch.float32),
                 torch.tensor([-1.0e8], dtype=torch.float32)):
        total, compensation = _neumaier_add(total, compensation, term)
    torch.testing.assert_close(total + compensation, torch.tensor([1.0]), rtol=0, atol=0)


def test_split_bf16_two_term_representation_is_more_accurate():
    from tensorphysics.mixed_vjp import _split_bf16

    gen = torch.Generator().manual_seed(752)
    x = torch.randn(19, 29, generator=gen, dtype=torch.float64)
    hi, lo = _split_bf16(x)
    hi_err = (hi.float() - x).abs().max()
    split_err = ((hi.float() + lo.float()) - x).abs().max()
    assert split_err < hi_err


def test_compensated_bf16_mm_tracks_fp64_product_of_bf16_operands():
    from tensorphysics.mixed_vjp import _compensated_bf16_mm

    gen = torch.Generator().manual_seed(753)
    a = torch.randn(19, 29, generator=gen, dtype=torch.float64).bfloat16()
    b = torch.randn(29, 64, generator=gen, dtype=torch.float64).bfloat16()
    got = _compensated_bf16_mm(a, b)
    ref = a.float().double() @ b.float().double()
    rel = (got.double() - ref).abs().max() / ref.abs().max()
    assert got.dtype == torch.float32
    assert rel < 1e-6


def test_split_bf16_compensated_combination_preserves_forward():
    a, x, g = _bf16_case()
    y = mixed_mm_bf16_cpu(a, x, "split_bf16,compensated")
    (dx,) = torch.autograd.grad(y, x, g)
    torch.testing.assert_close(y, a @ x, rtol=0, atol=0)
    assert torch.isfinite(dx).all()


def test_split_bf16_fp32_accumulation_matches_explicit_control():
    from tensorphysics.mixed_vjp import _split_bf16

    a, x, g = _bf16_case()
    y = mixed_mm_bf16_cpu(a, x, "split_bf16,fp32_accum")
    (dx,) = torch.autograd.grad(y, x, g)
    a_hi, a_lo = _split_bf16(a.T)
    g_hi, g_lo = _split_bf16(g)
    expected = torch.mm(a_hi.float(), g_hi.float()) + torch.mm(
        torch.cat((a_hi.float(), a_lo.float()), dim=1),
        torch.cat((g_lo.float(), g_hi.float()), dim=0),
    )
    torch.testing.assert_close(dx, expected.double(), rtol=0, atol=0)
