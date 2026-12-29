"""Experimental dense FP64 forward / mixed first-order VJP.

Inspired by TensorLBM mixed_ad.py at ddc5cadb71ed44e02dc737917edbf5b2006179f1.
Torch is an optional dependency; import this module only when needed.
"""
import os

import torch
from torch.autograd.function import once_differentiable


class _MixedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, x, mode):
        ctx.save_for_backward(a)
        ctx.mode = mode
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.mm(a, x)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        with torch.autocast(device_type=g.device.type, enabled=False):
            if ctx.mode == "float32":
                dx = torch.mm(a.T.float(), g.float())
            else:
                dx = torch.mm(a.T.bfloat16(), g.bfloat16(), out_dtype=torch.float32)
        return None, dx.double(), None


def mixed_mm(a, x, mode="float64"):
    """Dense FP64 forward; approximate VJP only for a constant left matrix.

    Low precision is opt-in, first-order only. Backend errors propagate.
    FP32 arithmetic follows the caller's backend matmul precision settings.
    """
    if mode not in ("float64", "float32", "bfloat16"):
        raise ValueError("unknown VJP precision")
    if a.ndim != 2 or x.ndim != 2 or a.shape[1] != x.shape[0]:
        raise ValueError("incompatible matrix shapes")
    if a.layout != torch.strided or x.layout != torch.strided:
        raise ValueError("dense strided matrices required")
    if a.dtype != torch.float64 or x.dtype != torch.float64 or a.device != x.device:
        raise ValueError("same-device FP64 matrices required")
    if mode == "float64":
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.mm(a, x)
    if a.requires_grad:
        raise ValueError("mixed VJP requires constant left matrix")
    if mode == "bfloat16":
        if x.device.type != "cuda":
            raise RuntimeError("BF16 VJP requires supported CUDA hardware")
        # out_dtype is not available on all supported Torch releases.
        # Check the installed operator schema, not a guessed version cutoff.
        schema = str(torch.ops.aten.mm.overloads())
        if "dtype" not in schema or not any(
            "out_dtype" in str(getattr(torch.ops.aten.mm, name)._schema)
            for name in torch.ops.aten.mm.overloads()
        ):
            raise RuntimeError("BF16 VJP requires torch.mm out_dtype support")
        with torch.cuda.device(x.device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("BF16 VJP requires supported CUDA hardware")
    return _MixedMM.apply(a, x, mode)


# --------------------------------------------------------------------------- #
# Mixed-precision VJP admission gate (HPC agenda AG-03, case TP-MIXED-VJP-GATE-L40L60)
# --------------------------------------------------------------------------- #
# A precision mode is admitted only if both machine-checkable conditions hold:
#   (i) the FP64 forward is unchanged (relative difference <= FP64_FORWARD_TOL
#       for the same trajectory), and
#   (ii) the gradient is within GRAD_TOL[precision] of the centred finite
#       difference of the same trajectory (float64 reference).
# The same gate must reject a deliberately corrupted backward (negative control).

FP64_FORWARD_TOL = 1e-12
GRAD_TOL = {"float64": 1e-5, "float32": 1e-5, "bfloat16": 1e-2}


def vjp_admission_gate(fp64_forward_diff, grad_rel_error, precision):
    """Admit a mixed-precision VJP mode iff conditions (i) and (ii) both hold.

    ``fp64_forward_diff``: maximum absolute relative difference between the FP64
        forward of the mixed-precision path and the FP64 reference trajectory
        (non-negative; the agenda acceptance requires 0, the gate tolerates
        ``<= FP64_FORWARD_TOL``).
    ``grad_rel_error``: relative error of the VJP gradient against the centred
        finite-difference reference of the same trajectory (non-negative).
    ``precision``: one of ``GRAD_TOL`` keys (``"float64"`` / ``"float32"`` /
        ``"bfloat16"``).

    Returns ``(admitted, reasons)``; ``reasons`` is empty iff ``admitted``.
    """
    if precision not in GRAD_TOL:
        raise ValueError(f"unknown VJP precision {precision!r}")
    reasons = []
    if not (0.0 <= fp64_forward_diff <= FP64_FORWARD_TOL):
        reasons.append(
            f"FP64 forward diff {fp64_forward_diff:.3e} exceeds {FP64_FORWARD_TOL:.0e}"
        )
    if not (0.0 <= grad_rel_error <= GRAD_TOL[precision]):
        reasons.append(
            f"gradient rel error {grad_rel_error:.3e} exceeds "
            f"{GRAD_TOL[precision]:.0e} for {precision}"
        )
    return (not reasons), reasons


_BF16_OPTION_NAMES = frozenset(
    {"fp32_accum", "split_bf16", "compensated", "fp32_state"}
)


def _parse_bf16_options(options=None):
    """Return validated CPU-bf16 options; the empty set is the legacy path."""
    if options is None:
        options = os.environ.get("TENSORPHYSICS_BF16_VJP_OPTIONS", "")
    if isinstance(options, str):
        items = [item.strip() for item in options.split(",") if item.strip()]
    else:
        items = list(options)
    unknown = set(items) - _BF16_OPTION_NAMES
    if unknown:
        raise ValueError(f"unknown bf16 VJP options: {sorted(unknown)}")
    return frozenset(items)


def _neumaier_add(total, compensation, term):
    """One Neumaier compensated-addition step, elementwise."""
    updated = total + term
    compensation = compensation + torch.where(
        total.abs() >= term.abs(),
        (total - updated) + term,
        (term - updated) + total,
    )
    return updated, compensation


def _compensated_bf16_mm(a, b, chunk=8):
    """BF16-operand product with chunked FP32 Neumaier accumulation.

    This is an opt-in diagnostic/accuracy path.  It is intentionally not the
    default because the explicit inner-dimension loop is slower than the
    backend BF16 GEMM on the admission workload.
    """
    total = torch.zeros((a.shape[0], b.shape[1]), dtype=torch.float32, device=a.device)
    compensation = torch.zeros_like(total)
    for first in range(0, a.shape[1], chunk):
        last = min(first + chunk, a.shape[1])
        term = torch.mm(a[:, first:last].float(), b[first:last, :].float())
        total, compensation = _neumaier_add(total, compensation, term)
    return total + compensation


def _split_bf16(x):
    """Represent *x* as two BF16 terms, hi + lo."""
    hi = x.bfloat16()
    lo = (x - hi.float()).bfloat16()
    return hi, lo


def _split_bf16_mm(a, b, compensated=False):
    """Two-BF16-GEMM product for ``a @ b`` with split operands.

    The omitted lo*lo term is second order in the BF16 residual.  The second
    GEMM packs both cross terms as ``[a_hi, a_lo] @ [b_lo; b_hi]``.
    """
    a_hi, a_lo = _split_bf16(a)
    b_hi, b_lo = _split_bf16(b)
    main = torch.mm(a_hi, b_hi)
    cross = torch.mm(torch.cat((a_hi, a_lo), dim=1), torch.cat((b_lo, b_hi), dim=0))
    if compensated:
        total, compensation = _neumaier_add(
            main.float(), torch.zeros_like(main, dtype=torch.float32), cross.float()
        )
        return total + compensation
    return main.float() + cross.float()


class _MixedMMCpuBf16(torch.autograd.Function):
    """CPU bf16 VJP with opt-in accuracy repairs; default is the legacy path.

    The forward is always the original FP64 GEMM.  Options are read from the
    ``TENSORPHYSICS_BF16_VJP_OPTIONS`` environment variable when omitted, so
    the frozen admission workload can select a candidate without modification.
    """

    @staticmethod
    def forward(ctx, a, x, options):
        ctx.save_for_backward(a)
        ctx.bf16_options = options
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.mm(a, x)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        options = ctx.bf16_options
        with torch.autocast(device_type=g.device.type, enabled=False):
            if "split_bf16" in options:
                if "fp32_accum" in options:
                    # Accuracy control: the same two-term decomposition with
                    # FP32 GEMMs, without first executing the BF16 GEMMs.
                    a_hi, a_lo = _split_bf16(a.T)
                    g_hi, g_lo = _split_bf16(g)
                    main = torch.mm(a_hi.float(), g_hi.float())
                    cross = torch.mm(
                        torch.cat((a_hi.float(), a_lo.float()), dim=1),
                        torch.cat((g_lo.float(), g_hi.float()), dim=0),
                    )
                    dx = main + cross
                else:
                    dx = _split_bf16_mm(a.T, g, compensated="compensated" in options)
            elif "compensated" in options:
                dx = _compensated_bf16_mm(a.T.bfloat16(), g.bfloat16())
            elif "fp32_accum" in options:
                dx = torch.mm(a.T.bfloat16().float(), g.bfloat16().float())
            else:
                dx = torch.mm(a.T.bfloat16(), g.bfloat16())
        if "fp32_state" in options:
            return None, dx.float(), None
        return None, dx.double(), None


def mixed_mm_bf16_cpu(a, x, options=None):
    """CPU bf16 VJP fallback for the admission-gate workload (AG-03).

    Same contract as ``mixed_mm(..., "bfloat16")`` on CUDA (FP64 forward, bf16
    backward) but runs on CPU via ``torch.mm`` with bf16 operands; the result is
    promoted to FP64.  The CUDA ``out_dtype=float32`` accumulation is not
    available on CPU in this torch release, so the default accumulation follows
    the CPU bf16 matmul path.

    Opt-in repairs are comma-separated in ``options`` or in the
    ``TENSORPHYSICS_BF16_VJP_OPTIONS`` environment variable:

    * ``fp32_accum``: round operands to BF16, then accumulate with FP32 GEMM;
    * ``split_bf16``: two-term BF16 operands and two packed BF16 GEMMs;
    * ``compensated``: Neumaier compensation for the inner/cross-term reduction;
    * ``fp32_state``: return FP32 at the mixed-GEMM backward boundary.
    """
    if a.ndim != 2 or x.ndim != 2 or a.shape[1] != x.shape[0]:
        raise ValueError("incompatible matrix shapes")
    if a.layout != torch.strided or x.layout != torch.strided:
        raise ValueError("dense strided matrices required")
    if a.dtype != torch.float64 or x.dtype != torch.float64 or a.device != x.device:
        raise ValueError("same-device FP64 matrices required")
    if a.requires_grad:
        raise ValueError("mixed VJP requires constant left matrix")
    if x.device.type != "cpu":
        raise RuntimeError(
            "mixed_mm_bf16_cpu is a CPU-only fallback; "
            "use mixed_mm(..., 'bfloat16') on CUDA"
        )
    return _MixedMMCpuBf16.apply(a, x, _parse_bf16_options(options))
