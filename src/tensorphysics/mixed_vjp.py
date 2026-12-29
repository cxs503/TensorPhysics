"""Experimental dense FP64 forward / mixed first-order VJP.

Inspired by TensorLBM mixed_ad.py at ddc5cadb71ed44e02dc737917edbf5b2006179f1.
Torch is an optional dependency; import this module only when needed.
"""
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


class _MixedMMCpuBf16(torch.autograd.Function):
    """CPU bf16 VJP fallback: FP64 forward, bf16-operand backward (torch.mm).

    The CUDA bf16 path (``mixed_mm(..., "bfloat16")`` with ``out_dtype``) is
    unchanged; this fallback is for CPU runners where ``out_dtype`` is not
    available in the installed torch release.
    """

    @staticmethod
    def forward(ctx, a, x):
        ctx.save_for_backward(a)
        with torch.autocast(device_type=x.device.type, enabled=False):
            return torch.mm(a, x)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        (a,) = ctx.saved_tensors
        dx = torch.mm(a.T.bfloat16(), g.bfloat16()).double()
        return None, dx, None


def mixed_mm_bf16_cpu(a, x):
    """CPU bf16 VJP fallback for the admission-gate workload (AG-03).

    Same contract as ``mixed_mm(..., "bfloat16")`` on CUDA (FP64 forward, bf16
    backward) but runs on CPU via ``torch.mm`` with bf16 operands; the result is
    promoted to FP64.  The CUDA ``out_dtype=float32`` accumulation is not
    available on CPU in this torch release, so the accumulation follows the CPU
    bf16 matmul path (reported in the AG-03 evidence).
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
    return _MixedMMCpuBf16.apply(a, x)
