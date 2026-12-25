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
