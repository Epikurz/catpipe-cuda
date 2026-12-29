"""Fused sender gather, radial weighting and angular reduction for SphConv3."""
import ctypes as ct
from functools import lru_cache
import shutil
import warnings

import torch
from torch.autograd.function import once_differentiable

from .native import _compile, check


@lru_cache(None)
def _library(capability):
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("CUDA messages require nvcc on PATH")
    major, minor = capability
    lib = _compile("message.cu", ["-Xcompiler=-fPIC", f"-arch=sm_{major}{minor}"], nvcc)
    lib.message.argtypes = [ct.c_void_p] + [ct.c_int]*3 + [ct.c_void_p]*12
    lib.message.restype = ct.c_int
    return lib


def _launch(inputs, outputs, grads=(None,)*4):
    device = inputs[0].device
    n, k = inputs[2].shape
    with torch.cuda.device(device):
        lib = _library(torch.cuda.get_device_capability(device))
        check(lib.message(torch.cuda.current_stream(device).cuda_stream, n, k, inputs[4].size(1),
                          *(x.data_ptr() if x is not None else None for x in (*inputs, *outputs, *grads))))


class _Aggregate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, down, radial, edges, low, high):
        if edges.ndim != 2 or high.ndim != 2:
            raise ValueError("Expected 2D edges and harmonics")
        n, k = edges.shape
        h = high.size(1)
        if (not down.is_cuda or edges.dtype != torch.int64 or edges.device != down.device
                or not 0 < n < 2**29 or not 0 < n*k < 2**30 or h not in (5, 9, 13)
                or down.shape != (n, 128) or radial.shape != (n*k, 128)
                or low.shape != (n*k, 3) or high.shape != (n*k, h)
                or any(x.device != down.device or x.dtype != torch.float32
                       for x in (down, radial, low, high))):
            raise ValueError("Expected FP32 CUDA SphConv3 inputs with 128 channels and orders 1 and 2/4/6")
        inputs = tuple(x.contiguous() for x in (down, radial, edges, low, high))
        ctx.save_for_backward(*inputs)
        outputs = (down.new_empty(n, 128), down.new_empty(n, 3, 128), down.new_empty(n, h, 128))
        _launch(inputs, outputs)
        return outputs

    @staticmethod
    @once_differentiable
    def backward(ctx, *outputs):
        inputs = ctx.saved_tensors
        down, radial, _, low, high = inputs
        dx = torch.zeros_like(down) if ctx.needs_input_grad[0] else None
        dr, da, db = (torch.empty_like(v) for v in (radial, low, high))
        _launch(inputs, tuple(x.contiguous() for x in outputs), (dx, dr, da, db))
        return dx, dr, None, da, db


aggregate = _Aggregate.apply


def select_message(model, requested):
    if requested not in ("auto", "torch", "cuda"):
        raise ValueError("message must be auto, torch or cuda")
    if requested == "torch":
        return "torch"
    weight = model.z_emb.weight
    if (not weight.is_cuda or weight.dtype != torch.float32 or model.pair_dim != 128
            or not all(tuple(layer.sph[:2]) in ((2, 1), (4, 1), (6, 1))
                       for layer in model.sph_layers.children())):
        if requested == "cuda":
            raise ValueError("CUDA messages require FP32 CUDA, 128 channels and orders (2/4/6, 1)")
        return "torch"
    try:
        _library(torch.cuda.get_device_capability(weight.device))
    except (RuntimeError, OSError) as exc:
        if requested == "cuda":
            raise
        warnings.warn(f"Falling back to PyTorch messages: {exc}", RuntimeWarning)
        return "torch"
    return "cuda"
