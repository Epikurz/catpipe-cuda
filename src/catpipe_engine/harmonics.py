"""Optional fused real harmonics for compatible LASP SphConv3 exports."""
import ctypes as ct
from functools import lru_cache
import shutil
import warnings

import torch
from torch.autograd.function import once_differentiable

from .native import _compile, check

ORDERS = (1, 2, 4, 6)


@lru_cache(None)
def _library(capability):
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("CUDA harmonics requires nvcc on PATH")
    major, minor = capability
    lib = _compile("harmonics.cu", ["-Xcompiler=-fPIC", f"-arch=sm_{major}{minor}"], nvcc)
    lib.harmonics.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p]*6
    lib.harmonics.restype = ct.c_int
    return lib


def _launch(x, channels, grad=None):
    with torch.cuda.device(x.device):
        lib = _library(torch.cuda.get_device_capability(x.device))
        check(lib.harmonics(torch.cuda.current_stream(x.device).cuda_stream, len(x),
                            x.data_ptr(), *(t.data_ptr() for t in channels),
                            grad.data_ptr() if grad is not None else None))


class _Harmonics(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if not x.is_cuda or x.dtype != torch.float32 or x.ndim != 2 or x.shape[1] != 3:
            raise ValueError("Expected CUDA float32 vectors [E, 3]")
        if len(x) >= 2**31:
            raise ValueError("Too many edge vectors")
        x = x.contiguous()
        ctx.save_for_backward(x)
        outputs = tuple(x.new_empty(len(x), 2*l+1) for l in ORDERS)
        _launch(x, outputs)
        return outputs

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        x, = ctx.saved_tensors
        result = torch.empty_like(x)
        _launch(x, tuple(g.contiguous() for g in grads), result)
        return result


def fused(x):
    return dict(zip(ORDERS, _Harmonics.apply(x)))


def reference(model, vectors):
    orders = {order for layer in model.sph_layers.children() for order in layer.sph[:2]}
    return {int(key): fn(vectors) for key, fn in model.sph_function.named_children()
            if int(key) in orders}


def _compatible(model):
    orders = {order for layer in model.sph_layers.children() for order in layer.sph[:2]}
    if orders != set(ORDERS):
        return False
    for l in ORDERS:
        fn = getattr(model.sph_function, str(l), None)
        if (getattr(fn, 'original_name', None) != 'SphericalHarmonics'
                or getattr(fn, 'normalize', None) is not True
                or getattr(fn, 'normalization', None) != 'integral'
                or getattr(fn, '_ls_list', None) != [l]):
            return False
    return True


def select_backend(model, requested):
    if requested not in ('auto', 'torch', 'cuda'):
        raise ValueError("harmonics must be auto, torch or cuda")
    if requested == 'torch':
        return 'torch'
    weight = model.z_emb.weight
    if not weight.is_cuda or weight.dtype != torch.float32 or not _compatible(model):
        if requested == 'cuda':
            raise ValueError("CUDA harmonics requires CUDA FP32 normalized integral e3nn orders 1,2,4,6")
        return 'torch'
    try:
        _library(torch.cuda.get_device_capability(weight.device))
    except (RuntimeError, OSError) as exc:
        if requested == 'cuda':
            raise
        warnings.warn(f"Falling back to PTH harmonics: {exc}", RuntimeWarning)
        return 'torch'
    return 'cuda'
