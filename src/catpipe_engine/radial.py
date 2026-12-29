"""Fuse edge norm, Gaussian expansion and cosine cutoff for LASP inference."""
import ctypes as ct
from functools import lru_cache
import math
import shutil
import warnings

import torch
from torch.autograd.function import once_differentiable

from .native import _compile, check


@lru_cache(None)
def _library(capability):
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("CUDA radial basis requires nvcc on PATH")
    major, minor = capability
    lib = _compile("radial.cu", ["-Xcompiler=-fPIC", f"-arch=sm_{major}{minor}"], nvcc)
    lib.radial.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_float, ct.c_float] + [ct.c_void_p]*8
    lib.radial.restype = ct.c_int
    lib.weight.argtypes = [ct.c_void_p] + [ct.c_int]*3 + [ct.c_void_p]*5
    lib.weight.restype = ct.c_int
    lib.spline.argtypes = [ct.c_void_p] + [ct.c_int]*4 + [ct.c_float] + [ct.c_void_p]*5
    lib.spline.restype = ct.c_int
    return lib


def _launch(x, mask, offset, coeff, cutoff, basis, factor=None, dbasis=None, dfactor=None, grad=None):
    with torch.cuda.device(x.device):
        lib = _library(torch.cuda.get_device_capability(x.device))
        arrays = (x, mask, offset, basis, factor, dbasis, dfactor, grad)
        check(lib.radial(torch.cuda.current_stream(x.device).cuda_stream, len(x), len(offset),
                         coeff, cutoff, *(t.data_ptr() if t is not None else None for t in arrays)))


class _Basis(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask, offset, coeff, cutoff):
        if (not x.is_cuda or x.dtype != torch.float32 or x.ndim != 2 or x.shape[1] != 3
                or mask.device != x.device or mask.dtype != torch.bool or mask.shape != (len(x),)
                or offset.device != x.device or offset.dtype != x.dtype or offset.ndim != 1
                or not 0 < len(offset) <= 4096 or len(x) >= 2**31 or offset.requires_grad):
            raise ValueError("Expected CUDA FP32 edge vectors, bool edge mask and frozen FP32 offsets")
        x, mask, offset = x.contiguous(), mask.contiguous(), offset.contiguous()
        basis = x.new_empty(len(x), len(offset))
        factor = x.new_empty(len(x), 1)
        _launch(x, mask, offset, coeff, cutoff, basis, factor)
        ctx.save_for_backward(x, mask, offset, basis)
        ctx.coeff, ctx.cutoff = coeff, cutoff
        return basis, factor

    @staticmethod
    @once_differentiable
    def backward(ctx, dbasis, dfactor):
        x, mask, offset, basis = ctx.saved_tensors
        grad = torch.empty_like(x)
        _launch(x, mask, offset, ctx.coeff, ctx.cutoff, basis,
                dbasis=dbasis.contiguous(), dfactor=dfactor.contiguous(), grad=grad)
        return grad, None, None, None, None


def expansion(model, vectors, valid, backend):
    rbf = model.rbf_function
    if backend == "cuda":
        basis, factor = _Basis.apply(vectors, valid, rbf.offset, rbf.coeff,
                                     model.cutoff_factor.cutoff)
        return rbf.radical_layers(basis), factor
    dist = vectors.norm(dim=-1, keepdim=True)
    return rbf(dist), model.cutoff_factor(dist) * valid[:, None]


def _compatible(model):
    rbf = getattr(model, "rbf_function", None)
    cutoff = getattr(model, "cutoff_factor", None)
    if (getattr(rbf, "original_name", None) != "Guass_Basis"
            or getattr(cutoff, "original_name", None) != "CosineCutoff"
            or not hasattr(rbf, "radical_layers") or not hasattr(rbf, "offset")
            or not isinstance(getattr(rbf, "coeff", None), float)
            or not isinstance(getattr(cutoff, "cutoff", None), float)
            or not math.isfinite(rbf.coeff) or not 0 < cutoff.cutoff < math.inf):
        return False
    offset = rbf.offset
    if (offset.device != model.z_emb.weight.device or offset.dtype != torch.float32
            or offset.ndim != 1 or not 0 < len(offset) <= 4096 or offset.requires_grad):
        return False
    # Reject variants with additional operations even if their export names match.
    def ops(module):
        if not hasattr(module, "graph"):
            return []
        return [(n.kind()[6:], tuple(v.toIValue() for v in n.inputs()))
                for n in module.graph.nodes() if n.kind().startswith("aten::")]

    # Include constants: a fourth power or a different trigonometric period
    # can otherwise match the same sequence of operator names.
    pair = (None, None)
    return (ops(rbf) == [("view", pair), ("view", pair), ("sub", (None, None, 1)),
                         ("pow", (None, 2)), ("mul", pair), ("exp", (None,))]
            and ops(cutoff) == [("mul", (None, math.pi)), ("div", pair), ("cos", (None,)),
                                ("add", (None, 1., 1)), ("mul", (None, .5)), ("lt", pair),
                                ("to", (None, 6, False, False, None)), ("mul", pair)])


def select_radial(model, requested):
    if requested not in ("auto", "torch", "cuda", "spline"):
        raise ValueError("radial must be auto, torch, cuda or spline")
    if requested == "torch":
        return "torch"
    weight = model.z_emb.weight
    if not weight.is_cuda or weight.dtype != torch.float32 or not _compatible(model):
        if requested != "auto":
            raise ValueError("CUDA radial requires a CUDA FP32 Guass_Basis and CosineCutoff export")
        return "torch"
    try:
        _library(torch.cuda.get_device_capability(weight.device))
    except (RuntimeError, OSError) as exc:
        if requested != "auto":
            raise
        warnings.warn(f"Falling back to PTH radial basis: {exc}", RuntimeWarning)
        return "torch"
    return "spline" if requested == "spline" else "cuda"


def _weight(features, factor, packed, df=None, dc=None):
    with torch.cuda.device(features.device):
        lib = _library(torch.cuda.get_device_capability(features.device))
        layers, n, dim = packed.shape
        check(lib.weight(torch.cuda.current_stream(features.device).cuda_stream, n, layers, dim,
                         features.data_ptr(), factor.data_ptr(), packed.data_ptr(),
                         df.data_ptr() if df is not None else None,
                         dc.data_ptr() if dc is not None else None))


class _Weight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, factor, dim):
        n, width = features.shape
        if (features.dtype != torch.float32 or features.device != factor.device
                or factor.dtype != torch.float32 or factor.shape != (n, 1)
                or not features.is_cuda or dim <= 0 or width % dim or width >= 2**30 or n >= 2**31):
            raise ValueError("Expected FP32 radial output [edges, layers*pair_dim] and cutoff [edges,1]")
        features, factor = features.contiguous(), factor.contiguous()
        ctx.save_for_backward(features, factor)
        packed = features.new_empty(width//dim, n, dim)
        _weight(features, factor, packed)
        return packed

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        features, factor = ctx.saved_tensors
        df, dc = torch.empty_like(features), torch.empty_like(factor)
        _weight(features, factor, grad.contiguous(), df, dc)
        return df, dc, None


@torch.no_grad()
def spline_table(model, bins=2048):
    """Build Hermite coefficients once using the frozen PTH network in FP64."""
    rbf = model.rbf_function
    layers = list(rbf.radical_layers.children())
    if [l.original_name for l in layers] != ["Linear", "SiLU", "Linear"]:
        raise ValueError("spline requires a Linear-SiLU-Linear radial network")
    cutoff = model.cutoff_factor.cutoff
    r = torch.linspace(0, cutoff, bins+1, device=rbf.offset.device, dtype=torch.float64)[:, None]
    delta = r - rbf.offset.double()
    basis = torch.exp(rbf.coeff*delta.square())
    dbasis = (2*rbf.coeff)*delta*basis

    def linear(layer, x, dx):
        w = layer.weight.double()
        bias = None if layer.bias is None else layer.bias.double()
        return torch.nn.functional.linear(x, w, bias), torch.nn.functional.linear(dx, w)

    a, da = linear(layers[0], basis, dbasis)
    s = torch.sigmoid(a)
    y, dy = linear(layers[2], a*s, da*s*(1+a*(1-s)))
    angle = r*(math.pi/cutoff)
    f = (1+angle.cos())*.5
    df = -angle.sin()*(math.pi/(2*cutoff))
    value = y*f
    slope = (dy*f+y*df)*(cutoff/bins)
    diff = value[1:]-value[:-1]
    coefficients = torch.stack((value[:-1], slope[:-1], 3*diff-2*slope[:-1]-slope[1:],
                                slope[:-1]+slope[1:]-2*diff), dim=-1)
    return coefficients.float().contiguous()


def _spline(x, mask, table, cutoff, packed, grad=None):
    with torch.cuda.device(x.device):
        lib = _library(torch.cuda.get_device_capability(x.device))
        layers, n, dim = packed.shape
        check(lib.spline(torch.cuda.current_stream(x.device).cuda_stream, n, len(table), layers,
                         dim, cutoff, x.data_ptr(), mask.data_ptr(), table.data_ptr(),
                         packed.data_ptr(), grad.data_ptr() if grad is not None else None))


class _Spline(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask, table, cutoff, dim):
        if (not x.is_cuda or x.dtype != torch.float32 or x.ndim != 2 or x.shape[1] != 3
                or mask.device != x.device or mask.dtype != torch.bool or mask.shape != (len(x),)
                or table.device != x.device or table.dtype != x.dtype or table.ndim != 3
                or table.shape[2] != 4 or not table.is_contiguous() or table.data_ptr() % 16
                or not 0 < len(table) < 2**31 or not 0 < table.shape[1] < 2**30
                or dim <= 0 or table.shape[1] % dim or len(x) >= 2**31 or not cutoff > 0):
            raise ValueError("Invalid radial spline inputs")
        x, mask = x.contiguous(), mask.contiguous()
        packed = x.new_empty(table.shape[1]//dim, len(x), dim)
        _spline(x, mask, table, cutoff, packed)
        ctx.save_for_backward(x, mask, table)
        ctx.cutoff = cutoff
        return packed

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, mask, table = ctx.saved_tensors
        result = torch.empty_like(x)
        _spline(x, mask, table, ctx.cutoff, grad.contiguous(), result)
        return result, None, None, None, None
