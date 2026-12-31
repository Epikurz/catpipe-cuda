"""DeepMD DPA3 Torch checkpoints, with optional fused inference SiLUT."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import torch

from .dynamic_batch import DynamicBatch
from .engine import Engine
from .native import _compile
from .tensors import TensorPrediction


@lru_cache(None)
def _kernel(capability):
    compiler = shutil.which("nvcc")
    if not compiler:
        raise RuntimeError("DPA3 fused SiLUT needs nvcc. Use fused=False for the reference path.")
    lib = _compile("dpa3_silut.cu", ["-Xcompiler=-fPIC", "-arch=sm_%d%d" % capability], compiler)
    fn = lib.dpa3_silut
    fn.argtypes = [ct.c_void_p]*3 + [ct.c_int64] + [ct.c_float]*3 + [ct.c_void_p]
    fn.restype = ct.c_int
    return fn


class _Activate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, threshold, slope, offset):
        x = x.contiguous()
        out = torch.empty_like(x)
        derivative = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        with torch.cuda.device(x.device):
            fn = _kernel(torch.cuda.get_device_capability(x.device))
            rc = fn(x.data_ptr(), out.data_ptr(), derivative.data_ptr() if derivative is not None else None,
                    x.numel(), threshold, slope, offset, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"CUDA SiLUT launch failed with status {rc}")
        ctx.save_for_backward(derivative)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        return grad * ctx.saved_tensors[0], None, None, None


class FusedSiLUT(torch.nn.Module):
    def __init__(self, reference):
        super().__init__()
        self.reference = reference
        self.params = (reference.threshold, reference.slope,
                       reference.const if hasattr(reference, "const") else reference.const_val)

    def forward(self, x):
        if not x.is_cuda or x.dtype != torch.float32:
            return self.reference(x)
        return _Activate.apply(x, *self.params)


def fuse(model):
    from deepmd.pt.utils.utils import SiLUT, SiLUTScript
    count = 0
    for parent in list(model.modules()):
        for key, child in list(parent.named_children()):
            if isinstance(child, (SiLUT, SiLUTScript)):
                setattr(parent, key, FusedSiLUT(child))
                count += 1
    return count


class DPA3Engine(DynamicBatch):
    backend = "dpa3"
    dispersion = None
    native_search = solver_fp32 = True
    optimize = Engine.optimize
    optimize_catpipe = Engine.optimize_catpipe

    def __init__(self, model, *, device="cuda:0", batch_size="auto", d3=False,
                 head="FT2DP", fused=True, implementation="native", skin=None, d3_backend="auto", d3_damping="zero", d3_xc="pbe"):
        from ase.data import atomic_numbers
        if torch.device(device).type != "cuda" or d3:
            raise ValueError('DPA3 requires CUDA and dispersion="none"')
        self.device = self.solver_device = torch.device(device)
        if self.device.index is None:
            self.device = self.solver_device = torch.device("cuda", torch.cuda.current_device())
        self.batch_size = 2 if batch_size == "auto" else batch_size
        if type(self.batch_size) != int or self.batch_size < 1:
            raise ValueError("Expected a positive batch size")
        self.model_path = Path(model).resolve()
        self.head = head
        with torch.cuda.device(self.device):
            if implementation == "native":
                from .dpa3_native import FT2DP
                self.model = FT2DP(self.model_path, head, fused).to(self.device).eval()
                symbols = self.model.symbols
                self.fused_layers = self.model.cfg["nlayers"] + 4 if fused else 0
            elif implementation == "deepmd":
                from deepmd.pt.infer.inference import Tester
                tester = Tester(str(self.model_path), head=head)
                if tester.model_params["descriptor"]["type"] != "dpa3":
                    raise ValueError("Expected DPA3 descriptor")
                self.model = tester.model.to(self.device).requires_grad_(False).eval()
                symbols = self.model.get_type_map()
                self.fused_layers = fuse(self.model) if fused else 0
            else:
                raise ValueError("Expected native or deepmd implementation")
        self.implementation = implementation
        self.types = {atomic_numbers[s]: i for i, s in enumerate(symbols)
                      if s in atomic_numbers and atomic_numbers[s] > 0}
        self.last_optimization = []

    def clear_solver_cache(self):
        pass

    def _layout(self, numbers, cells, counts, pbc):
        z = torch.as_tensor(numbers).cpu().numpy().copy()
        c = torch.as_tensor(cells).cpu().double().numpy().copy()
        flags = np.broadcast_to(torch.as_tensor(pbc).cpu().numpy(), (len(counts),3)).copy()
        if (not len(counts) or any(type(i)!=int or i<1 for i in counts)
                or z.shape!=(sum(counts),) or z.dtype.kind not in "iu" or not set(z)<=self.types.keys()):
            raise ValueError("Invalid DPA3 atomic numbers or counts")
        if c.shape!=(len(counts),3,3) or not np.isfinite(c).all():
            raise ValueError("Invalid DPA3 cells")
        if (flags.any(1)!=flags.all(1)).any():
            raise ValueError("DPA3 requires fully periodic or fully isolated structures")
        if (np.linalg.det(c[flags.all(1)])<=1e-9).any():
            raise ValueError("Expected right-handed periodic cells")
        offsets = np.r_[0,np.cumsum(counts)]
        groups = []
        start = 0
        while start<len(counts):
            stop = start+1
            while (stop<min(len(counts),start+self.batch_size) and counts[stop]==counts[start]
                   and flags[start,0]==flags[stop,0]):
                stop += 1
            span = slice(offsets[start],offsets[stop])
            types = torch.tensor([self.types[i] for i in z[span]],device=self.device).reshape(stop-start,-1)
            box = (torch.tensor(c[start:stop],device=self.device).reshape(-1,9)
                   if flags[start,0] else None)
            groups.append((span,types,box))
            start = stop
        return SimpleNamespace(engine=self,numbers=z,cells=c,pbc=flags,counts=np.array(counts),
                               groups=groups,rebuilds=0)

    @torch.enable_grad()
    def _predict(self, layout, pos):
        energies,forces = [],[]
        for span,types,box in layout.groups:
            x = pos[span].detach().reshape(*types.shape,3).double().clone()
            result = self.model(coord=x, atype=types, box=box)
            energies.append(result["energy"].detach().flatten().double())
            forces.append(result["force"].detach().reshape(-1,3).float())
            del result
        layout.rebuilds += 1
        return TensorPrediction(torch.cat(energies),torch.cat(forces),None)
