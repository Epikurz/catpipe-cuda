"""Frozen FAIR-Chem V1 EquiformerV2 for CC fixed-cell CUDA workflows."""
import logging
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from ..engine import Engine
from ..dynamic_batch import DynamicBatch
from ..tensors import TensorPrediction


class EqV2Engine(DynamicBatch):
    backend = 'eqv2'
    dispersion = None
    native_search = solver_fp32 = True
    optimize = Engine.optimize
    optimize_catpipe = Engine.optimize_catpipe

    def __init__(self, model, *, device='cuda:0', batch_size=4, d3=False,
                 d3_backend='auto', d3_damping='zero', d3_xc='pbe', skin=None, eqv2_mode=None):
        self.device = self.solver_device = torch.device(device)
        if self.device.type!='cuda' or d3:
            raise ValueError('eqv2 requires CUDA and dispersion="none"')
        self.batch_size = 4 if batch_size=='auto' else batch_size
        if type(self.batch_size)!=int or self.batch_size<1:
            raise ValueError('Expected a positive batch size')
        self.model_path = Path(model).resolve()
        from .checkpoint import unpack, packed_layout
        mode = os.environ.get('EQV2_MODE', 'auto') if eqv2_mode is None else eqv2_mode
        if mode not in ('auto', 'reference', 'packed'):
            raise ValueError("EQV2_MODE must be auto, packed or reference")
        attrs, weights, self.scale = unpack(torch.load(
            self.model_path, map_location='cpu', weights_only=True))
        from .bootstrap import EquiformerV2
        net = EquiformerV2(**attrs)
        net.load_state_dict(weights, strict=True)
        del weights
        self.model = net.requires_grad_(False).eval().to(self.device)
        self.architecture = (net.num_layers, tuple(net.lmax_list), tuple(net.mmax_list))
        self.fast = self.replay = None
        if mode != 'reference':
            from .fast_attention import PackedAttention
            from .graph_replay import Replay
            try:
                if not packed_layout(net):
                    raise ValueError(f"Unsupported packed architecture {self.architecture}")
                self.fast = PackedAttention(net)
            except (ValueError, OSError, subprocess.CalledProcessError) as exc:
                if mode == 'packed':
                    raise
                logging.getLogger(__name__).warning(
                    "EqV2 using FAIR-Chem CUDA reference execution: %s", exc)
            else:
                self.replay = Replay(net)
        self.eqv2_mode = 'packed' if self.fast is not None else 'reference'
        self.last_optimization = []

    def clear_solver_cache(self):
        if self.replay is not None:
            self.replay.clear()

    def _layout(self, numbers, cells, counts, pbc):
        if any(type(n)!=int or n<1 for n in counts):
            raise ValueError("Expected positive integer atom counts")
        z = np.asarray(torch.as_tensor(numbers).cpu())
        c = np.asarray(torch.as_tensor(cells).cpu(),dtype=float)
        flags = np.broadcast_to(torch.as_tensor(pbc).cpu().numpy(),(len(counts),3)).copy()
        if (not len(counts) or min(counts)<1 or z.shape!=(sum(counts),) or z.dtype.kind not in 'iu'
                or z.min()<1 or z.max()>=self.model.max_num_elements):
            raise ValueError('Unsupported eqv2 atomic numbers or counts')
        if c.shape!=(len(counts),3,3) or not np.isfinite(c).all() or (abs(np.linalg.det(c))<1e-9).any():
            raise ValueError('Expected nonsingular periodic cells')
        if (flags!=flags[0]).any():
            raise ValueError('eqv2 requires uniform periodic axes within each batch')
        def tensor(x,dtype):
            return torch.tensor(x,dtype=dtype,device=self.device)
        data = SimpleNamespace(atomic_numbers=tensor(z,torch.long),cell=tensor(c,torch.float32),
            natoms=tensor(counts,torch.long),pbc=tensor(flags,torch.bool),
            batch=tensor(np.repeat(np.arange(len(counts)),counts),torch.long))
        parts = []
        if len(counts)>self.batch_size:
            offsets = np.r_[0,np.cumsum(counts)]
            for i in range(0,len(counts),self.batch_size):
                stop = min(i+self.batch_size,len(counts))
                sl = slice(offsets[i],offsets[stop])
                parts.append((sl,self._layout(z[sl],c[i:stop],counts[i:stop],flags[i:stop])))
        return SimpleNamespace(engine=self, parts=parts, counts=np.array(counts), numbers=z.copy(), cells=c.copy(),
                               pbc=flags, data=data, rebuilds=0)

    @torch.inference_mode()
    def _predict(self,layout,pos):
        if layout.parts:
            result = [self._predict(part,pos[sl]) for sl,part in layout.parts]
            layout.rebuilds += len(result)
            return TensorPrediction(torch.cat([r.energy for r in result]),
                                    torch.cat([r.forces for r in result]),None)
        data = layout.data
        data.pos = pos.float()
        out = self.replay(data) if self.replay is not None else self.model(data)
        layout.rebuilds += 1
        (es,em),(fs,fm) = self.scale
        return TensorPrediction((out['energy'].flatten()*es+em).double().contiguous(),
                                (out['forces']*fs+fm).float().contiguous(),None)
