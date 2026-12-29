"""Frozen FAIR-Chem V1 EquiformerV2 for CC fixed-cell CUDA workflows."""
import logging
import os
import subprocess
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from ..engine import BatchedCalculator, Engine, Prediction
from ..tensors import TensorBatch, TensorPrediction


class EqV2Engine(BatchedCalculator):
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

    def prepare_tensors(self,numbers,positions,cells,counts,pbc=True):
        layout = self._layout(numbers,cells,counts,pbc)
        pos = torch.as_tensor(positions,dtype=torch.float32,device=self.device).detach().clone().contiguous()
        if pos.shape!=(len(layout.numbers),3) or not torch.isfinite(pos).all():
            raise ValueError('Expected finite coordinates')
        return TensorBatch(layout,pos)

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

    def calculate_tensors(self,batch,positions=None):
        pos = batch.positions if positions is None else positions
        if batch._layout.engine is not self or pos.shape!=batch.positions.shape or pos.device!=batch.positions.device:
            raise ValueError('Incompatible eqv2 batch')
        return self._predict(batch._layout,pos)

    def calculate(self,structure):
        return self.calculate_batch([structure])[0]

    def calculate_batch(self,structures,batch_size=None):
        size = self.batch_size if batch_size in (None,'auto') else batch_size
        if type(size)!=int or size<1:
            raise ValueError('Invalid batch size')
        result = []
        it = iter(structures)
        while frames:=list(islice(it,size)):
            batch = self.prepare_batch(frames)
            out = self.calculate_tensors(batch)
            if not torch.isfinite(out.energy).all() or not torch.isfinite(out.forces).all():
                raise FloatingPointError('Nonfinite eqv2 output')
            result.extend(Prediction(e,f,None) for e,f in zip(out.energy.tolist(),
                          np.split(out.forces.cpu().numpy(),np.cumsum(batch.counts)[:-1])))
        return result

    def queue_predictor(self,batch,ids,coords,refill,with_stress):
        # The CUDA queue uses fixed-size slots. LBFGS refills as each task finishes.
        pool = batch._layout
        n = batch.counts[0]
        if min(batch.counts)!=max(batch.counts) or coords.shape!=(len(ids)*n,3):
            raise ValueError('eqv2 queue requires equal-sized frames')
        selected = layout = None
        def predict():
            nonlocal selected,layout
            if selected is None or ((refill or with_stress) and len(ids)<len(batch.counts)):
                indices = [max(0,i) for i in ids.tolist()]
                if indices!=selected:
                    selected = indices
                    z = pool.numbers.reshape(-1,n)[indices].flatten()
                    layout = self._layout(z,pool.cells[indices],[n]*len(ids),pool.pbc[indices])
            out = self._predict(layout,coords)
            values = out.energy,out.forces
            return (*values,None) if with_stress else values
        predict.inputs = ()
        return predict
