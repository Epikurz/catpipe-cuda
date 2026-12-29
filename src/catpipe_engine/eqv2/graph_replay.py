"""Bounded, single-stream CUDA graph for the frozen V2 direct-force network."""
import os
from .dense_pbc import dense_graph
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
import torch
from e3nn import o3
from fairchem.core.models.equiformer_v2.wigner import _Jd, _z_rot_mat


def _rotate(rot, mat, basis):
    # Use the exact FAIR-Chem real basis on device, avoiding per-step
    # host copies of J and the unit vector. Build one diagonal block per degree.
    alpha,beta = o3.xyz_to_angles(mat[:,:,1].contiguous())
    r = o3.angles_to_matrix(alpha,beta,torch.zeros_like(alpha)).transpose(1,2) @ mat
    gamma = torch.atan2(r[:,0,2],r[:,0,0])
    size = len(basis)**2
    w = mat.new_zeros((len(mat),size,size))
    for l,j in enumerate(basis):
        sl = slice(l*l,(l+1)**2)
        w[:,sl,sl] = (_z_rot_mat(alpha,l) @ j @ _z_rot_mat(beta,l) @ j
                      @ _z_rot_mat(gamma,l))
    rot.wigner = w
    rot.wigner_inv = w.transpose(1,2).contiguous()



@contextmanager
def _inputs(model, graph, mat, basis):
    # FAIR-Chem expands edge_distance in place during forward. Return a
    # fresh container per call, sharing just the fixed-address tensors.
    rot = model.SO3_rotation[0]
    changes = [(model,'generate_graph',lambda *a,**kw: replace(graph)),
               (model,'_init_edge_rot_mat',lambda *a,**kw: mat),
               (rot,'set_wigner',lambda x: _rotate(rot,x,basis))]
    saved = [(obj,key,obj.__dict__.get(key)) for obj,key,_ in changes]
    try:
        for obj,key,fn in changes:
            setattr(obj,key,fn)
        yield
    finally:
        for obj,key,old in reversed(saved):
            if old is None:
                delattr(obj,key)
            else:
                setattr(obj,key,old)


class Replay:
    """Use with a frozen packed model. Retains only one shape."""
    def __init__(self, model):
        self.model = model
        self.dense = os.environ.get("EQV2_DENSE","1")=="1"
        self.basis = [x.to(next(model.parameters())) for x in _Jd[:model.lmax_list[0]+1]]
        self.key = None
        self.plan = None
        self.hits = self.captures = 0
        self.pending = None

    def clear(self):
        self.key = self.plan = self.pending = None

    def _capture(self, data, graph, mat):
        stream = torch.cuda.Stream(device=data.pos.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # Never copy replay inputs into a caller-owned batch.
            graph = replace(graph, atomic_numbers_full=graph.atomic_numbers_full.clone(),
                            batch_full=graph.batch_full.clone())
            buffers = (graph.edge_index, graph.edge_distance,
                       graph.atomic_numbers_full, graph.batch_full,
                       mat)
            fixed = SimpleNamespace(natoms=data.natoms, pos=data.pos,
                atomic_numbers=graph.atomic_numbers_full, batch=graph.batch_full)
            with _inputs(self.model,graph,mat,self.basis):
                self.model(fixed)
                capture = torch.cuda.CUDAGraph()
                with torch.cuda.graph(capture,stream=stream):
                    out = self.model(fixed)
        torch.cuda.current_stream().wait_stream(stream)
        self.captures += 1
        return capture, buffers, out

    def __call__(self, data):
        model = self.model
        if (model.training or not torch.is_inference_mode_enabled()
            or torch.is_autocast_enabled() or not data.pos.is_cuda):
            return model(data)
        with torch.cuda.device(data.pos.device):
            graph = dense_graph(model,data) if self.dense else None
            if graph is None:
                graph = model.generate_graph(data,
                    enforce_max_neighbors_strictly=model.enforce_max_neighbors_strictly)
            mat = model._init_edge_rot_mat(data,graph.edge_index,graph.edge_distance_vec)
            live = (graph.edge_index,graph.edge_distance,graph.atomic_numbers_full,
                    graph.batch_full,mat)
            key = (torch.cuda.current_stream().cuda_stream, data.pos.device,
                   len(data.natoms), tuple((x.shape,x.dtype,x.stride()) for x in live))
            if key != self.key:
                # One-off sizes are common during the tail of a relaxation.
                if key != self.pending:
                    self.pending = key
                    with _inputs(model,graph,mat,self.basis):
                        return model(data)
                self.key = self.plan = None
                self.plan = self._capture(data,graph,mat)
                self.key = key
            else:
                self.hits += 1
            self.pending = None
            capture,buffers,out = self.plan
            for dest,src in zip(buffers,live):
                if dest is not src:
                    dest.copy_(src)
            capture.replay()
            return {k:v.clone() for k,v in out.items()}
