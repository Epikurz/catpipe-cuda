"""Vectorized SphConv3 contractions adapted from hpnn-ase/graph.py."""
import torch

from .message import aggregate
from .radial import expansion, _Weight, _Spline, spline_table
from .harmonics import fused, reference


def _sum_edges(values, dst, size):
    out = values.new_zeros((size, *values.shape[1:]))
    return out.index_add_(0, dst, values)


def evaluate(model, z, frame, edges, vectors, volumes, backend="torch", radial_backend="torch",
             table=None, message="torch", *, with_stress=True):
    src = edges.flatten()
    k = edges.shape[1]
    vectors = vectors.reshape(-1, 3)
    n = z.size(0)
    batch = volumes.size(0)
    # -1 tags graph padding. Give padded edges a finite direction.
    valid = src >= 0
    src = src.clamp_min(0)
    vectors = torch.where(valid[:, None], vectors, model.cutoff).requires_grad_()
    if radial_backend == "spline":
        radial = _Spline.apply(vectors, valid, table, model.cutoff_factor.cutoff, model.pair_dim).unbind(0)
    else:
        features, factor = expansion(model, vectors, valid, radial_backend)
        radial = (_Weight.apply(features, factor, model.pair_dim).unbind(0) if radial_backend == "cuda"
                  else features.split(model.pair_dim, dim=-1))
    values = fused(vectors) if backend == "cuda" else reference(model, vectors)
    if message == "torch":
        harmonics = {order: value.reshape(n, k, -1).transpose(1, 2)
                     for order, value in values.items()}
    indices = (z - 1).clamp_min(0)
    x = model.z_emb(indices)
    # Same contractions as utils/model_block.py, with explicit output sizes
    # to avoid scatter's device-to-host sync when inferring the node count.
    for layer, rbf in zip(model.sph_layers.children(), radial):
        down = layer.x_down(x)
        high, low = layer.sph[:2]
        if message == "cuda":
            if radial_backend == "torch":
                rbf = rbf * factor
            scalar, first, higher = aggregate(down, rbf, edges, values[low], values[high])
        else:
            pair = down[src] * rbf
            if radial_backend == "torch":
                pair = pair * factor
            pair = pair.reshape(n, k, -1)
            scalar = pair.sum(dim=1)
            first = torch.bmm(harmonics[low], pair)
            higher = torch.bmm(harmonics[high], pair)
        parts = [layer.x_up0(down * scalar)]
        for angular, linear in ((first, layer.x_up1), (higher, layer.x_uph)):
            parts.append(linear(down[:, None] * angular).square().sum(dim=1))
        x = layer.node_layer(torch.cat(parts, dim=-1)) + x
    atomic = model.energy_layer(x) + model.E_emb(indices)
    atomic = atomic.flatten() * (z != 0)
    grad, = torch.autograd.grad(atomic.sum(), vectors)
    energy = _sum_edges(atomic.detach().double(), frame, batch)
    forces = grad.reshape(n, k, 3).sum(1) - _sum_edges(grad, src, n)
    if not with_stress:
        return energy, forces, None
    # Sum edge virials by destination atom, then by frame.
    virial = torch.bmm(vectors.detach().view(n, k, 3).transpose(1, 2), grad.reshape(n, k, 3))
    stress = _sum_edges(virial, frame, batch) / volumes[:, None, None]
    return energy, forces, stress


class Runner:
    """Keep one capture per engine. Recapture only on capacity growth."""

    def __init__(self, model, capture, harmonics="torch", radial="torch", message="torch"):
        self.message = message
        self.radial = radial
        self.table = spline_table(model) if radial == "spline" else None
        self.harmonics = harmonics
        self.model = model
        self.capture = capture
        self.graph = None

    def __call__(self, z, frame, edges, vectors, volumes):
        if not self.capture:
            return evaluate(self.model, z, frame, edges, vectors, volumes, self.harmonics, self.radial, self.table, self.message)
        n, m, b = len(z), edges.size(1), len(volumes)
        if self.graph is None or n > self.n or m > self.m or b > self.b:
            self.graph = self.output = None
            self.n = max(getattr(self, "n", 0), (n + 8*b + 7) // 8 * 8)
            self.m = max(getattr(self, "m", 0), (m + 15) // 16 * 16)
            self.b = max(getattr(self, "b", 0), b)
            self.z = z.new_empty(self.n)
            self.frame = frame.new_empty(self.n)
            self.edges = edges.new_empty((self.n, self.m))
            self.vectors = vectors.new_empty((self.n, self.m, 3))
            self.volumes = volumes.new_empty(self.b)
        self.z.zero_()[:n].copy_(z)
        self.frame.zero_()[:n].copy_(frame)
        self.edges.fill_(-1)[:n, :m].copy_(edges)
        self.vectors[:n, :m].copy_(vectors)
        self.volumes.fill_(1)[:b].copy_(volumes)
        if self.graph is None:
            args = (self.model, self.z, self.frame, self.edges, self.vectors, self.volumes, self.harmonics, self.radial, self.table, self.message)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.jit.optimized_execution(False):
                for _ in range(3):
                    evaluate(*args)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    self.output = evaluate(*args)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = graph
        self.graph.replay()
        energy, forces, stress = self.output
        return energy[:b], forces[:n], stress[:b]
