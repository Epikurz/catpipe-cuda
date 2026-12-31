"""Fixed composition, variable coordinates. One Verlet list per prepared batch."""
from dataclasses import dataclass
from itertools import product

import numpy as np
import torch

from .d3 import CUTOFF
from .model import radius_edges


@dataclass
class TensorPrediction:
    energy: torch.Tensor  # [B]
    forces: torch.Tensor  # [sum(N), 3]
    stress: torch.Tensor  # [B, 3, 3]


def _neighbors(pos, images, counts, cutoff):
    # Expanded coordinates are contiguous by frame, then image, then atom.
    sizes = np.array([len(x) for x in images])
    ptr = np.r_[0, counts.cumsum()]
    ext = np.r_[0, (counts * sizes).cumsum()]
    node = np.concatenate([np.tile(np.arange(ptr[i], ptr[i+1]), k)
                           for i, k in enumerate(sizes)])
    shift = np.repeat(np.arange(sum(sizes)), np.repeat(counts, sizes))

    def index(x):
        return torch.as_tensor(x, dtype=torch.long, device=pos.device)

    node = index(node)
    offsets = torch.cat(images)
    expanded = pos[node] + offsets[index(shift)]
    dst, expanded_src = radius_edges(
        expanded, pos, index(ext), index(ptr), cutoff, int(max(counts * sizes)))
    # radius returns consecutive rows per destination.
    n = len(pos)
    starts = torch.searchsorted(dst, torch.arange(n+1, device=pos.device))
    width = int(torch.diff(starts).max())
    slot = starts[:-1, None] + torch.arange(width, device=pos.device)
    valid = slot < starts[1:, None]
    expanded_src = expanded_src[slot.clamp_max(len(dst)-1)]
    central = index(np.arange(n) + np.repeat(ext[:-1] - ptr[:-1], counts))
    valid &= expanded_src != central[:, None]
    edges = node[expanded_src].masked_fill(~valid, -1)
    vectors = expanded[expanded_src] - pos[:, None]
    return edges, vectors


class _Layout:
    """Private snapshots keep user mutations away from native pointer indices."""

    def __init__(self, engine, numbers, cells, counts, pbc):
        self.engine = engine
        weight = engine.model.z_emb.weight
        dev = weight.device
        if not counts or any(type(x) is not int or x <= 0 for x in counts):
            raise ValueError("counts must be a nonempty sequence of positive integers")
        if sum(counts) >= 2**31:
            raise ValueError("Too many atoms")
        self.counts = np.asarray(counts, dtype=np.int64)
        self.ptr = torch.tensor(np.r_[0, self.counts.cumsum()], device=dev)
        self.frame = torch.tensor(np.repeat(np.arange(len(counts)), counts), device=dev)
        z = torch.as_tensor(numbers, device=dev)
        limit = min(len(weight), 94) if engine.dispersion else len(weight)
        if (z.shape != (sum(counts),) or z.dtype not in (torch.int16, torch.int32, torch.int64,
                                                         torch.uint8, torch.int8)
                or not ((z >= 1) & (z <= limit)).all()):
            raise ValueError(f"Expected valid atomic numbers 1–{limit}")
        self.z = z.to(dtype=torch.long, copy=True).contiguous()
        self.cell = torch.as_tensor(cells, device=dev, dtype=weight.dtype).detach().clone().contiguous()
        if self.cell.shape != (len(counts), 3, 3):
            raise ValueError("Expected cells [B,3,3]")
        self.pbc = torch.broadcast_to(torch.as_tensor(pbc, device=dev, dtype=torch.bool),
                                      (len(counts), 3)).clone()
        determinant = torch.linalg.det(self.cell.double())
        if not (torch.isfinite(determinant) & (determinant.abs() > 1e-10)).all():
            raise ValueError("Singular or nonfinite cell")
        if engine.dispersion and (not self.pbc.all() or (determinant < 0).any()):
            raise ValueError("D3 needs full 3D PBC and right-handed cells")
        self.volumes = determinant.abs().to(weight.dtype)
        inv = torch.linalg.inv(self.cell.double())
        norms = inv.norm(dim=1)
        self.bias = (2 * torch.floor(CUTOFF * norms).long() + 3).contiguous()
        if engine.dispersion:
            self.d3_cell = torch.as_tensor(cells, device=dev, dtype=torch.float64).detach().clone().contiguous()
            self.d3_inv = torch.linalg.inv(self.d3_cell).contiguous()
            self.bias = (2 * torch.floor(CUTOFF * self.d3_inv.norm(dim=1)).long() + 3).contiguous()
        self.inv = inv.to(weight.dtype)
        self.radius = float(engine.model.cutoff) + engine.skin
        repeats = (torch.ceil(self.radius * norms).long() * self.pbc).tolist()
        self.images = []
        for cell, repeat in zip(self.cell, repeats):
            axes = [[0, *range(-r, 0), *range(1, r+1)] for r in repeat]
            self.images.append(cell.new_tensor(list(product(*axes))) @ cell)
        self.reference = None
        self.rebuilds = 0

    def wrap(self, pos):
        frac = torch.bmm(pos[:, None], self.inv[self.frame]).squeeze(1)
        shifts = torch.floor(frac) * self.pbc[self.frame]
        return pos - torch.bmm(shifts[:, None], self.cell[self.frame]).squeeze(1)

    def geometry(self, pos, wrapped):
        # Compare unwrapped displacements to the last build, never the last step.
        rebuild = self.reference is None or self.engine.skin == 0
        if not rebuild:
            delta = pos - self.reference
            rebuild = bool((delta.square().sum(1) >= (self.engine.skin / 2)**2).any())
        if rebuild:
            self.edges, self.vectors = _neighbors(wrapped, self.images, self.counts, self.radius)
            self.reference = pos.clone()
            self.rebuilds += 1
            vectors = self.vectors
        else:
            # Keep the original periodic image even across a cell boundary.
            vectors = self.vectors + delta[self.edges] - delta[:, None]
        within = vectors.square().sum(-1) < float(self.engine.model.cutoff)**2
        return self.edges.masked_fill(~within, -1), vectors


class TensorBatch:
    """Update positions in place or supply a new tensor to calculate_tensors."""

    def __init__(self, layout, positions):
        self._layout = layout
        self.positions = positions

    @property
    def neighbor_rebuilds(self):
        return self._layout.rebuilds

    @property
    def counts(self):
        return tuple(self._layout.counts.tolist())
