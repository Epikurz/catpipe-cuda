"""Per-candidate isolation for the fixed-cell TurboMACE dissociation queue."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import shutil

import numpy as np
import torch

LIMIT = 0.50  # Angstrom. Severe collapse only, not a chemical bond criterion.


@dataclass(frozen=True)
class RejectedFS:
    reason: str
    steps: int
    distance: float | None = None
    converged = False


@lru_cache(None)
def _kernel(capability):
    from .native import _compile
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return None
    major, minor = capability
    fn = _compile("fs_guard.cu", ["-Xcompiler=-fPIC", f"-arch=sm_{major}{minor}"], nvcc).fs_guard
    fn.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p]*6
    fn.restype = ct.c_int
    return fn


class Guard:
    """Keep decisions on device through refill and compaction. Read once per run."""

    def __init__(self, structures):
        self.structures = structures
        self.key = None
        self.records = None

    def prepare(self, indices, device):
        frames = [self.structures[i] for i in indices]
        cells = np.stack([a.cell.array for a in frames])
        pbc = np.stack([a.pbc for a in frames])
        inv = np.linalg.inv(cells) * pbc[:, None, :]
        if (np.linalg.norm(inv, axis=1)*2*LIMIT >= 1).any():
            raise ValueError("FS collapse guard needs periodic face spacings above 1 Å")
        self.cell = torch.as_tensor(cells, device=device, dtype=torch.float32)
        self.inv = torch.as_tensor(inv, device=device, dtype=torch.float32)
        self.ids = torch.tensor(indices, device=device)
        self.counts = list(map(len, frames))
        self.ptr = torch.tensor(np.r_[0, np.cumsum(self.counts)], device=device)
        self.fn = _kernel(torch.cuda.get_device_capability(device)) if device.type == 'cuda' else None
        if self.records is None:
            self.records = torch.zeros((len(self.structures), 2), device=device)
        self.key = indices

    def distances2(self, x, system):
        if self.fn is not None:
            from .native import check
            out = x.new_full((len(self.counts),), float("inf"))
            tensors = (x, system, self.ptr, self.cell, self.inv, out)
            with torch.cuda.device(x.device):
                check(self.fn(torch.cuda.current_stream(x.device).cuda_stream, len(x),
                              *(t.data_ptr() for t in tensors)))
            return out
        minima = []
        for i, pos in enumerate(x.split(self.counts)):
            d = pos[:, None] - pos[None, :]
            d = d - torch.round(d @ self.inv[i]) @ self.cell[i]
            minima.append(d.square().sum(-1).fill_diagonal_(float("inf")).amin())
        return torch.stack(minima)

    def check(self, indices, batch, positions, out):
        if self.key != indices:
            self.prepare(indices, positions.device)
        x = positions.float().contiguous()
        system = batch.system.long().contiguous()
        d2 = self.distances2(x, system)
        bad = ~(torch.isfinite(x) & torch.isfinite(out["forces"])).all(-1)
        invalid = (~torch.isfinite(out["energy"])).float().scatter_reduce(
            0, system, bad.float(), "amax", include_self=True).bool()
        collapse = d2 < LIMIT**2
        reject = (invalid | collapse) & ~batch.done
        old = self.records.index_select(0, self.ids)
        data = torch.stack((invalid.float()+1, d2), dim=1)
        self.records.index_copy_(0, self.ids, torch.where(reject[:, None], data, old))
        # Same per-slot termination flags as TurboMACE 0.1.1's _advance_once.
        batch.failed = batch.failed | reject
        batch.done = batch.done | reject

    def failures(self):
        if self.records is None:
            return {}
        return {i: ("nonfinite" if code == 2 else "collapse",
                    float(np.sqrt(d2)) if np.isfinite(d2) and d2 < LIMIT**2 else None)
                for i, (code, d2) in enumerate(self.records.cpu().tolist()) if code}
