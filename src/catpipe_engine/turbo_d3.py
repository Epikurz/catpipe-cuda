"""CC-D3 adapter for packed, fixed-cell TurboMACE systems."""
import numpy as np
import torch

from .d3 import CUTOFF


class PackedD3:
    """Own the static, validated int64 indices used by the CUDA pointer API."""

    def __init__(self, kernel, numbers, cells, counts, pbc):
        self.kernel = kernel
        z = np.asarray(numbers)
        counts = np.asarray(counts, dtype=np.int64)
        if (counts.ndim != 1 or not len(counts) or min(counts) < 1 or
                z.shape != (int(counts.sum()),) or len(z) >= 2**31 or
                z.dtype.kind not in 'iu' or z.min() < 1 or z.max() > 94):
            raise ValueError("CC-D3 requires valid atom counts and atomic numbers 1–94")
        cells = np.asarray(cells, dtype=np.float32).astype(np.float64)
        if (cells.shape != (len(counts), 3, 3) or not np.isfinite(cells).all()
                or not np.all(pbc) or not (np.linalg.det(cells) > 1e-10).all()):
            raise ValueError("CC-D3 needs full 3D PBC and right-handed cells")
        dev = kernel.table.device
        self.ptr = torch.tensor(np.r_[0, counts.cumsum()], device=dev)
        self.frame = torch.tensor(np.repeat(np.arange(len(counts)), counts), device=dev)
        self.z = torch.tensor(z, device=dev, dtype=torch.long).contiguous()
        self.cell = torch.tensor(cells, device=dev, dtype=torch.float32).contiguous()
        inv = np.linalg.inv(cells)
        self.inv = torch.tensor(inv, device=dev, dtype=torch.float32)
        bias = 2 * np.floor(CUTOFF * np.linalg.norm(inv, axis=1)) + 3
        self.bias = torch.tensor(bias, device=dev, dtype=torch.long).contiguous()

    def __call__(self, positions, stress):
        if positions.shape != (len(self.z), 3) or positions.device != self.cell.device:
            raise ValueError("D3 positions do not match the packed batch")
        xyz = positions.float()
        shifts = torch.bmm(xyz[:, None], self.inv[self.frame]).floor()
        wrapped = xyz - torch.bmm(shifts, self.cell[self.frame]).squeeze(1)
        with torch.cuda.device(xyz.device):
            return self.kernel(self, wrapped, with_stress=stress)


class RelaxModel:
    """Supply the driver's evaluator hook without mutating the loaded model."""

    def __init__(self, model, kernel, guard=None):
        self.guard = guard
        self.model = model
        self.kernel = kernel

    def __getattr__(self, key):
        return getattr(self.model, key)

    def _batched_evaluator(self, structures, r_list, stats, *, fixed_cell=False):
        from catpipe_turbomace._evaluation import BatchedEvaluator
        kernel = self.kernel
        guard = self.guard

        class Corrected(BatchedEvaluator):
            indices = None

            def evaluate(self, batch, positions, cell, **kw):
                if kw["virial"]:
                    raise ValueError("CC-D3 relaxation requires fixed cells")
                indices = tuple(it.index for it in batch.items)
                if kernel is not None and indices != self.indices:
                    # Compaction/refill can change order, cells and stoichiometry.
                    frames = [structures[i] for i in indices]
                    self.layout = PackedD3(kernel, np.concatenate([a.numbers for a in frames]),
                                           np.stack([a.cell.array for a in frames]),
                                           batch.counts, [a.pbc for a in frames])
                    self.indices = indices
                out = super().evaluate(batch, positions, cell, **kw)
                if kernel is not None:
                    de, df, _ = self.layout(positions, False)
                    out = dict(out, energy=out["energy"] + de, forces=out["forces"] + df)
                if guard is not None:
                    guard.check(indices, batch, positions, out)
                return out

        return Corrected(self.model, structures, r_list, stats, fixed_cell=fixed_cell)
