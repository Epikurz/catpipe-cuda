"""Fixed-cell TurboMACE batches with device-resident coordinates and Verlet lists."""
import numpy as np
import torch

from .tensors import TensorBatch, TensorPrediction


class TurboLayout:
    def __init__(self, engine, numbers, cells, counts, pbc):
        counts = tuple(counts)
        if not counts or any(type(n) is not int or n <= 0 for n in counts) or sum(counts) >= 2**31:
            raise ValueError("Expected positive integer atom counts within int32 range")
        self.engine = engine
        self.counts = np.array(counts)
        self.size = len(counts)
        # Only fixed topology crosses to the host when the batch is prepared.
        z = torch.as_tensor(numbers).detach().cpu().numpy()
        if z.shape != (sum(counts),) or z.dtype.kind not in 'iu' or not ((z > 0) & (z <= 118)).all():
            raise ValueError("Invalid atomic numbers or atom counts")
        self.numbers = z.astype(np.int32)
        self.host_cells = torch.as_tensor(cells, dtype=torch.float64).detach().cpu().numpy().copy()
        if self.host_cells.shape != (self.size, 3, 3) or not np.isfinite(self.host_cells).all():
            raise ValueError("Expected finite cells [B,3,3]")
        volumes = np.abs(np.linalg.det(self.host_cells))
        if (volumes <= 1e-10).any():
            raise ValueError("Singular cell")
        self.host_pbc = torch.broadcast_to(torch.as_tensor(pbc, dtype=torch.bool),
                                           (self.size, 3)).cpu().contiguous().numpy().copy()
        self.cell = torch.tensor(self.host_cells, device=engine.device)
        self.rebuilds = 0
        self.parts = []
        # Each native CUDA D3 context belongs to one system. Bound their count
        # even when callers bypass calculate_batch and supply a packed tensor.
        limit = engine.system_limit
        if limit and self.size > limit:
            offsets = np.r_[0, self.counts.cumsum()]
            for start in range(0, self.size, limit):
                stop = min(start + limit, self.size)
                atoms = slice(int(offsets[start]), int(offsets[stop]))
                part = TurboLayout(engine, self.numbers[atoms], self.host_cells[start:stop],
                                   counts[start:stop], self.host_pbc[start:stop])
                self.parts.append((atoms, part))
            return
        self.d3 = None
        if engine.cc_d3 is not None:
            from .turbo_d3 import PackedD3
            self.d3 = PackedD3(engine.cc_d3, self.numbers, self.host_cells, counts, self.host_pbc)
        self.species = torch.tensor(engine.model.species_of(self.numbers), device=engine.device,
                                    dtype=torch.int32)
        self.pbc = torch.tensor(self.host_pbc, device=engine.device)
        self.volumes = torch.tensor(volumes, device=engine.device)
        self.system = torch.tensor(np.repeat(np.arange(self.size), self.counts), device=engine.device)
        self.system32 = self.system.int()
        self.reference = None

    def update(self, pos):
        from catpipe_turbomace import next_graph_version
        from catpipe_turbomace.neighbors import batched_neighbor_list

        skin = self.engine.skin
        if self.reference is not None and skin > 0:
            if (pos - self.reference).square().sum(1).max() < (skin / 2)**2:
                return
        sender, receiver, _, shifts = batched_neighbor_list(
            pos, self.cell, self.pbc, self.engine.model.r_max + skin, self.system, self.size,
            compact=True, with_system=False)
        self.edges = (sender.contiguous(), receiver.contiguous(), shifts.int().contiguous())
        self.version = next_graph_version()
        self.reference = pos.clone()
        self.rebuilds += 1


class TurboTensorInterface:
    @torch.no_grad()
    def prepare_tensors(self, numbers, positions, cells, counts, pbc=True):
        layout = TurboLayout(self, numbers, cells, counts, pbc)
        pos = torch.as_tensor(positions, device=self.device, dtype=torch.float64)
        if pos.shape != (len(layout.numbers), 3) or not torch.isfinite(pos).all():
            raise ValueError("Expected finite coordinates [sum(counts),3]")
        return TensorBatch(layout, pos.detach().clone(memory_format=torch.contiguous_format))

    @torch.no_grad()
    def calculate_tensors(self, batch, positions=None):
        layout = batch._layout
        if layout.engine is not self:
            raise ValueError("Batch belongs to another engine")
        pos = batch.positions if positions is None else positions
        if (not torch.is_tensor(pos) or pos.device != layout.cell.device or pos.dtype != torch.float64
                or pos.shape != (len(layout.numbers), 3) or not torch.isfinite(pos).all()):
            raise ValueError("Expected finite float64 coordinates on the model device")
        pos = pos.contiguous()
        return self._evaluate(layout, pos)

    def _evaluate(self, layout, pos, *, search=False):
        if layout.parts:
            results = [self._evaluate(part, pos[atoms], search=search) for atoms, part in layout.parts]
            layout.rebuilds = sum(part.rebuilds for _, part in layout.parts)
            return TensorPrediction(*(torch.cat([getattr(r, key) for r in results])
                                      for key in ("energy", "forces", "stress")))
        layout.update(pos)
        out = self.model.compute_torch(
            pos, layout.species, layout.system32, *layout.edges, layout.size,
            version=layout.version, forces=True, virial=not search, cells=layout.cell,
            host_cells=layout.host_cells, pbc=layout.host_pbc, atomic_numbers=layout.numbers)
        energy, forces = out["energy"], out["forces"]
        stress = None if search else out["dE_dstrain"] / layout.volumes[:, None, None]
        if layout.d3 is not None:
            de, df, ds = layout.d3(pos, not search)
            energy, forces = energy + de, forces + df
            if not search:
                stress = stress + ds
        return TensorPrediction(energy, forces, None if search else (stress + stress.mT) * .5)


def search_predictor(engine, batch, ids, coords, refill):
    """Adapt fixed NEB chunks or reusable Dimer slots to the CUDA solver ABI."""
    pool = batch._layout
    # Only solver storage is rectangular. Never put padding in the physical
    # neighbor list, MACE graph, dispersion correction or output structures.
    n = len(coords) // len(ids)
    offsets = np.r_[0, np.cumsum(batch.counts)]
    selected = layout = gather = None

    @torch.no_grad()
    def predict():
        nonlocal selected, layout, gather
        if selected is None or refill:
            # The CUDA kernel loads task zero's coordinates in retired slots.
            indices = [max(0, i) for i in ids.tolist()]
            if indices != selected:
                selected = indices
                counts = [int(batch.counts[i]) for i in indices]
                numbers = np.concatenate([pool.numbers[offsets[i]:offsets[i+1]] for i in indices])
                layout = TurboLayout(engine, numbers, pool.host_cells[indices], counts,
                                     pool.host_pbc[indices])
                gather = None
                if min(counts) != n:
                    real = np.concatenate([j*n + np.arange(k) for j, k in enumerate(counts)])
                    gather = torch.as_tensor(real, device=coords.device)
        positions = (coords if gather is None else coords.index_select(0, gather)).double()
        out = (engine._evaluate(layout, positions, search=True) if engine.cc_d3 is not None
               else engine._evaluate(layout, positions))
        force = out.forces.float()
        if gather is not None:
            force = force.new_zeros(coords.shape).index_copy_(0, gather, force)
        return out.energy.double().contiguous(), force.contiguous()

    predict.inputs = ()
    return predict
