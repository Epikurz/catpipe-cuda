"""Multi-structure periodic HPNN inference. No ASE runtime dependency."""
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from functools import cached_property

import numpy as np
import torch
import torch_cluster  # noqa: F401 -- register radius
import torch_scatter  # noqa: F401 -- register TorchScript operators

from ._chem import ADS, GRAPH
from .network import Runner
from .model import load_model
from .harmonics import select_backend
from .radial import select_radial
from .message import select_message
from .d3 import Dispersion
from .tensors import TensorBatch, TensorPrediction, _Layout


@dataclass
class Structure:
    numbers: np.ndarray
    positions: np.ndarray
    cell: np.ndarray
    pbc: bool | np.ndarray = True


@dataclass
class Prediction:
    energy: float
    forces: np.ndarray
    stress: np.ndarray | None  # xx yy zz yz xz xy


class BatchedCalculator:
    """Shared packing, finite differences and transition-state workflows."""

    def prepare_batch(self, structures):
        frames = list(structures)
        if not frames:
            raise ValueError("Empty batch")
        for a in frames:
            if np.shape(a.positions) != (len(a.numbers), 3) or np.ndim(a.numbers) != 1:
                raise ValueError("Invalid coordinates or atomic numbers")
        return self.prepare_tensors(
            np.concatenate([a.numbers for a in frames]),
            np.concatenate([a.positions for a in frames]),
            np.stack([np.asarray(a.cell) for a in frames]),
            [len(a.numbers) for a in frames],
            np.stack([np.broadcast_to(a.pbc, (3,)) for a in frames]))

    def frequency(self, structure, *, active_indices=None, fixed_indices=(), displacement=.01,
                  fix_below=None, max_height_to_fix=None, fix_mode=None,
                  nfree=2, masses=None, batch_size=None, imaginary_threshold=0.):
        """Batched two- or four-point finite differences of Cartesian forces."""
        from .frequency import frequency
        return frequency(self, structure, active_indices=active_indices, fixed_indices=fixed_indices,
                         fix_below=fix_below, max_height_to_fix=max_height_to_fix, fix_mode=fix_mode,
                         displacement=displacement, nfree=nfree, masses=masses,
                         batch_size=batch_size, imaginary_threshold=imaginary_threshold)

    @cached_property
    def _solver_stream(self):
        """Reuse the allocator pool across synchronous native CUDA solves."""
        return torch.cuda.Stream(device=self.solver_device)

    def transfer(self, slab, directory, *, donor, acceptor, element, **options):
        """Enumerate and match atom or group transfer between two adsorbates."""
        from .transfer import transfer
        return transfer(self, slab, directory, donor=donor, acceptor=acceptor, element=element, **options)

    def run_pipeline(self, slab, directory, reactions, **options):
        """Run a queue of reactions without reloading the model."""
        from .pipeline import run_pipeline
        return run_pipeline(self, slab, directory, reactions, **options)

    def run_network(self, slab, directory, plan, *, stage="search", resume=False):
        """Share optimized species across a CatPipe-format reaction network."""
        from .campaign import run_network
        return run_network(self, slab, directory, plan, stage=stage, resume=resume)

    def run_dissociation(self, slab, directory, *, reactant, products, **options):
        """Enumerate, optimize, pair and search an ordinary dissociation."""
        from .workflow import run_dissociation
        return run_dissociation(self, slab, directory, reactant=reactant, products=products, **options)

    def dissociate(self, initials, directory, *, reactant, products, ads=ADS, graph=GRAPH, **options):
        """Generate, relax and identify dissociation products from recognized IS frames."""
        from .dissociation import dissociate
        return dissociate(self, initials, directory, reactant=reactant, products=products,
                          ads=ads, graph=graph, **options)

    def dimer(self, structure, mode, *, fixed_indices=(), active_indices=None,
              fix_below=None, max_height_to_fix=None, fix_mode=None, backend="auto", **options):
        """Search for a saddle from a Cartesian mode array or MODECAR path."""
        options.update(fixed_indices=fixed_indices, active_indices=active_indices,
                       fix_below=fix_below, max_height_to_fix=max_height_to_fix, fix_mode=fix_mode)
        if backend not in ("auto", "native", "python"):
            raise ValueError("Expected auto, native or python Dimer backend")
        if backend == "native" or (backend == "auto" and getattr(self, "native_search", False)
                                   and len(structure.numbers) <= 1024):
            return self.dimer_batch([structure], [mode], **options)[0]
        if options.pop("fast_rotation", False):
            raise ValueError("fast_rotation requires native CUDA Dimer")
        self.last_dimer = []
        from .dimer import dimer
        return dimer(self, structure, mode, **options)

    def dimer_batch(self, structures, modes, *, fixed_indices=(), active_indices=None,
                    fix_below=None, max_height_to_fix=None, fix_mode=None, **options):
        """Run independent searches in a native CUDA queue."""
        options.update(fixed_indices=fixed_indices, active_indices=active_indices,
                       fix_below=fix_below, max_height_to_fix=max_height_to_fix, fix_mode=fix_mode)
        from .native_dimer import dimer_batch
        return dimer_batch(self, structures, modes, **options)

    def prepare_path(self, initial, final=None, *, fixed_indices=(), active_indices=None,
                     fix_below=None, max_height_to_fix=None, fix_mode=None, **options):
        """Map endpoints and prepare a checked band without model inference."""
        from .path import prepare_path
        return prepare_path(self, initial, final, fixed_indices=fixed_indices, active_indices=active_indices,
                            fix_below=fix_below, max_height_to_fix=max_height_to_fix, fix_mode=fix_mode, **options)

    def neb(self, initial, final=None, *, fixed_indices=(), active_indices=None,
            fix_below=None, max_height_to_fix=None, fix_mode=None, **options):
        """Native CUDA CI-NEB from endpoints or an explicit sequence of images."""
        options.update(fixed_indices=fixed_indices, active_indices=active_indices,
                       fix_below=fix_below, max_height_to_fix=max_height_to_fix, fix_mode=fix_mode)
        from .neb import neb
        return neb(self, initial, final, **options)

    def neb_batch(self, pairs, *, _isolate=False, **options):
        """Optimize equal-sized static bands jointly, in input order."""
        from .neb import neb
        pairs = list(pairs)
        if not 1 <= len(pairs) <= 65535:
            raise ValueError("Expected 1 to 65535 NEB paths")
        for name in ("fixed_indices", "active_indices", "protected_indices"):
            if options.get(name) is not None:
                options[name] = tuple(options[name])
        return neb(self, None, _pairs=pairs, _isolate=_isolate, **options)

    def auto_ts(self, initial, final, **options):
        """Search a mapped CatPipe pair using bounded NEB and Dimer."""
        from .auto_ts import auto_ts
        return auto_ts(self, initial, final, **options)

    def auto_ts_batch(self, pairs, *, window=16, slots=3, **options):
        """Batch endpoints and Dimers for mapped pairs with shared or per-pair reactions."""
        from .auto_ts import auto_ts_batch
        return auto_ts_batch(self, pairs, window=window, slots=slots, **options)

    def connectivity(self, ts, mode=None, *, fixed_indices=(), active_indices=None,
                     fix_below=None, max_height_to_fix=None, fix_mode=None, **options):
        """Relax both signs of a TS mode in one queue and check endpoint mapping."""
        options.update(fixed_indices=fixed_indices, active_indices=active_indices,
                       fix_below=fix_below, max_height_to_fix=max_height_to_fix, fix_mode=fix_mode)
        from .connectivity import connectivity
        return connectivity(self, ts, mode, **options)


class Engine(BatchedCalculator):
    """One trusted SphConv3 TorchScript model, reused across batches."""

    backend = "hpnn"

    def __init__(self, model, device="cuda:0", batch_size=8, cuda_graph=True, *,
                 harmonics="auto", radial="auto", message="auto", solver_cache_size=3, skin=0.3,
                 d3=False, d3_xc="pbe", d3_damping="zero", d3_backend="fast"):
        if Path(model).suffix.lower() in (".tmace", ".model"):
            raise ValueError("HPNN expects a .pth file. Use create_engine with .tmace for TurboMACE")
        if not np.isfinite(skin) or skin < 0:
            raise ValueError("skin must be finite and nonnegative")
        if type(solver_cache_size) is not int or solver_cache_size < 0:
            raise ValueError("solver_cache_size must be a nonnegative integer")
        self._solver_cache = {}
        self._solver_cache_size = solver_cache_size
        self._skin = float(skin)
        self.device = torch.device(device)
        self.batch_size = batch_size
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Use CPU or CUDA")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        self.model_path = Path(model).resolve()
        self.model = load_model(model, self.device)
        for param in self.model.parameters():
            param.requires_grad_(False)
        if not hasattr(self.model, 'sph_layers') or not all(
                layer.original_name == "SphConv3" for layer in self.model.sph_layers.children()):
            raise ValueError("Only LASP SphConv3 exports are supported")
        self.dispersion = (Dispersion(self.model.z_emb.weight.device, d3_xc, d3_damping, d3_backend)
                           if d3 else None)
        backend = select_backend(self.model, harmonics)
        self.runner = Runner(self.model, cuda_graph and self.device.type == "cuda",
                             backend, select_radial(self.model, radial), select_message(self.model, message))

    @property
    def native_search(self):
        return self.runner.capture and self.solver_device.type == "cuda" and self.solver_fp32

    @property
    def solver_device(self):
        return self.model.z_emb.weight.device

    @property
    def solver_fp32(self):
        return self.model.z_emb.weight.dtype == torch.float32

    @property
    def message_backend(self):
        return self.runner.message

    @property
    def radial_backend(self):
        return self.runner.radial

    @property
    def harmonics_backend(self):
        return self.runner.harmonics

    @property
    def solver_cache_size(self):
        return self._solver_cache_size

    def clear_solver_cache(self):
        """Release retained native solver graphs and their fixed-address buffers."""
        from .native import check
        while self._solver_cache:
            check(self._solver_cache.popitem()[1].release())

    @property
    def skin(self):
        return self._skin

    @torch.inference_mode(False)
    @torch.no_grad()
    def prepare_tensors(self, numbers, positions, cells, counts, pbc=True):
        """Snapshot fixed topology. Pass counts as a host sequence of integers."""
        layout = _Layout(self, numbers, cells, tuple(counts), pbc)
        pos = torch.as_tensor(positions, device=layout.cell.device, dtype=layout.cell.dtype)
        if pos.shape != (len(layout.z), 3):
            raise ValueError("Expected coordinates [sum(counts),3]")
        return TensorBatch(layout, pos.detach().clone(memory_format=torch.contiguous_format))

    @torch.inference_mode(False)
    @torch.enable_grad()
    def calculate_tensors(self, batch, positions=None, *, d3_only=False):
        """Predict without returning any arrays to the host. Outputs own their storage."""
        layout = batch._layout
        if layout.engine is not self:
            raise ValueError("Batch belongs to another engine")
        if d3_only and self.dispersion is None:
            raise ValueError("Enable d3=True for d3_only")
        pos = batch.positions if positions is None else positions
        if (not torch.is_tensor(pos) or pos.device != layout.cell.device or pos.dtype != layout.cell.dtype
                or pos.shape != (len(layout.z), 3) or not torch.isfinite(pos).all()):
            raise ValueError("Invalid coordinates, dtype or device")
        context = torch.cuda.device(pos.device) if pos.is_cuda else nullcontext()
        with context:
            pos = pos.detach()
            wrapped = layout.wrap(pos)
            if not d3_only:
                edges, vectors = layout.geometry(pos, wrapped)
                values = self.runner(layout.z, layout.frame, edges, vectors, layout.volumes)
            if self.dispersion:
                correction = self.dispersion(layout, wrapped)
                values = correction if d3_only else tuple(x+y for x,y in zip(values, correction))
            elif self.runner.capture:
                values = tuple(x.clone() for x in values)
            e, f, stress = values
            return TensorPrediction(e, f, (stress + stress.transpose(1, 2)) * 0.5)

    def _predict(self, frames):
        batch = self.prepare_batch(frames)
        out = self.calculate_tensors(batch)
        energy, forces, stress = out.energy, out.forces, out.stress
        counts = batch._layout.counts
        # One device-to-host copy per batch. Detach results from replay buffers.
        values = torch.cat((energy, forces.flatten(), stress.flatten())).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Non-finite HPNN prediction")
        b = len(frames)
        forces = values[b:-9*b].reshape(-1, 3)
        s = values[-9*b:].reshape(b, 3, 3)
        voigt = s[:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
        return [Prediction(float(e), f, v) for e, f, v in zip(
            values[:b], np.split(forces, counts.cumsum()[:-1]), voigt)]

    def calculate_batch(self, structures, batch_size=None):
        """Return predictions in input order. Accept Structure or ASE Atoms."""
        size = self.batch_size if batch_size is None else batch_size
        if not isinstance(size, int) or size < 1:
            raise ValueError("batch_size must be a positive integer")
        iterator = iter(structures)
        output = []
        context = torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()
        with context:
            while frames := list(islice(iterator, size)):
                output.extend(self._predict(frames))
        return output

    def calculate(self, structure):
        return self.calculate_batch([structure])[0]

    def optimize_catpipe(self, structures, directory, *, species, graph=GRAPH, **options):
        """Relax, deduplicate, recognize and export selected CatPipe stages."""
        from .catpipe_output import optimize_catpipe
        return optimize_catpipe(self, structures, directory, species=species, graph=graph, **options)

    def optimize(self, structures, *, fixed_indices=(), active_indices=None,
                 fix_below=None, max_height_to_fix=None, fix_mode=None, **options):
        """Run fixed-cell GPU LBFGS. See catpipe_engine.relax.optimize."""
        options.update(fixed_indices=fixed_indices, active_indices=active_indices,
                       fix_below=fix_below, max_height_to_fix=max_height_to_fix, fix_mode=fix_mode)
        from .relax import optimize
        return optimize(self, structures, **options)

    def minima_hopping(self, atoms, **options):
        """Batched CUDA minima hopping preserving adsorbate connectivity."""
        from .hopping import minima_hopping
        return minima_hopping(self, atoms, **options)

    def enhanced_sample(self, atoms, **options):
        from .enhanced import sample
        return sample(self, atoms, **options)

    def slow_growth(self, atoms, **options):
        from .slow_growth import slow_growth
        return slow_growth(self, atoms, **options)
