"""TurboMACE adapter for independent fixed-cell systems."""
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from ._chem import GRAPH
from .constraints import selection, height_limit
from .engine import BatchedCalculator, Prediction
from .turbo_tensors import TurboTensorInterface
from .relax import Relaxation


def _size(n):
    if type(n) is not int or n < 1:
        raise ValueError("batch_size must be a positive integer")
    return n


def _atoms(frame):
    from ase import Atoms
    # Do not propagate calculators, energies, or unsupported constraints to the driver.
    atoms = Atoms(numbers=frame.numbers, positions=frame.positions, cell=frame.cell, pbc=frame.pbc)
    if not len(atoms) or not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all():
        raise ValueError("Empty or non-finite structure")
    if atoms.cell.volume < 1e-10:
        raise ValueError("Expected a nonzero cell volume for stress")
    return atoms


@dataclass(frozen=True)
class TurboD3:
    xc: str
    damping: str
    backend: str = "turbomace-0.1.1-pair"


class TurboEngine(TurboTensorInterface, BatchedCalculator):
    backend = "turbomace"
    mixed_search = True

    def __init__(self, model, *, device="cuda:0", batch_size=8, skin=.3,
                 d3=False, d3_xc="pbe", d3_damping="zero", d3_backend="auto"):
        if not np.isfinite(skin) or skin < 0:
            raise ValueError("skin must be finite and nonnegative")
        self.skin = float(skin)
        if d3_damping not in ("zero", "bj"):
            raise ValueError("D3 damping must be zero or bj")
        self.model_path = Path(model).resolve()
        self.device = torch.device(device)
        self.batch_size = "auto" if batch_size == "auto" else _size(batch_size)
        self.last_optimization = []
        if self.device.type not in ("cuda", "cpu"):
            raise ValueError("TurboMACE expects cpu or cuda")
        try:
            import catpipe_turbomace as turbomace
        except ImportError as exc:
            raise ImportError("Build and install CatPipe CUDA with its bundled TurboMACE core") from exc
        dispersion = None
        self.dispersion = None
        self.cc_d3 = None
        if d3_backend == "auto":
            d3_backend = "fast"
        if d3 and d3_backend not in ("fast", "reference"):
            raise ValueError("This build supports only native CC-D3 (fast or reference)")
        self.system_limit = None
        if d3:
            from .d3 import Dispersion
            self.cc_d3 = Dispersion(self.device, d3_xc, d3_damping, d3_backend)
            self.dispersion = TurboD3(d3_xc, d3_damping, "cc-d3-" + d3_backend)
        self.model = turbomace.load(str(self.model_path), device=str(self.device), precision="fp32",
                                    dispersion=dispersion)

    solver_fp32 = True  # model loaded with precision="fp32"

    @property
    def solver_device(self):
        return self.device

    @property
    def native_search(self):
        return self.device.type == "cuda"

    def clear_solver_cache(self):
        """Relaxation state is local to each optimize call."""

    def calculate(self, structure):
        return self.calculate_batch([structure])[0]

    def calculate_batch(self, structures, batch_size=None):
        from ase.stress import full_3x3_to_voigt_6_stress
        size = self.batch_size if batch_size is None else batch_size
        size = 64 if size == "auto" else _size(size)
        if self.system_limit:
            size = min(size, self.system_limit)
        iterator = map(_atoms, structures)
        output = []
        while frames := list(islice(iterator, size)):
            if self.cc_d3 is not None:
                pred = self.calculate_tensors(self.prepare_batch(frames))
                energy, forces, stress = (t.cpu().numpy() for t in (pred.energy, pred.forces, pred.stress))
            else:
                result = self.model.compute(frames, forces=True, stress=True)
                energy, forces, stress = (np.asarray(result[k]) for k in ("energy", "forces", "stress"))
            counts = np.cumsum([len(a) for a in frames])
            n = len(frames)
            if energy.shape != (n,) or forces.shape != (counts[-1], 3) or stress.shape != (n, 3, 3):
                raise ValueError("Unexpected TurboMACE output shape")
            if not all(np.isfinite(a).all() for a in (energy, forces, stress)):
                raise FloatingPointError("Non-finite TurboMACE prediction")
            split = np.split(forces, counts[:-1])
            output.extend(Prediction(float(e), f, full_3x3_to_voigt_6_stress(s))
                          for e, f, s in zip(energy, split, stress, strict=True))
        return output

    def optimize_catpipe(self, structures, directory, *, species, graph=GRAPH, **options):
        from .catpipe_output import optimize_catpipe
        return optimize_catpipe(self, structures, directory, species=species, graph=graph, **options)

    def optimize(self, structures, *, fixed_indices=(), active_indices=None, fix_below=None,
                 max_height_to_fix=None, fix_mode=None, fmax=.03, steps=200, maxstep=.15,
                 alpha=12., memory=24, batch_size=None, criterion="norm", _guard_fs=False):
        from ase.constraints import FixAtoms
        from catpipe_turbomace.relax import LBFGS, NoCell, Relaxation as Driver
        if criterion != "norm":
            raise ValueError("TurboMACE requires criterion=norm")
        if type(steps) is not int or steps < 0 or not np.isfinite(fmax) or fmax <= 0:
            raise ValueError("Invalid steps or fmax")
        size = self.batch_size if batch_size is None else batch_size
        max_systems = None if size == "auto" else _size(size)
        if self.system_limit:
            max_systems = min(max_systems or self.system_limit, self.system_limit)
        limit = height_limit(fix_below, max_height_to_fix, fix_mode)
        fixed = tuple(fixed_indices)
        active = None if active_indices is None else tuple(active_indices)
        frames, indices, mobile, static = [], [], [], []
        self.last_optimization = []
        for i, frame in enumerate(structures):
            mask, free = selection(frame, fixed, active, limit, allow_frozen=True)
            a = _atoms(frame)
            a.set_constraint(FixAtoms(mask=mask))
            frames.append(a)
            indices.append(free)
            (mobile if steps and len(free) else static).append(i)
        out = [None] * len(frames)

        def store(i, xyz, energy, forces, count, stress=None):
            free = indices[i]
            peak = float(np.linalg.norm(forces[free], axis=1).max(initial=0.))
            if not np.isfinite(energy) or not np.isfinite(forces).all() or not np.isfinite(xyz).all():
                if _guard_fs:
                    from .fs_guard import RejectedFS
                    out[i] = RejectedFS("nonfinite", int(count))
                    return
                raise FloatingPointError(f"Invalid TurboMACE relaxation at frame {i}")
            out[i] = Relaxation(xyz.copy(), float(energy), forces.copy(), peak, int(count),
                                int(count)+1, peak <= fmax, free, stress)

        predictions = self.calculate_batch((frames[i] for i in static), size)
        for i, p in zip(static, predictions, strict=True):
            store(i, frames[i].positions, p.energy, p.forces, 0, p.stress)
        if mobile:
            model = self.model
            from .fs_guard import Guard, RejectedFS
            guard = Guard([frames[i] for i in mobile]) if _guard_fs else None
            if self.cc_d3 is not None or guard is not None:
                from .turbo_d3 import RelaxModel
                model = RelaxModel(model, self.cc_d3, guard)
            driver = Driver(model, cell=NoCell(), max_systems=max_systems,
                            optimizer=LBFGS(alpha=alpha, memory=memory, maxstep=maxstep))
            results = driver.run([frames[i] for i in mobile], fmax=fmax, steps=steps)
            failures = guard.failures() if guard is not None else {}
            constrained = []
            for slot, (i, r) in enumerate(zip(mobile, results, strict=True)):
                if r.failed and slot in failures:
                    reason, distance = failures[slot]
                    out[i] = RejectedFS(reason, int(r.steps), distance)
                    continue
                if r.failed:
                    raise RuntimeError(f"TurboMACE relaxation failed at frame {i}")
                original = frames[i]
                held = original.constraints[0].get_indices()
                if (not np.allclose(original.cell, r.atoms.cell, rtol=0, atol=1e-9) or
                        not np.allclose(original.positions[held], r.atoms.positions[held], rtol=0, atol=1e-8)):
                    raise RuntimeError(f"Cell or fixed atoms changed at frame {i}")
                if len(held):
                    constrained.append((i, r))
                else:
                    store(i, r.atoms.positions, r.energy, r.atoms.get_forces(), r.steps)
            # The driver returns projected forces even with apply_constraint=False.
            # Recover raw forces for the archive, including the frozen substrate.
            final = self.calculate_batch((r.atoms for _, r in constrained), size)
            for (i, r), pred in zip(constrained, final, strict=True):
                store(i, r.atoms.positions, pred.energy, pred.forces, r.steps, pred.stress)
                if isinstance(out[i], Relaxation):
                    out[i].evaluations += 1
        self.last_optimization = [dict(backend=self.backend, frames=len(out), max_systems=max_systems)]
        return out
