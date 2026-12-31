"""GPU queue of independent fixed-cell relaxations."""
import gc
import logging
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from . import batch_policy
from .constraints import height_limit, selection
from .native import libraries, check, solve_cached
from .network import evaluate


@dataclass
class Relaxation:
    positions: np.ndarray
    energy: float
    forces: np.ndarray  # raw, including fixed atoms
    fmax: float
    steps: int
    evaluations: int
    converged: bool
    active_indices: np.ndarray | None = None
    stress: np.ndarray | None = None  # ASE Voigt order, eV/Å³


def _ptrs(*arrays):
    return [a.data_ptr() for a in arrays]


def _queue_predictor(engine, batch, ids, coords, status, width, stream, kernels, with_stress=False, per_slot=False, refill=False):
    """Static graph inputs for the relaxation and Dimer queues."""
    if engine.backend in ("eqv2","dpa3"):
        return engine.queue_predictor(batch, ids, coords, refill, with_stress)
    if engine.backend == "turbomace":
        from .turbo_tensors import search_predictor
        return search_predictor(engine, batch, ids, coords, refill)
    pool = batch._layout
    tasks, n = len(batch.counts), batch.counts[0]
    slots, size, dev = len(ids), len(coords), coords.device
    lengths = torch.tensor([len(x) for x in pool.images], device=dev)
    images = torch.nn.utils.rnn.pad_sequence(pool.images, batch_first=True)
    edges = ids.new_empty(size, width)
    vectors = coords.new_empty(size, width, 3)
    frame = pool.frame[:size]
    ptr = pool.ptr[:slots+1]
    cutoff = float(engine.model.cutoff)
    build = kernels.build_opt_edges if per_slot else kernels.build_edges
    handle = stream.cuda_stream

    model, dispersion = engine.model, engine.dispersion
    backend = engine.harmonics_backend
    radial_backend = engine.radial_backend
    table = engine.runner.table
    message = engine.message_backend
    # Retain only tensors, never the layout's reference back to the engine.
    cells, inverses, periodic = pool.cell, pool.inv, pool.pbc
    numbers, volumes, bias = pool.z, pool.volumes, pool.bias
    if dispersion:
        d3_cells, d3_inverses = pool.d3_cell, pool.d3_inv

    def step():
        # Capture once. Inactive slots reference a valid geometry but never write results.
        selected = ids.clamp_min(0)

        def select(t):
            return t.index_select(0, selected)

        cell, inv, pbc = select(cells), select(inverses), select(periodic)
        z = select(numbers.view(tasks, n)).flatten()
        xyz = coords.view(slots, n, 3)
        shifts = torch.bmm(xyz, inv).floor() * pbc[:, None]
        wrapped = (xyz - torch.bmm(shifts, cell)).view(size, 3)
        img, length = select(images), select(lengths)
        check(build(handle, slots, n, images.size(1), width, cutoff,
                                  *_ptrs(wrapped, img, length, edges, vectors, status)))
        energy, forces, stress = evaluate(model, z, frame, edges, vectors, select(volumes),
                                          backend=backend, radial_backend=radial_backend, table=table,
                                          message=message, with_stress=with_stress)
        if dispersion:
            layout = SimpleNamespace(frame=frame, ptr=ptr, z=z, bias=select(bias),
                                     cell=select(d3_cells), inv=select(d3_inverses))
            de, df, ds = dispersion(layout, coords.view(size, 3), with_stress=with_stress)
            energy, forces = energy + de, forces + df
            if with_stress:
                stress = stress + ds
        if with_stress:
            return energy, forces, None if stress is None else stress.float().contiguous()
        return energy, forces

    step.inputs = (cells, inverses, periodic, numbers, volumes, bias, images, lengths)
    return step


def _solve(engine, batch, fixed, slots, memory, steps, criterion, fmax, maxstep, alpha,
           width, interval, stream):
    initial = batch.positions.contiguous()
    dev = initial.device
    driver, kernels = libraries(torch.cuda.get_device_capability(dev), graph=engine.backend != "dpa3")
    tasks, n = len(batch.counts), batch.counts[0]
    size = slots*n
    indices = torch.arange(slots, device=dev)
    ids = indices.clone()
    coords = initial[:size].clone()
    state = torch.zeros((slots, 5), dtype=torch.int32, device=dev)
    status = state.new_zeros(4 + slots)
    old_e = coords.new_zeros(slots, dtype=torch.float64)
    old_x, old_f = torch.empty_like(coords), torch.empty_like(coords)
    s, y = (coords.new_empty(memory*size, 3) for _ in range(2))
    rho, coeff = (coords.new_empty(slots*memory) for _ in range(2))
    final_x, final_f = torch.empty_like(initial), torch.empty_like(initial)
    final_e = old_e.new_empty(tasks)
    final_stress = coords.new_full((tasks,3,3),float("nan"))
    stats = state.new_empty(tasks, 2)

    predict = _queue_predictor(engine, batch, ids, coords, status, width, stream, kernels, with_stress=True, per_slot=True)
    handle = stream.cuda_stream

    def reset():
        ids.copy_(indices)
        coords.copy_(initial[:size])
        state.zero_()
        status.zero_()
        status[3].fill_(slots)

    def step():
        energy, forces, stress = predict()
        check(kernels.update(handle, slots, tasks, n, memory, steps, criterion == "component",
                             fmax, maxstep, alpha,
                             *_ptrs(ids, status, initial, fixed, coords, energy, forces,
                                    state, old_e, old_x, old_f, s, y, rho, coeff,
                                    final_x, final_e, final_f, stats, final_stress),
                             None if stress is None else stress.data_ptr()))

    bound = min(2**30, tasks*(1 + 9*steps))
    with torch.jit.optimized_execution(False):
        key = ("opt", evaluate, tasks, n, slots, memory, steps, criterion, fmax, maxstep, alpha, width)
        replays, seconds, hit = solve_cached(
            engine, key, driver, step, reset, stream, status, tasks, interval, bound,
            (initial, fixed, *predict.inputs), (final_x, final_e, final_f, stats, final_stress))
    done, _, invalid, _ = status[:4].tolist()
    stats = stats.cpu().numpy()
    overflow = int(-stats[:, 0].min(initial=0))
    engine.last_optimization.append(dict(tasks=tasks, atoms=n, slots=slots, width=width,
                                         replays=replays, native_s=seconds, graph_hit=hit, overflow=overflow,
                                         retry_count=int((stats[:, 0] < 0).sum())))
    if invalid or done != tasks:
        raise FloatingPointError("Coincident atoms or nonfinite results during relaxation")
    stress = final_stress.cpu().numpy().astype(float)
    stress = (stress + stress.transpose(0,2,1)) * .5
    voigt = stress[:,[0,1,2,1,0,0],[0,1,2,2,2,1]]
    return (final_x.view(tasks,n,3).cpu().numpy(), final_e.cpu().numpy(),
            final_f.view(tasks,n,3).cpu().numpy(), stats, voigt)


def _adaptive_chunks(engine, group, slots, chunk_size, neighbor_capacity, solve, atoms=1):
    """Retry only unfinished frames. Keep smaller limits for this atom-count group."""
    start = 0
    pending = []
    while pending or start < len(group):
        if not pending:
            ids = group[start:start + chunk_size]
            start += len(ids)
            pending.append((ids, neighbor_capacity))
        ids, width = pending.pop()
        key = ("relax", atoms, width)
        if batch_policy.enabled(engine):
            chunk_size = min(chunk_size, getattr(engine, "_oom_chunks", {}).get(key, chunk_size))
        if len(ids) > chunk_size:
            pending.append((ids[chunk_size:], width))
            ids = ids[:chunk_size]
        active = batch_policy.limit(engine, key, min(slots, len(ids)))
        try:
            result = solve(ids, active, width)
        except RuntimeError as exc:
            # PyTorch raises OutOfMemoryError. LibTorch graph calls cross the
            # C ABI as RuntimeError, so accept only explicit CUDA OOM messages.
            if not batch_policy.oom(exc):
                raise
            if getattr(engine, "_tuning", False) or len(ids) == 1:
                raise
        else:
            stats = result[3]
            retry = [i for i, row in zip(ids, stats, strict=True) if row[0] < 0]
            if retry:
                # Neighbor overflow needs a wider list, even after splitting.
                required = int(-stats[:, 0].min())
                pending.append((retry, ((11 * required + 79) // 80) * 8))
            yield ids, result
            continue

        # Leave the exception scope first so the traceback releases the failed
        # batch, graph capture and autograd temporaries before the next attempt.
        slots = max(1, active // 2)
        batch_policy.remember(engine, key, slots)
        chunk_size = max(1, len(ids) // 2)
        if batch_policy.enabled(engine):
            if not hasattr(engine, "_oom_chunks"):
                engine._oom_chunks = {}
            engine._oom_chunks[key] = chunk_size
        logging.getLogger(__name__).warning(
            "CUDA OOM during relaxation: retrying %d frames with slots %d -> %d, chunk_size %d",
            len(ids), active, slots, chunk_size)
        engine.clear_solver_cache()
        gc.collect()
        torch.cuda.empty_cache()
        pending.append((ids, width))


@torch.inference_mode(False)
@torch.enable_grad()
def optimize(engine, structures, *, fixed_indices=(), active_indices=None,
             fix_below=None, max_height_to_fix=None, fix_mode=None, fmax=0.03, steps=200, maxstep=0.15,
             alpha=12., memory=24, batch_size=None, criterion="norm", check_interval=4,
             neighbor_capacity=64, chunk_size=100):
    """Optimize independent structures. Fixed indices are zero-based and shared."""
    if engine.backend == "dpa3":
        weight = next((p for p in engine.model.parameters() if p.dtype == torch.float32), None)
    elif engine.backend == "eqv2":
        weight = next(engine.model.parameters())
    else:
        weight = engine.model.z_emb.weight
    if weight is None or not weight.is_cuda or weight.dtype != torch.float32:
        raise ValueError("Native LBFGS requires a float32 CUDA model")
    if torch.is_autocast_enabled():
        raise ValueError("Disable autocast for float32 GPU relaxation")
    slots = engine.batch_size if batch_size is None else batch_size
    for k in (chunk_size, slots, memory, check_interval, neighbor_capacity):
        if type(k) is not int or k < 1 or k > 2**20:
            raise ValueError("Expected positive integer chunk size, batch size, memory, interval and capacity")
    if type(steps) is not int or steps < 0 or steps > 10**6:
        raise ValueError("Invalid step limit")
    if criterion not in ("norm", "component"):
        raise ValueError("criterion must be norm or component")
    if not all(np.isfinite(v) and v > 0 for v in (fmax, maxstep, alpha)):
        raise ValueError("Expected positive finite fmax, maxstep and alpha")
    height = height_limit(fix_below, max_height_to_fix, fix_mode)
    fixed = list(fixed_indices)
    active = None if active_indices is None else list(active_indices)
    frames = list(structures)
    engine.last_optimization = []
    groups = {}
    masks = []
    for i, a in enumerate(frames):
        n = len(a.numbers)
        if not 1 <= n <= 1024:
            raise ValueError("GPU LBFGS supports 1 to 1024 atoms per frame")
        mask, _ = selection(a, fixed, active, height, allow_frozen=True)
        masks.append(mask)
        groups.setdefault(n, []).append(i)
    results = [None]*len(frames)
    with torch.cuda.device(weight.device):
        stream = engine._solver_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            def solve(indices, active_slots, width):
                batch = engine.prepare_batch(frames[i] for i in indices)
                if not torch.isfinite(batch.positions).all():
                    raise ValueError("Nonfinite positions")
                fixed_gpu = torch.as_tensor(np.stack([masks[i] for i in indices]), device=weight.device)
                return _solve(engine, batch, fixed_gpu, active_slots, memory, steps, criterion,
                              fmax, maxstep, alpha, width, check_interval, stream)

            for group in groups.values():
                for indices, result in _adaptive_chunks(engine, group, slots, chunk_size,
                                                        neighbor_capacity, solve, len(frames[group[0]].numbers)):
                    positions, energies, forces, stats, stress = result
                    for j, i in enumerate(indices):
                        if stats[j, 0] < 0:
                            continue
                        mask = masks[i]
                        xyz = positions[j].astype(float)
                        xyz[mask] = np.asarray(frames[i].positions)[mask]
                        mobile = forces[j, ~mask].astype(float)
                        norms = np.linalg.norm(mobile, axis=1) if criterion == "norm" else abs(mobile)
                        peak = float(norms.max(initial=0))
                        results[i] = Relaxation(xyz, float(energies[j]), forces[j].astype(float),
                                                peak, int(stats[j,0]), int(stats[j,1]), peak <= fmax,
                                                np.flatnonzero(~mask),
                                                None if np.isnan(stress[j]).all() else stress[j])
    return results
