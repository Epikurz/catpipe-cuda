"""CUDA Graph queue for independent saddle searches with dynamic slot refill."""
import numpy as np
import torch

from . import batch_policy
from .constraints import height_limit
from .dimer import _validate, _prepare, _result_structure, DimerResult
from .motion import motion
from .frequency import _batch_limit
from .native import libraries, dimer_library, check, solve_cached
from .relax import _ptrs, _queue_predictor


def _solve(engine, batch, initial, modes, fixed, slots, memory, steps, rot_max,
           controls, width, interval, stream):
    dev = initial.device
    capability = torch.cuda.get_device_capability(dev)
    driver, kernels = libraries(capability, graph=engine.backend != "dpa3")
    lib = dimer_library(capability)
    tasks, n = initial.shape[:2]
    size = slots*n
    bound = tasks*(steps+1)*(2+2*rot_max)
    if bound >= 2**31 - interval or slots*n*width >= 2**31:
        raise ValueError("Dimer queue exceeds index limits, split the tasks")
    indices = torch.arange(slots, device=dev)
    ids = indices.clone()
    start = initial[:slots].reshape(size, 3).float()  # dimer_step writes float3
    coords = start.clone()
    status = torch.zeros(4, dtype=torch.int32, device=dev)
    state = status.new_empty((slots, lib.state_bytes()), dtype=torch.uint8)
    work = initial.new_empty(size*(8+2*memory), 3)
    scalars = initial.new_empty(slots, 2*memory)
    final = [torch.empty_like(initial) for _ in range(3)]
    history = initial.new_zeros(tasks, steps+1, 8)
    completed = status.new_empty(tasks)
    predict = _queue_predictor(engine, batch, ids, coords, status, width, stream, kernels, refill=True)

    def reset():
        ids.copy_(indices)
        coords.copy_(start)
        state.zero_()
        status.zero_()
        status[3].fill_(slots)

    def step():
        energy, forces = predict()
        check(lib.dimer_step(stream.cuda_stream, slots, tasks, n, memory, steps, rot_max,
                             *controls, *_ptrs(ids, status, initial, modes, fixed, coords,
                                               energy, forces, state, work, scalars, *final,
                                               history, completed)))

    with torch.jit.optimized_execution(False):
        key = ("dimer", tasks, n, slots, memory, steps, rot_max, controls, width)
        replays, seconds, hit = solve_cached(
            engine, key, driver, step, reset, stream, status, tasks, interval, bound,
            (initial, modes, fixed, start, *predict.inputs), (*final, history, completed))
    done, overflow, invalid, _ = status.tolist()
    engine.last_dimer.append(dict(tasks=tasks, atoms=n, slots=slots, width=width,
                                  replays=replays, native_s=seconds, graph_hit=hit, overflow=overflow))
    if overflow:
        return overflow
    if invalid or done != tasks:
        raise FloatingPointError("Coincident atoms or nonfinite Dimer calculation")
    return [v.cpu().numpy() for v in (*final, history, completed)]


@torch.inference_mode(False)
@torch.enable_grad()
def dimer_batch(engine, structures, modes, *, fixed_indices=(), active_indices=None,
                fix_below=None, max_height_to_fix=None, fix_mode=None,
                dr=.005, rot_max=4, fn_min=.01, fn_max=1., fmax=.03, steps=300,
                maxstep=.1, alpha=50., memory=10, batch_size=None, check_interval=4,
                neighbor_capacity=64, fast_rotation=False, optimizer="lbfgs", dt=.1, dtmax=.12, damping=.1):
    """Run a queue of CUDA Dimers. Preserve ordering, constraints and center forces."""
    _validate(rot_max, steps, memory, dr, fn_min, fn_max, fmax, maxstep, alpha)
    dev = engine.solver_device
    if dev.type != "cuda" or not engine.solver_fp32 or torch.is_autocast_enabled():
        raise ValueError("Native Dimer requires a float32 CUDA model without autocast")
    capacity = engine.batch_size if batch_size is None else batch_size
    for k in (1 if capacity == "auto" else capacity, check_interval, neighbor_capacity):
        if type(k) is not int or not 1 <= k <= 2**20:
            raise ValueError("Invalid batch size, check interval or neighbor capacity")
    if max(rot_max, steps, memory) > 10**6:
        raise ValueError("Dimer limits too large")
    frames, modes = list(structures), list(modes)
    if len(frames) != len(modes):
        raise ValueError("Each structure needs one Dimer mode")
    groups = {}
    height = height_limit(fix_below, max_height_to_fix, fix_mode)
    fixed_indices = list(fixed_indices)
    if active_indices is not None:
        active_indices = list(active_indices)
    for i, a in enumerate(frames):
        n = len(a.numbers)
        if not 1 <= n <= 1024:
            raise ValueError("Native Dimer supports 1 to 1024 atoms per frame")
        groups.setdefault(None if getattr(engine, "mixed_search", False) else n, []).append(i)
    results = [None]*len(frames)
    method = motion(optimizer, dt, dtmax, damping)
    if optimizer != "lbfgs":
        memory = 0
    if type(fast_rotation) is not bool:
        raise ValueError("fast_rotation must be boolean")
    controls = (method, fast_rotation, dt, dtmax, damping, dr, fn_min, fn_max, fmax, maxstep, alpha)
    engine.last_dimer = []
    with torch.cuda.device(dev):
        stream = engine._solver_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for indices in groups.values():
                prepared = [_prepare(frames[i], modes[i], active_indices, fixed_indices, height)
                            for i in indices]
                xyz, axes, masks, active = zip(*prepared)
                batch = engine.prepare_batch(frames[i] for i in indices)
                if not torch.isfinite(batch.positions).all():
                    raise ValueError("Nonfinite positions")
                n = max(batch.counts)
                inputs = []
                for values, fill in ((xyz, 0.), (axes, 0.), (masks, True)):
                    padded = np.full((len(values), n, *values[0].shape[1:]), fill)
                    for j, value in enumerate(values):
                        padded[j, :len(value)] = value
                    inputs.append(torch.as_tensor(padded, device=dev))
                width = neighbor_capacity
                while True:
                    if capacity == "auto":
                        free, _ = torch.cuda.mem_get_info(dev)
                        slots = _batch_limit(n, width, len(indices), free)
                    else:
                        slots = min(len(indices), capacity)
                    def solve(count):
                        return _solve(engine, batch, *inputs, count, memory, steps, rot_max,
                                      controls, width, check_interval, stream)

                    output, _ = batch_policy.retry(engine, ("dimer", n, width), slots, solve)
                    if not isinstance(output, int):
                        break
                    width = max(width*2, output)
                centers, forces, directions, rows, counts = output
                for j, i in enumerate(indices):
                    history = [dict(step=k, energy=float(r[0]), fmax=float(r[1]),
                                    curvature=float(r[2]), rotational_force=float(r[3]),
                                    rotations=int(r[4]), evaluations=int(r[5]),
                                    interpolated=bool(r[7]))
                               for k, r in enumerate(rows[j, :counts[j]+1])]
                    last = history[-1]
                    status = {1: "converged", 2: "step_limit", 3: "stalled"}[
                        int(rows[j, counts[j], 6])]
                    length = len(masks[j])
                    structure = _result_structure(frames[i], centers[j,:length], masks[j])
                    results[i] = DimerResult(structure, last["energy"], forces[j,:length], directions[j,:length],
                                             last["curvature"], last["fmax"], last["step"],
                                             last["evaluations"], status == "converged",
                                             status, history, active[j])
    return results
