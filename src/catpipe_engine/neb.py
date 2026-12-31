"""Fixed-cell CUDA climbing-image nudged elastic band."""
from dataclasses import dataclass, field

import numpy as np
import torch

from . import batch_policy
from .dimer import _result_structure
from .frequency import _batch_limit
from .constraints import selection
from .path import PreparedPath
from .motion import motion
from .native import check, libraries, neb_library, run_graph, solve_cached
from .relax import _ptrs, _queue_predictor


@dataclass
class NEBResult:
    images: list
    energies: np.ndarray
    forces: np.ndarray         # raw internal image forces
    neb_forces: np.ndarray     # projected internal image forces
    tangents: np.ndarray       # normalized internal image tangents
    active_indices: np.ndarray
    steps: int
    fmax: float
    status: str
    climbing_index: int | None
    history: list
    preparation: PreparedPath | None = None
    insertions: list = field(default_factory=list)
    profile: dict = field(default_factory=dict)
    segments: list = field(default_factory=list)

    @property
    def total_steps(self):
        return self.steps + sum(s.steps for s in self.segments)

    @property
    def converged(self):
        return self.status == "converged"

    @property
    def peak_index(self):
        return int(np.argmax(self.energies))

    @property
    def barrier(self):
        return float(self.energies.max()-self.energies[0])

    @property
    def reverse_barrier(self):
        return float(self.energies.max()-self.energies[-1])

    @property
    def mode(self):
        return None if self.climbing_index is None else self.tangents[self.climbing_index-1]


def _band(initial, final, n_images, fixed_indices, active_indices, mic, fix_below=None):
    frames = list(initial) if final is None else [initial, final]
    if final is None and len(frames) < 3:
        raise ValueError("Supply two endpoints or an explicit band of at least three images")
    if final is None and n_images is not None:
        raise ValueError("n_images is only for endpoint interpolation")
    first = frames[0]
    n = len(first.numbers)
    pbc = np.broadcast_to(first.pbc, (3,))
    cell = np.asarray(first.cell, dtype=float)
    if not 1 <= n <= 1024 or cell.shape != (3, 3) or not np.isfinite(cell).all():
        raise ValueError("Expected 1 to 1024 atoms and a finite cell")
    fixed_indices = list(fixed_indices)
    if active_indices is not None:
        active_indices = list(active_indices)
    path = []
    for a in frames:
        if (not np.array_equal(a.numbers, first.numbers)
                or not np.array_equal(np.broadcast_to(a.pbc, (3,)), pbc)
                or not np.allclose(a.cell, cell, rtol=0., atol=1e-7)):
            raise ValueError("NEB requires matching atom order, PBC and cell")
        mask, _ = selection(a, fixed_indices, active_indices, fix_below, reference=first)
        x = np.array(a.positions, dtype=float, copy=True)
        if x.shape != (n, 3) or not np.isfinite(x).all():
            raise ValueError("Invalid NEB positions")
        if not path:
            fixed = mask
        else:
            if not np.array_equal(fixed, mask):
                raise ValueError("Inconsistent fixed atoms across images")
            if mic and pbc.any():
                if np.array_equal(cell, np.diag(np.diag(cell))) and np.all(cell.diagonal()>0):
                    dx = x-path[-1]
                    x -= np.rint(dx/cell.diagonal())*pbc*cell.diagonal()
                else:
                    from ase.geometry import find_mic
                    x = path[-1]+find_mic(x-path[-1], cell, pbc)[0]
            if not np.allclose(x[fixed], path[0][fixed], rtol=0., atol=1e-6):
                raise ValueError("Fixed atoms must coincide across images")
            x[fixed] = path[0][fixed]
            if np.linalg.norm(x-path[-1]) < 1e-9:
                raise ValueError("Coincident adjacent NEB images")
        path.append(x)
    if final is not None:
        m = 5 if n_images is None else n_images
        if type(m) is not int or not 1 <= m <= 10000:
            raise ValueError("n_images must be a positive integer up to 10000")
        path = np.linspace(*path, m+2)
    return first, np.stack(path), fixed


def _capacity(n, width, paths, images, free_bytes):
    """Size joint batches by padded neighbors and available device memory."""
    total = paths*images
    if paths==1:
        return _batch_limit(n,width,total,free_bytes)
    slots = n*((width+15)//16*16)
    # Up to three 3-image bands for a 144-atom slab. Reserve half the
    # available memory, as for the finite-difference batch estimator.
    limit = max(1,min(total,144*64*9//slots,free_bytes//(2*slots*24*1024)))
    chunks = (total+limit-1)//limit
    return (total+chunks-1)//chunks


def _solve(engine, batch, path, fixed, endpoints, width, capacity, stream, steps, delay,
           spring, fmax, dt, dtmax, maxstep, interval, method, damping, *, idpp=None, refine_every=0, spacing=0.):
    dev = engine.solver_device
    capability = torch.cuda.get_device_capability(dev)
    driver, kernels = libraries(capability, graph=engine.backend != "dpa3")
    lib = neb_library(capability)
    paths = len(path) if path.ndim == 4 else 1
    m, n = path.shape[-3]-2, path.shape[-2]
    total = paths*m
    if capacity*n*width >= 2**31:
        raise ValueError("Reduce NEB batch size or neighbor capacity")
    initial = torch.tensor(path, device=dev, dtype=torch.float64).contiguous()
    mask = torch.tensor(fixed, device=dev)
    x = initial.clone()
    coords = batch.positions.new_empty((total*n, 3)) if idpp is None else None
    energies = initial.new_zeros(paths, m+2)
    energies[:, [0,-1]] = torch.as_tensor(endpoints, device=dev, dtype=initial.dtype)
    forces = torch.empty((total*n, 3), device=dev, dtype=torch.float32)
    tangent, effective, velocity = (initial.new_empty(paths,m,n,3) for _ in range(3))
    state = initial.new_zeros(paths,4)
    status = torch.zeros(5*(paths+1 if paths>1 else 1), dtype=torch.int32, device=dev)
    history = initial.new_empty(paths, steps+1, 4)
    predictors = []
    # Copy internal frames only. Endpoints are never part of the force batch.
    internal = x.view(paths,m+2,n,3)[:,1:-1]
    flat_energy = initial.new_empty(total)
    for i in range(0, total if idpp is None else 0, capacity):
        stop = min(i+capacity, total)
        ids = torch.arange(i, stop, device=dev)
        sl = slice(i*n, stop*n)
        predict = _queue_predictor(engine, batch, ids, coords[sl], status, width, stream, kernels)
        predictors.append((predict, slice(i, stop), sl))

    def reset():
        x.copy_(initial)
        velocity.zero_()
        status.zero_()
        state.zero_()
        state[:,0].fill_(dt)
        state[:,1].fill_(.1)

    def step():
        if idpp is not None:
            targets, geometry = idpp
            check(lib.idpp_force(stream.cuda_stream, n, m, len(geometry)-6,
                                 *_ptrs(x, targets, geometry, energies, forces, status)))
        else:
            coords.view(paths,m,n,3).copy_(internal)
            for predict, es, fs in predictors:
                energy, force = predict()
                flat_energy[es].copy_(energy)
                forces[fs].copy_(force)
            energies[:,1:-1].copy_(flat_energy.view(paths,m))
        check(lib.neb_step(stream.cuda_stream, paths, m, n, steps, delay, method, damping, spring, fmax, dt, dtmax,
                           maxstep, refine_every, spacing, *_ptrs(x, mask, energies, forces, tangent, effective,
                                           velocity, state, history, status)))

    with torch.jit.optimized_execution(False):
        # Keep IDPP outside the native graph after eqv2 inference-mode capture.
        if idpp is not None and getattr(engine, "backend", None) not in ("eqv2","dpa3"):
            replays, seconds = run_graph(driver, step, reset, stream, status, 1, interval, steps+1)
        else:
            key = ("neb", paths, m, n, width, capacity, steps, delay, method, damping, spring,
                   fmax, dt, dtmax, maxstep, refine_every, spacing)
            inputs = tuple(t for predict, _, _ in predictors for t in predict.inputs)
            replays, seconds, hit = solve_cached(
                engine, key, driver, step, reset, stream, status, paths, interval, steps+1,
                (initial, mask, energies, *inputs), (x, energies, forces, effective, tangent, history))
    flags = status.cpu().numpy().reshape(-1,5)
    done, overflow, invalid = map(int, flags[0,:3])
    counts = flags[-paths:,3]
    if idpp is None:
        engine.last_neb.append(dict(paths=paths, images=m, batch_size=capacity, width=width,
                                    replays=replays, native_s=seconds, graph_hit=hit, overflow=overflow,
                                    resize=bool(flags[0,4]), steps=int(counts.max())))
    else:
        engine.last_idpp = dict(native_s=seconds, replays=replays)
    if overflow:
        return overflow
    if invalid or done != paths:
        raise FloatingPointError("Invalid NEB forces, coincident atoms/images or undefined tangent")
    arrays = [t.cpu().numpy() for t in (x.view(paths,m+2,n,3), energies,
              forces.view(paths,m,n,3), effective, tangent, history[:,:int(counts.max())+1])]
    values = [[*(a[k] for a in arrays[:-1]), arrays[-1][k,:count+1]]
              for k,count in enumerate(counts)]
    return values if path.ndim == 4 else values[0]


@torch.inference_mode(False)
@torch.enable_grad()
def neb(engine, initial, final=None, *, n_images=None, fixed_indices=(), active_indices=None,
        fix_below=None, max_height_to_fix=None, fix_mode=None,
        interpolation="linear", mapping="identity", protected_indices=(), min_distance=.6,
        idpp_steps=300, idpp_fmax=.05, idpp_spring=1.,
        dynamic=False, refine_every=15, spacing=.55, max_images=15,
        split_peaks=False, prominence=.05, max_segments=4, segment_steps=60,
        valley_steps=200, valley_fmax=.02,
        mic=True, optimizer="damped", damping=.3, spring=5., climb=True, climb_after=20, fmax=.03, steps=600, dt=.1,
        dtmax=.12, maxstep=.1, batch_size="auto", check_interval=4, neighbor_capacity=64,
        _pairs=None, _isolate=False, _endpoint_energies=None):
    """Optimize a band or interpolate n_images internal images between endpoints."""
    if any(type(k) is not int or not 0 <= k <= 10**6 for k in (steps, climb_after)):
        raise ValueError("steps and climb_after must be nonnegative integers up to 1000000")
    if any(type(k) is not int or not 1 <= k <= 2**20
           for k in (check_interval, neighbor_capacity, 1 if batch_size == "auto" else batch_size)):
        raise ValueError("Invalid check interval, neighbor capacity or batch size")
    if not all(np.isfinite(v) and v>0 for v in (spring, fmax, maxstep, dt, dtmax)) or dt>dtmax:
        raise ValueError("Expected positive FIRE and NEB controls with dt <= dtmax")
    from .adaptive import grow, profile, split
    if (any(type(v) is not int or not 1<=v<=limit for v,limit in
            ((max_images,10000),(refine_every,10**6),(max_segments,10000),
             (segment_steps,10**6),(valley_steps,10**6))) or
            not all(np.isfinite(x) and x>0 for x in (spacing,prominence,valley_fmax))):
        raise ValueError("Invalid adaptive NEB controls")
    method = motion(optimizer, dt, dtmax, damping)
    if optimizer == "lbfgs":
        raise ValueError("Use fire, quickmin, damped or sd with NEB")
    pairs = [(initial, final)] if _pairs is None else _pairs
    results = [None]*len(pairs)
    ready = []
    for index, (start, end) in enumerate(pairs):
        try:
            prepared = engine.prepare_path(
                start, end, n_images=n_images, fixed_indices=fixed_indices, active_indices=active_indices,
                fix_below=fix_below, max_height_to_fix=max_height_to_fix, fix_mode=fix_mode, mic=mic,
                interpolation=interpolation, mapping=mapping, protected_indices=protected_indices,
                min_distance=min_distance, idpp_steps=idpp_steps, idpp_fmax=idpp_fmax, idpp_spring=idpp_spring)
        except ValueError as exc:
            if not _isolate or not str(exc).startswith(("Endpoint collision","Unresolved path collision")):
                raise
            results[index] = ValueError(str(exc))
            continue
        first = prepared.images[0]
        path = np.stack([a.positions for a in prepared.images])
        fixed = np.ones(len(first.numbers), dtype=bool)
        fixed[prepared.active_indices] = False
        ready.append((index, prepared, path, fixed))
    if not ready:
        return results
    paths = len(ready)
    mixed = getattr(engine, "mixed_search", False)
    if paths>1 and (dynamic or any(len(r[2]) != len(path) or
                                   (not mixed and r[2].shape != path.shape) for r in ready)):
        raise ValueError("Parallel NEB requires static bands with equal image and atom counts")
    dev = engine.solver_device
    if dev.type != "cuda" or not engine.solver_fp32 or torch.is_autocast_enabled():
        raise ValueError("Native NEB requires a float32 CUDA model without autocast")
    m = len(path)-2
    if dynamic and m>max_images:
        raise ValueError("Initial band exceeds max_images")
    engine.last_neb = []
    if _endpoint_energies is not None:
        # Auto-TS has already evaluated the relaxed endpoints with this engine.
        endpoints = np.asarray([_endpoint_energies[i] for i, *_ in ready], dtype=float)
        if endpoints.shape != (paths,2) or not np.isfinite(endpoints).all():
            raise ValueError("Invalid relaxed endpoint energies")
    else:
        ends = [p.images[j] for _,p,_,_ in ready for j in (0,-1)]
        end_batch = min(paths, batch_size if batch_size!="auto" else
                        _batch_limit(len(fixed), neighbor_capacity, paths, torch.cuda.mem_get_info(dev)[0]))
        predictions, _ = batch_policy.retry(
            engine, ("neb", max(len(r[3]) for r in ready), neighbor_capacity), end_batch,
            lambda count: engine.calculate_batch(ends, batch_size=count))
        endpoints = np.array([p.energy for p in predictions]).reshape(paths,2)
    if paths>1:
        n = max(len(r[3]) for r in ready)
        path = np.zeros((paths, m+2, n, 3))
        fixed = np.ones((paths, n), dtype=bool)
        for i, (_, _, band, mask) in enumerate(ready):
            path[i, :, :len(mask)] = band
            fixed[i, :len(mask)] = mask
    n = fixed.shape[-1]
    history, insertions = [], []
    elapsed = 0
    delay = climb_after if climb else -1
    width = neighbor_capacity
    with torch.cuda.device(dev):
        stream = engine._solver_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            while True:
                if paths>1:
                    frames = [frame for _,p,_,_ in ready for frame in p.images[1:-1]]
                else:
                    frames = [_result_structure(first, x, fixed) for x in path[1:-1]]
                batch = engine.prepare_batch(frames)
                m = path.shape[-3]-2
                while True:
                    capacity = (_capacity(n, width, paths, m, torch.cuda.mem_get_info(dev)[0])
                                if batch_size == "auto" else min(batch_size, paths*m))
                    def solve(count):
                        return _solve(engine, batch, path, fixed, endpoints, width, count, stream,
                                      steps-elapsed, delay, spring, fmax, dt, dtmax, maxstep,
                                      check_interval, method, damping, spacing=spacing,
                                      refine_every=refine_every if dynamic and m<max_images else 0)

                    out, _ = batch_policy.retry(engine, ("neb", n, width), capacity, solve)
                    if not isinstance(out, int):
                        break
                    width = max(width*2, out)
                if paths>1:
                    break
                xyz, energies, forces, projected, tangents, log = out
                # A resize re-evaluates the same step with a different band.
                history[elapsed:] = _history(log, m, elapsed)
                elapsed = len(history)-1
                if not engine.last_neb[-1]["resize"]:
                    break
                path,event = grow(xyz,spacing,max_images)
                insertions.append(dict(step=elapsed,**event))
                if climb:
                    delay = 0 if history[-1]["climbing_index"] else max(0,climb_after-elapsed)
                # Preserve the unwrapped coordinates and fixed mask across resize.
                checked = engine.prepare_path([_result_structure(first,x,fixed) for x in path],
                    active_indices=prepared.active_indices, mic=False, interpolation="auto",
                    min_distance=min_distance, idpp_steps=idpp_steps, idpp_fmax=idpp_fmax,
                    idpp_spring=idpp_spring)
                path = np.stack([a.positions for a in checked.images])
                insertions[-1]["repair"] = checked.report["interpolation"] == "idpp"
                del batch
    for (index, prepared, _, mask), values in zip(ready, out if paths>1 else [out], strict=True):
        xyz, energies, forces, projected, tangents, log = values
        if len(mask) != xyz.shape[1]:
            xyz, forces, projected, tangents = (v[:, :len(mask)].copy() for v in
                                                (xyz, forces, projected, tangents))
        frames = [_result_structure(prepared.images[0], x, mask) for x in xyz]
        if paths>1:
            history = _history(log, m, 0)
            elapsed = len(history)-1
        peak, ci = history[-1]["fmax"], history[-1]["climbing_index"]
        status = "step_limit" if peak>fmax else "no_interior_peak" if climb and ci is None else "converged"
        result = NEBResult(frames, energies, forces, projected, tangents, np.flatnonzero(~mask),
                           elapsed, peak, status, ci, history, prepared, list(insertions),
                           profile(energies,prominence))
        if split_peaks and result.profile["valleys"]:
            records = engine.last_neb
            try:
                split(engine,result,max_segments,valley_steps,valley_fmax,
                      steps=segment_steps, climb=climb, climb_after=min(climb_after,segment_steps),
                      optimizer=optimizer, damping=damping, spring=spring, fmax=fmax, dt=dt,
                      dtmax=dtmax, maxstep=maxstep, batch_size=batch_size, check_interval=check_interval,
                      neighbor_capacity=neighbor_capacity, min_distance=min_distance, dynamic=dynamic,
                      refine_every=refine_every, spacing=spacing, max_images=max_images, prominence=prominence,
                      idpp_steps=idpp_steps, idpp_fmax=idpp_fmax, idpp_spring=idpp_spring)
            except ValueError as exc:
                if not _isolate or not str(exc).startswith(("Endpoint collision","Unresolved path collision")):
                    raise
                results[index] = ValueError(str(exc))
                continue
            finally:
                engine.last_neb = records
        results[index] = result
    return results if _pairs is not None else results[0]


def _history(log, m, offset):
    return [dict(step=offset+i, images=m, fmax=float(row[0]),
                 peak_index=int(row[1]), climbing_index=int(row[2]) or None,
                 peak_energy=float(row[3])) for i,row in enumerate(log)]
