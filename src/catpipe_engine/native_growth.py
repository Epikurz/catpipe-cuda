"""Capture HPNN, optional D3 and the constrained Langevin step in one graph."""
import ctypes as ct
from functools import lru_cache
import shutil

import torch

from .native import _compile, libraries, run_graph, check
from .relax import _ptrs, _queue_predictor


@lru_cache(None)
def _library(capability):
    major, minor = capability
    lib = _compile("growth.cu", ["-Xcompiler=-fPIC", f"-arch=sm_{major}{minor}"],
                   shutil.which("nvcc"))
    p = ct.c_void_p
    lib.growth_step.argtypes = [p]+[ct.c_int]*5+[ct.c_uint64]+[ct.c_double]*3+[p]*12
    return lib


@torch.inference_mode(False)
@torch.enable_grad()
def integrate(engine, atoms, x, v, params, normal, target, dt, decay, kt, radial, vertical, stride, seed):
    dev = engine.model.z_emb.weight.device
    if dev.type != "cuda":
        raise ValueError("CUDA required for native growth")
    replicas, n, _ = v.shape
    count = len(target)
    if n > 1024 or max(count, stride, replicas*n*128) >= 2**31-128:
        raise ValueError("Native growth size limit exceeded")
    with torch.cuda.device(dev):
        stream = engine._solver_stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.jit.optimized_execution(False):
            cap = torch.cuda.get_device_capability(dev)
            driver, kernels = libraries(cap)
            lib = _library(cap)
            batch = engine.prepare_batch([atoms]*replicas)
            pos = batch.positions.clone()
            if pos.dtype != torch.float32:
                raise ValueError("Native growth requires float32 HPNN coordinates")
            start, initial_v, coeff, axis, path = [
                torch.as_tensor(a, device=dev, dtype=torch.float64).contiguous()
                for a in (x, v, params, normal, target)]
            coords = torch.empty_like(initial_v)
            vel = torch.empty_like(initial_v)
            ids = torch.arange(replicas, device=dev)
            status = ids.new_zeros(4, dtype=torch.int32)
            steps = status.new_zeros(replicas)
            rows = start.new_empty(replicas, count, 3)
            frames = start.new_empty(replicas, 2+(count-2)//stride, n, 3)

            def reset():
                steps.zero_()
                status.zero_()
                coords.copy_(start)
                pos.copy_(coords.view(-1, 3))
                vel.copy_(initial_v)

            def step():
                energy, forces = predict()
                if energy.dtype != torch.float64 or forces.dtype != torch.float32:
                    raise TypeError("Unexpected HPNN output type")
                energy, forces = energy.contiguous(), forces.contiguous()
                check(lib.growth_step(stream.cuda_stream, replicas, n, count, stride, 2 if vertical else int(radial),
                                      seed, dt, decay, kt, *_ptrs(status, steps, coeff, axis,
                                      path, coords, vel, pos, energy,
                                      forces, rows, frames)))

            width = 64
            while True:
                predict = _queue_predictor(engine, batch, ids, pos, status, width, stream, kernels)
                run_graph(driver, step, reset, stream, status, replicas, min(count, 64), count)
                done, overflow, invalid, _ = status.tolist()
                if overflow:
                    width = max(width*2, overflow)
                    if replicas*n*width >= 2**31:
                        raise ValueError("Too many neighbors")
                    continue
                if invalid or done != replicas:
                    raise FloatingPointError("Invalid CUDA trajectory or constraint failure")
                return rows.cpu().numpy(), frames.cpu().numpy()
