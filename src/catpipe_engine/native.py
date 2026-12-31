"""Build and bind the LibTorch graph driver and CUDA relaxation kernels."""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter
import weakref

import torch


def _compile(source, command, compiler):
    src = Path(__file__).with_name("opt") / source
    key = hashlib.sha256(src.read_bytes() + repr((compiler, command, torch.__version__)).encode())
    if source in ("neb.cu", "dimer.cu"):
        key.update(src.with_name("motion.cuh").read_bytes())
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home()/".cache") / "catpipe-engine"
    cache = cache.expanduser().resolve()
    target = cache / f"{src.stem}-{key.hexdigest()[:20]}.so"
    if not target.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            output = Path(tmp) / target.name
            proc = subprocess.run([compiler, "-std=c++17", "-O3", "--shared", str(src),
                                   *command, "-o", str(output)], capture_output=True, text=True)
            if proc.returncode:
                raise RuntimeError(f"Cannot compile {source}\n{proc.stderr[-4000:]}")
            os.replace(output, target)
    return ct.CDLL(str(target))


@lru_cache(None)
def libraries(capability, *, graph=True):
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("GPU relaxation needs nvcc and a C++17 compiler on PATH")
    major, minor = capability
    kernels = _compile("lbfgs.cu", ["-Xcompiler=-fPIC", f"-arch=sm_{major}{minor}"], nvcc)
    p, i, f = ct.c_void_p, ct.c_int, ct.c_float
    driver = None
    if graph:
        cuda = Path(nvcc).resolve().parents[1]
        torch_dir = Path(torch.__file__).parent
        abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
        driver = _compile("driver.cpp", [
            "-fPIC", f"-D_GLIBCXX_USE_CXX11_ABI={abi}", f"-I{torch_dir}/include",
            f"-I{cuda}/include", f"-L{torch_dir}/lib", "-ltorch_cuda", "-lc10",
            f"-L{cuda}/lib64", "-lcudart"], os.getenv("CXX", "g++"))
        driver.begin_graph.argtypes = [ct.POINTER(p)]
        driver.end_graph.argtypes = driver.release_graph.argtypes = [p]
        driver.solve.argtypes = [p,p,p,i,i,i,ct.POINTER(i)]
        for fn in (driver.begin_graph, driver.end_graph, driver.release_graph, driver.solve):
            fn.restype = ct.c_char_p
    kernels.build_opt_edges.argtypes = kernels.build_edges.argtypes = [p,i,i,i,i,f] + [p]*6
    kernels.update.argtypes = [p]+[i]*6+[f]*3+[p]*21
    return driver, kernels


def check(error):
    if error:
        raise RuntimeError(error.decode() if isinstance(error, bytes) else f"CUDA error {error}")


class _Graph:
    """Keep captured addresses (including scratch buffers in step) alive until release."""

    def __init__(self, driver, step, reset, status, inputs, outputs):
        self.driver, self.step, self.reset = driver, step, reset
        self.status, self.inputs, self.outputs = status, inputs, outputs
        self.handle = ct.c_void_p()
        for _ in range(3):
            reset()
            step()
        reset()
        self.release = weakref.finalize(self, driver.release_graph, self.handle)
        try:
            check(driver.begin_graph(ct.byref(self.handle)))
            try:
                step()
            finally:
                check(driver.end_graph(self.handle))
        except BaseException:
            self.release()
            raise

    def solve(self, stream, tasks, interval, limit):
        iterations = ct.c_int()
        stream.synchronize()
        start = perf_counter()
        check(self.driver.solve(self.handle, stream.cuda_stream, self.status.data_ptr(),
                                tasks, interval, limit, ct.byref(iterations)))
        return iterations.value, perf_counter() - start


def run_graph(driver, step, reset, stream, status, tasks, interval, limit):
    graph = _Graph(driver, step, reset, status, (), ())
    try:
        return graph.solve(stream, tasks, interval, limit)
    finally:
        check(graph.release())


def solve_cached(engine, controls, driver, step, reset, stream, status, tasks, interval,
                 limit, inputs, outputs):
    if engine.backend in ("turbomace","eqv2","dpa3"):
        # Dynamic edges and D3 cannot be captured. Keep native solver state
        # on CUDA and stop before another potentially expensive force call.
        reset()
        stream.synchronize()
        start = perf_counter()
        for count in range(1, limit + 1):
            step()
            done, overflow, invalid = status[:3].tolist()
            if done >= tasks or overflow or invalid:
                break
        return count, perf_counter() - start, False
    cache = engine._solver_cache
    if not engine.solver_cache_size:
        return (*run_graph(driver, step, reset, stream, status, tasks, interval, limit), False)
    signature = tuple((t.shape, t.stride(), t.dtype, t.device) for t in inputs)
    d3 = engine.dispersion
    key = (controls, signature, stream.cuda_stream, engine.model,
           (d3, d3.xc, d3.damping, d3.table.data_ptr()) if d3 else None)
    graph = cache.pop(key, None)
    hit = graph is not None
    if hit:
        for dst, src in zip(graph.inputs, inputs, strict=True):
            dst.copy_(src)
        graph.reset()
    else:
        while len(cache) >= engine.solver_cache_size:
            check(cache.pop(next(iter(cache))).release())
        graph = _Graph(driver, step, reset, status, inputs, outputs)
    result = graph.solve(stream, tasks, interval, limit)
    if hit:
        status.copy_(graph.status)
        for dst, src in zip(outputs, graph.outputs, strict=True):
            dst.copy_(src)
    cache[key] = graph
    return (*result, hit)


@lru_cache(None)
def dimer_library(capability):
    major, minor = capability
    lib = _compile("dimer.cu", ["-Xcompiler=-fPIC", f"-arch=sm_{major}{minor}"],
                   shutil.which("nvcc"))
    lib.state_bytes.argtypes = []
    lib.dimer_step.argtypes = ([ct.c_void_p] + [ct.c_int]*8 + [ct.c_double]*9
                               + [ct.c_void_p]*16)
    return lib


@lru_cache(None)
def neb_library(capability):
    major, minor = capability
    lib = _compile("neb.cu", ["-Xcompiler=-fPIC", f"-arch=sm_{major}{minor}"],
                   shutil.which("nvcc"))
    lib.idpp_force.argtypes = [ct.c_void_p] + [ct.c_int]*3 + [ct.c_void_p]*6
    lib.neb_step.argtypes = ([ct.c_void_p] + [ct.c_int]*6 + [ct.c_double]*6
                             + [ct.c_int, ct.c_double] + [ct.c_void_p]*10)
    return lib
