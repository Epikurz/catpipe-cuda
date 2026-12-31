"""LASP-D3 dispersion on the current PyTorch CUDA stream."""
import ctypes as ct
import gzip
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch

_SOURCE = Path(__file__).with_name("cuda")
_XC = ("pbe", "pbe0", "b3lyp", "blyp", "bp86", "revpbe")
_DAMPING = ("zero", "bj")
CUTOFF = 46.4758 * 0.52917726  # Preserve the original radius in Angstrom


def _library(device, backend="reference"):
    return _build(torch.cuda.get_device_capability(device), backend)


def _build(capability, backend):
    major, minor = capability
    flags = ["-std=c++17", "-O3", f"-arch=sm_{major}{minor}", "-Xcompiler=-fPIC", "--shared"]
    if backend == "fast":
        flags.append("-DD3_FAST")
    key = hashlib.sha256(repr(flags).encode())
    for name in ("batch.cu", "kernels.cuh", "d3_types.h"):
        key.update((_SOURCE / name).read_bytes())
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    cache = base.expanduser().resolve() / "catpipe-engine"
    target = cache / f"d3-{key.hexdigest()[:20]}.so"
    if not target.exists():
        nvcc = shutil.which("nvcc")
        if not nvcc:
            raise RuntimeError("Put nvcc on PATH to compile batched D3 on first use")
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            output = Path(tmp) / "d3.so"
            proc = subprocess.run([nvcc, *flags, "batch.cu", "-o", str(output)],
                                  cwd=_SOURCE, capture_output=True, text=True)
            if proc.returncode:
                raise RuntimeError(f"D3 build failed\n{proc.stderr[-4000:]}")
            os.replace(output, target)
    lib = ct.CDLL(str(target))
    lib.workspace_bytes.argtypes = [ct.c_int, ct.c_int]
    lib.workspace_bytes.restype = ct.c_size_t
    lib.batch_d3.argtypes = [ct.c_void_p] + [ct.c_int]*4 + [ct.c_void_p]*15
    lib.batch_d3.restype = ct.c_int
    return lib


class Dispersion:
    def __init__(self, device, xc, damping, backend="fast"):
        if device.type != "cuda":
            raise ValueError("D3 requires CUDA")
        if xc.lower() not in _XC or damping.lower() not in _DAMPING:
            raise ValueError(f"Expected xc in {_XC} and damping in {_DAMPING}")
        self.xc = _XC.index(xc.lower())
        self.damping = _DAMPING.index(damping.lower())
        if backend not in ("fast", "reference"):
            raise ValueError("d3_backend must be fast or reference")
        self.backend = backend
        path = os.getenv("CATPIPE_D3_TABLE")
        if not path:
            raise FileNotFoundError("Set CATPIPE_D3_TABLE to your external parameters.f32.gz for native D3")
        with gzip.open(Path(path).expanduser(), "rb") as f:
            raw = f.read(4 * (95*95*76 + 2*95) + 1)
        if hashlib.sha256(raw).hexdigest() != "3cc71366ce0589e0f2aa86db162aeff4852744af505ebd3fecd8a8311da18ed9":
            raise ValueError("Unexpected native D3 parameters. Check CATPIPE_D3_TABLE.")
        self.lib = _library(device, backend)
        if len(raw) != 4 * (95*95*76 + 2*95):
            raise ValueError("Invalid D3 table")
        self.table = torch.frombuffer(bytearray(raw), dtype=torch.float32).to(device)

    def __call__(self, layout, positions, *, with_stress=True):
        # All sizes and indices are derived from the private, validated layout.
        n, b = positions.size(0), layout.cell.size(0)
        dev = self.table.device
        space = torch.empty(self.lib.workspace_bytes(n, b), device=dev, dtype=torch.uint8)
        work = torch.empty(23*n, device=dev, dtype=torch.float32)
        energy = work.new_empty(n)
        forces = work.new_empty(n, 3)
        stress = work.new_empty(b, 3, 3) if with_stress else None
        total = torch.empty(b, device=dev, dtype=torch.float64)
        wrapped = total.new_empty(n, 3)
        cell = layout.d3_cell if hasattr(layout, "d3_cell") else layout.cell
        inv = layout.d3_inv if hasattr(layout, "d3_inv") else layout.inv
        arrays = (space, self.table, work, layout.ptr, layout.frame, layout.z,
                  positions.double().contiguous(), cell.double().contiguous(),
                  layout.bias, energy, forces, stress, inv.double().contiguous(), wrapped, total)
        code = self.lib.batch_d3(torch.cuda.current_stream(dev).cuda_stream, n, b,
                                 self.xc, self.damping, *(a.data_ptr() if a is not None else None for a in arrays))
        if code:
            raise RuntimeError(f"CUDA D3 kernel launch failed ({code})")
        return total, forces, stress
