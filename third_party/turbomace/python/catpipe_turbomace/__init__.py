# Modified by CatPipe CUDA for private, source-built inference.
import atexit as _atexit
import sys as _sys

from ._openmp import share_torch_openmp as _share_torch_openmp

_share_torch_openmp()  # before anything loads _core

from ._cuda_alloc import set_cuda_allocator
from ._graph_version import next_graph_version
from ._warn import TurboMACEWarning
from .model import Graph, TurboMACE, load
from .program import Program

def _drain_nvrtc():
    """Wait for NVRTC compiles still running on background threads (CUDA first-call prefetch): one running when the
    process exits crashes or spins in libnvrtc, whose statics are destroyed before the extension's."""
    core = _sys.modules.get("catpipe_turbomace._core")
    drain = getattr(core, "_nvrtc_drain", None)
    if drain is not None:
        drain()


_atexit.register(_drain_nvrtc)

__version__ = "0.1.1"
