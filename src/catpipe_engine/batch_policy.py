"""HPNN2 batch limits scoped to a loaded engine and solver shape."""
import gc
import logging

import torch


def enabled(engine):
    return getattr(engine, "backend", None) == "hpnn2" and not getattr(engine, "_tuning", False)


def oom(exc):
    return isinstance(exc, torch.cuda.OutOfMemoryError) or str(exc).lower().startswith(
        ("cuda out of memory", "cuda error: out of memory"))


def release(engine):
    engine.clear_solver_cache()
    gc.collect()
    with torch.cuda.device(engine.device):
        torch.cuda.empty_cache()


def limit(engine, key, size):
    if not enabled(engine):
        return size
    size = min(size, getattr(engine, "_oom_limits", {}).get(key, size))
    per_atom = getattr(engine, "_batch_bytes", {}).get(key[0])
    if per_atom and size > 1:
        free, total = torch.cuda.mem_get_info(engine.device)
        # Do not count reserved graph pools as reusable memory.
        size = min(size, max(1, (free - total // 5) // (per_atom * key[1])))
    return size


def remember(engine, key, size):
    if enabled(engine):
        if not hasattr(engine, "_oom_limits"):
            engine._oom_limits = {}
        engine._oom_limits[key] = min(size, engine._oom_limits.get(key, size))


def retry(engine, key, size, solve):
    size = limit(engine, key, size)
    while True:
        try:
            return solve(size), size
        except RuntimeError as exc:
            if not enabled(engine) or not oom(exc) or size <= 1:
                raise
        size //= 2
        remember(engine, key, size)
        logging.getLogger(__name__).warning("CUDA OOM in %s, retrying batch %d", key[0], size)
        release(engine)
