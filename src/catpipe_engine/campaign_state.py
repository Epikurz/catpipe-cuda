"""Non-pickle checkpoints and append-only stage events."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from ._chem import ADS, GRAPH
from .catpipe_output import CatPipeOutput
from .relax import Relaxation
from .workflow import _json_default


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def signature(engine, slab, plan):
    d3 = getattr(engine, "dispersion", None)
    if plan.get("with_D3", True) != (d3 is not None):
        raise ValueError("with_D3 differs from the resident Engine")
    from ._chem.surface_probe import surface_method
    stamp = dict(schema=2, surface_method=surface_method()+"-v2", plan=plan, model=digest(engine.model_path), slab=digest(slab),
                 ads=digest(ADS), graph=digest(GRAPH),
                 dispersion=[d3.xc, d3.damping, d3.backend] if d3 is not None else None)
    if d3 is not None and d3.backend in ("fast", "reference", "cc-d3-fast", "cc-d3-reference"):
        stamp["cc_d3_revision"] = "standard-cn-v1"
    if getattr(engine, "backend", None) == "hpnn2":
        stamp["backend"] = "hpnn2"
    if getattr(engine, "backend", None) == "dpa3":
        stamp.update(backend="dpa3", dpa3_head=engine.head)
    return stamp


def read(path):
    return path.exists() and json.loads(path.read_text())


def preserve(folder):
    if folder.exists():
        folder.rename(folder.with_name(folder.name + ".partial-" + uuid4().hex[:10]))


def save_pool(folder, out):
    """Keep equivalent members, raw forces and active masks for later pairing."""
    path = folder/"pool.npz"
    first = out.frames[0]
    masks = np.ones((len(out.results), len(first)), dtype=bool)
    for i, result in enumerate(out.results):
        if result.active_indices is not None:
            masks[i] = False
            masks[i, result.active_indices] = True
    from .roles import selected
    meta = dict(ads_indices=[selected(a) for a in out.frames], indices=out.indices, members=out.members, labels=out.labels,
                scalars=[[r.energy, r.fmax, r.steps, r.evaluations, r.converged] for r in out.results])
    np.savez(path, meta=json.dumps(meta, default=_json_default, allow_nan=False),
             numbers=first.numbers, cell=first.cell.array, pbc=first.pbc, masks=masks,
             positions=np.stack([r.positions for r in out.results]),
             forces=np.stack([r.forces for r in out.results]))
    return digest(path)


def load_pool(folder, checksum):
    from ase import Atoms
    path = folder/"pool.npz"
    if digest(path) != checksum:
        raise ValueError(f"Invalid species checkpoint {folder}")
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["meta"].item())
        base = Atoms(numbers=data["numbers"], cell=data["cell"], pbc=data["pbc"])
        frames, results = [], []
        for xyz, forces, mask, scalars in zip(data["positions"], data["forces"], data["masks"],
                                             meta["scalars"], strict=True):
            a = base.copy()
            a.positions[:] = xyz
            if "ads_indices" in meta:
                from .roles import mark
                ids = meta["ads_indices"][len(frames)]
                if ids is not None:
                    mark(a, ids)
            frames.append(a)
            results.append(Relaxation(xyz, scalars[0], forces, *scalars[1:], np.flatnonzero(mask)))
    return CatPipeOutput(frames, results, meta["indices"], {},
                         members={int(k):v for k,v in meta["members"].items()},
                         labels={int(k):v for k,v in meta["labels"].items()})


class Events:
    def __init__(self, root):
        self.root = root
        self.start = perf_counter()

    def __call__(self, event, **data):
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        elapsed = round(perf_counter() - self.start, 4)
        record = dict(time=now, elapsed_s=elapsed, event=event, **data)
        line = json.dumps(record, allow_nan=False, default=_json_default, ensure_ascii=False)
        text = f"[{now}] [{elapsed:.2f}s] {event} " + " ".join(f"{k}={v}" for k,v in data.items())
        with (self.root/"pipeline.jsonl").open("a") as f:
            print(line, file=f)
        with (self.root/"pipeline.log").open("a") as f:
            print(text, file=f)
        print(text, flush=True)

def trim_cuda(engine):
    """Bound retained graph pools between chemically different tasks."""
    import torch
    device = getattr(engine, "device", None)
    if getattr(device, "type", None) != "cuda":
        return {}
    with torch.cuda.device(device):
        reserved = torch.cuda.memory_reserved(device)
        free, total = torch.cuda.mem_get_info(device)
        peak = torch.cuda.max_memory_reserved(device)
        if reserved > total // 3 or free < total // 3:
            engine.clear_solver_cache()
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        return dict(peak_reserved_MiB=round(peak / 2**20),
                    retained_MiB=round(torch.cuda.memory_reserved(device) / 2**20))
