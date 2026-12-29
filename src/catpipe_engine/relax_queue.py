"""Bounded sharing of ordered geometry relaxations between independent jobs."""
from dataclasses import dataclass
from functools import wraps
from time import perf_counter

from .ordering import optimize_ordered


@dataclass
class RelaxRequest:
    name: str
    frames: list
    orders: list
    options: dict


def individual_relaxations(engine, task):
    """Run FS batches locally and pass CPU pairing requests to the scheduler."""
    answer = None
    while True:
        try:
            req = task.send(answer)
        except StopIteration as done:
            return done.value
        if isinstance(req, RelaxRequest):
            answer = relax_one(engine, req)
        else:
            answer = yield req


def relax_one(engine, req):
    start = perf_counter()
    values = optimize_ordered(engine, req.frames, req.orders, req.options)
    return values, perf_counter()-start


def relax_stage(fn):
    """Keep the synchronous API, exposing the generator only to a campaign."""
    @wraps(fn)
    def run(engine, *args, _defer_relax=False, **kwargs):
        task = fn(engine, *args, **kwargs)
        if _defer_relax:
            return task
        answer = None
        while True:
            try:
                req = task.send(answer)
            except StopIteration as done:
                return done.value
            answer = relax_one(engine, req)
    return run


def relax_batches(engine, pending, emit, stage):
    """Combine equal optimizer settings. Map each input constraint before batching."""
    groups = {}
    for i, (_, req) in enumerate(pending):
        key = tuple((name, tuple(value) if name in ("fixed_indices", "active_indices")
                     and isinstance(value, list) else value)
                    for name, value in sorted(req.options.items()))
        try:
            hash(key)
        except TypeError:
            key = i  # array-valued or custom options stay private
        groups.setdefault(key, []).append(i)
    replies = [None]*len(pending)
    for ids in groups.values():
        requests = [pending[i][1] for i in ids]
        frames = [a for req in requests for a in req.frames]
        orders = [order for req in requests for order in req.orders]
        jobs = [r.name for r in requests]
        emit("relax_start", stage=stage, jobs=jobs, frames=len(frames))
        start = perf_counter()
        try:
            values = optimize_ordered(engine, frames, orders, requests[0].options)
        except Exception as exc:
            # Split a failed batch so that a single invalid structure cannot
            # invalidate the other reactions. No output has been written yet.
            emit("relax_error", stage=stage, jobs=jobs, frames=len(frames),
                 seconds=perf_counter()-start, split=len(ids)>1, error=str(exc))
            if len(ids) == 1:
                replies[ids[0]] = exc
            else:
                for i in ids:
                    replies[i] = relax_batches(engine, [pending[i]], emit, stage)[0]
            continue
        elapsed = perf_counter()-start
        emit("relax_batch", stage=stage, jobs=jobs,
             frames=len(frames), seconds=elapsed)
        offset = 0
        for i, req in zip(ids, requests, strict=True):
            stop = offset + len(req.frames)
            replies[i] = values[offset:stop], elapsed*len(req.frames)/max(1,len(frames))
            offset = stop
    return replies
