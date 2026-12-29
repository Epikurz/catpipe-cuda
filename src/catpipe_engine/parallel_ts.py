"""Cooperative reaction cursors. A single thread owns the engine and archives."""
from functools import wraps
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import current_process, get_context
from collections import deque
from typing import NamedTuple
from time import perf_counter


class SharedReply(NamedTuple):
    value: object
    seconds: float


def cooperative(fn):
    """Expose a cursor to the network, run ordinary calls synchronously."""
    @wraps(fn)
    def invoke(engine, *args, _defer=False, **kwargs):
        cursor = fn(engine, *args, **kwargs)
        if _defer:
            return cursor
        reply = None
        while True:
            try:
                initial, final, options = cursor.send(reply)
            except StopIteration as done:
                return done.value
            try:
                reply = engine.auto_ts(initial, final, **options)
            except ValueError as exc:
                reply = exc
    return invoke


def evaluate(engine, requests):
    """Run one guaranteed pair per reaction, grouping compatible CUDA stages."""
    from .auto_ts import _search, _drive
    groups = {}
    for i, (a, b, options) in enumerate(requests):
        opts = dict(options)
        profile = opts.pop("dimer_profile", "classic")
        groups.setdefault(profile, []).append((i, a, b, opts))
    replies = [None] * len(requests)
    for profile, group in groups.items():
        try:
            downhill = len(group)>1 and getattr(engine, "mixed_search", False)
            jobs = [_search(engine, a, b, _group_neb=len(group)>1, _group_downhill=downhill, **opts)
                    for _, a, b, opts in group]
            answers = _drive(engine, jobs, len(group) if len(group)>1 else None, profile, isolate=True)
            for (i, *_), result in zip(group, answers, strict=True):
                replies[i] = result
        except Exception as exc:
            # Never replay an already evaluated prefix against mutable saddle caches.
            for i, *_ in group:
                replies[i] = exc
    return replies


class PairRequest(NamedTuple):
    name: str
    args: tuple


def _pair_cpu(args):
    from .dissociation import _pair
    start = perf_counter()
    return _pair(*args), perf_counter() - start


def schedule(engine, cursors, width, emit, *, stage="fs"):
    # Spawn only on the first submitted pair. Never fork the CUDA context.
    from contextlib import ExitStack
    with ExitStack() as stack:
        _schedule(engine, cursors, width, emit, stage, stack)


def _schedule(engine, cursors, width, emit, stage, stack):
    """Immediately refill retired reactions, preserving priority within each."""
    from .relax_queue import RelaxRequest, relax_batches
    source = iter(cursors)
    live = deque()
    waiting, requests = [], []
    worker = None
    inline = current_process().daemon

    def submit(req):
        nonlocal worker, inline
        if inline:
            return None
        try:
            if worker is None:
                worker = stack.enter_context(ProcessPoolExecutor(
                    max_workers=1, mp_context=get_context("spawn")))
            return worker.submit(_pair_cpu, req.args)
        except (BrokenProcessPool, OSError, RuntimeError) as exc:
            inline = True
            emit("pairing_fallback", reaction=req.name, error=str(exc))
            return None

    def collect(job):
        nonlocal inline
        cursor, future, request = job
        try:
            try:
                result = future.result() if future is not None else _pair_cpu(request.args)
            except BrokenProcessPool as exc:
                # The worker owns neither CUDA nor output files. Replay safely
                # in the parent when the host cannot start a child process.
                inline = True
                emit("pairing_fallback", reaction=request.name, error=str(exc))
                result = _pair_cpu(request.args)
        except Exception as exc:
            result = exc
        else:
            emit("pairing_end", reaction=request.name, pairs=len(result[0]), seconds=result[1])
        try:
            req = cursor.send(result)
        except StopIteration:
            return
        waiting.append(cursor)
        requests.append(req)

    while True:
        pending = []
        job = None
        while len(waiting) + len(pending) < width:
            if job is not None and len(waiting) + len(pending) + 1 == width:
                collect(job)
                job = None
                continue
            if live:
                cursor, reply = live.popleft()
            else:
                cursor = next(source, None)
                if cursor is None:
                    break
                reply = None
            try:
                req = cursor.send(reply)
            except StopIteration:
                continue
            # The next cursor has now prepared its FS. Drain the previous
            # pairing before enqueueing this cursor to preserve TS input order.
            if job is not None:
                collect(job)
                job = None
            if isinstance(req, PairRequest):
                emit("pairing_start", reaction=req.name)
                job = cursor, submit(req), req
                continue
            if isinstance(req, RelaxRequest):
                pending.append((cursor, req))
                continue
            waiting.append(cursor)
            requests.append(req)
        if job is not None:
            collect(job)
        if pending:
            replies = relax_batches(engine, pending, emit, stage)
            live.extend((cursor, result) for (cursor, _), result in zip(pending, replies, strict=True))
            continue
        if not requests:
            return
        start = perf_counter()
        answers = evaluate(engine, requests)
        elapsed = perf_counter()-start
        emit("ts_batch", paths=len(requests), seconds=elapsed,
             reactions=[r[2]["site_root"].name for r in requests])
        for cursor, result in zip(waiting, answers, strict=True):
            live.append((cursor, SharedReply(result, elapsed/len(requests))))
        waiting, requests = [], []
