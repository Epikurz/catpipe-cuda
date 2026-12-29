from pathlib import Path
from types import SimpleNamespace

import pytest

from catpipe_engine import parallel_ts
from catpipe_engine.campaign import normalize
from catpipe_engine.auto_ts import _drive, AutoTSResult


@pytest.mark.parametrize("width", [0, -1, 129, True, 1.5])
def test_invalid_parallel_reactions(width):
    with pytest.raises(ValueError, match="parallel_reactions"):
        normalize({"parallel_reactions": width, "adsorption": ["CO"]})


def test_refill_order_and_independent_stops(monkeypatch):
    batches, stopped, events = [], {}, []

    def evaluate(engine, requests):
        batches.append([(name, i) for name, i, _ in requests])
        return [i == 0 and name == "A" for name, i, _ in requests]

    def cursor(name, limit):
        stopped[name] = 0
        for i in range(limit):
            result = yield name, i, {"site_root": Path(name)}
            stopped[name] += 1
            assert result.seconds >= 0
            if result.value:
                return

    monkeypatch.setattr(parallel_ts, "evaluate", evaluate)
    parallel_ts.schedule(None, (cursor(k, n) for k, n in zip("ABCD", [5, 3, 0, 1])),
                         2, lambda event, **data: events.append(data["paths"]))
    assert stopped == dict(A=1, B=3, C=0, D=1)
    assert batches == [[("A", 0), ("B", 0)], [("B", 1), ("D", 0)], [("B", 2)]]
    assert events == [2, 2, 1]


def test_heterogeneous_controls_and_error_isolation():
    calls = []

    def optimize(ends, steps, fmax, **kw):
        calls.append((ends, steps, fmax))
        return ends

    def job(i):
        if i == 2:
            raise ValueError("bad pair")
        ends, _ = yield "endpoints", [i, i], 10+i%2, .01
        return AutoTSResult(str(ends[0]))

    results = _drive(SimpleNamespace(optimize=optimize), [job(i) for i in range(4)],
                     4, isolate=True)
    assert calls == [([0, 0], 10, .01), ([1, 1, 3, 3], 11, .01)]
    assert isinstance(results[2], ValueError)
    assert [results[i].status for i in (0, 1, 3)] == ["0", "1", "3"]


def test_cooperative_transfer_and_diffusion(tmp_path, monkeypatch):
    import json
    from ase import Atoms
    from catpipe_engine import migration, pipeline

    a = Atoms("CO", positions=[[1.,1.,1.],[2.,1.,1.]], cell=[10]*3, pbc=True)
    pair = SimpleNamespace(initial=a, final=a.copy(), reaction={}, is_index=0, fs_index=1,
                           is_member=0, fs_member=1, total_move=.5, permutation=[0,1])
    initial = SimpleNamespace(frames=[a], results=[SimpleNamespace(converged=True)],
                              indices={"clean":[0], "recog":[0]})
    out = SimpleNamespace(initial=initial, final=initial, pairs=[pair, pair])
    engine = SimpleNamespace(transfer=lambda *args, **kw: out)
    monkeypatch.setattr(migration, "migration_pairs", lambda *args: out.pairs)
    monkeypatch.setattr(migration, "read", lambda *args, **kw: a)
    monkeypatch.setattr(parallel_ts, "evaluate",
                        lambda e, reqs: [AutoTSResult("screen_rejected") for r in reqs])
    events = []
    def emit(kind, **kw):
        if kind == "ts_batch":
            events.append(kw["reactions"])

    opts = dict(overlap_factor=.7, save_pairs=False, min_pairs=1, max_pairs=1, good_target=1,
                ts_options={}, ts_slots=3, ts_profile="adaptive", ts_window=1)
    d = migration.diffuse(engine, a, tmp_path/"diff", "CO", initial, {}, opts, None, emit,
                          _defer=True)
    t = pipeline._transfer(engine, a, tmp_path/"transfer", donor=("OH","O"),
                           acceptor=("OH","H2O"), element="H", emit=emit, outputs=None,
                           max_pairs=2, ts_window=1, _defer=True)
    parallel_ts.schedule(engine, [d, t], 2, emit)
    assert events == [["diff","transfer"], ["transfer"]]
    for name, count in [("diff", 1), ("transfer", 2)]:
        report = json.loads((tmp_path/name/"summary.json").read_text())
        assert report["stop_reason"] == ("budget" if count == 1 else "queue_exhausted")
        assert len(report["attempts"]) == count
        assert report["seconds"]["search"] >= 0


def test_pairing_overlaps_next_preparation_and_preserves_order(monkeypatch):
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool
    events, batches, failed = [], [], []

    class Pool:
        def __init__(self, **kw):
            assert kw["max_workers"] == 1
            assert kw["mp_context"].get_start_method() == "spawn"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            events.append("close")

        def submit(self, fn, args):
            name, = args
            events.append("submit " + name)
            future = Future()
            if name == "broken":
                future.set_exception(BrokenProcessPool("no process"))
            elif name == "bad":
                future.set_exception(ValueError("bad pairing"))
            else:
                future.set_result(fn(args))
            return future

    def cursor(name):
        events.append("prepare " + name)
        if name != "other":
            reply = yield parallel_ts.PairRequest(name, (name,))
            if isinstance(reply, Exception):
                failed.append(name)
                return
            assert reply == ([name], 1.)
            events.append("collect " + name)
            if name == "empty":
                return
        yield name, None, {"site_root": Path(name)}

    def evaluate(engine, requests):
        batches.append([name for name, _, _ in requests])
        return [None] * len(requests)

    monkeypatch.setattr(parallel_ts, "evaluate", evaluate)
    monkeypatch.setattr(parallel_ts, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(parallel_ts, "_pair_cpu", lambda args: ([args[0]], 1.))
    names = ["A", "bad", "empty", "B", "other", "broken", "C"]
    parallel_ts.schedule(None, map(cursor, names), 2, lambda *a, **kw: None)
    assert events[:4] == ["prepare A", "submit A", "prepare bad", "collect A"]
    assert events[-1] == "close"
    assert "submit C" not in events
    assert batches == [["A", "B"], ["other", "broken"], ["C"]]
    assert failed == ["bad"]
