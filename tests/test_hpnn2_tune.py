from types import SimpleNamespace

import numpy as np
import pytest
import torch

from catpipe_app import tune
from catpipe_engine import batch_policy as policy, campaign, relax


@pytest.mark.parametrize("kind", ["neb", "dimer", "freq"])
def test_learned_limit_is_local_to_shape_and_engine(monkeypatch, kind):
    engine = SimpleNamespace(backend="hpnn2")
    key = (kind, 65, 64)
    calls = []
    monkeypatch.setattr(policy, "release", lambda engine: None)

    def run(size):
        calls.append(size)
        if size > 2:
            raise RuntimeError("CUDA error: out of memory")
        return "ok"

    assert policy.retry(engine, key, 8, run) == ("ok", 2)
    policy.retry(engine, key, 8, run)
    assert calls == [8, 4, 2, 2]
    assert policy.limit(engine, (kind, 65, 128), 8) == 8
    assert policy.limit(SimpleNamespace(backend="hpnn2"), key, 8) == 8
    engine._tuning = True
    with pytest.raises(RuntimeError, match="out of memory"):
        policy.retry(engine, key, 8, run)
    assert calls[-1] == 8


def test_live_memory_and_fatal_errors(monkeypatch):
    engine = SimpleNamespace(backend="hpnn2", device="cuda", _batch_bytes={"neb": 2})
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (600, 1000))
    key = ("neb", 50, 64)
    assert policy.limit(engine, key, 16) == 4

    def fail(size):
        raise RuntimeError("illegal memory access")

    with pytest.raises(RuntimeError, match="illegal memory access"):
        policy.retry(engine, key, 16, fail)
    assert not hasattr(engine, "_oom_limits")


def test_relax_remembers_oom_between_reactions(monkeypatch):
    engine = SimpleNamespace(backend="hpnn2", clear_solver_cache=lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    calls = []

    def solve(ids, slots, width):
        calls.append(slots)
        if slots > 4:
            raise torch.cuda.OutOfMemoryError()
        return None, None, None, np.zeros((len(ids), 2))

    for _ in range(2):
        list(relax._adaptive_chunks(engine, list(range(8)), 8, 8, 64, solve, 65))
    assert calls == [8, 4, 4, 4, 4]


def test_automatic_preserves_plan_and_limits_parallelism(monkeypatch):
    engine = SimpleNamespace(backend="hpnn2")
    plan = {"parallel_reactions": 2, "performance": {"is_batch": 3}}

    def calibrate(e, p, args):
        assert args.max_paths == 2 and args.max_batch == 64
        return dict(selected=dict(is_batch=8, fs_batch=4, parallel_reactions=1), bytes_per_atom={})

    monkeypatch.setattr(tune, "calibrate", calibrate)
    tune.automatic(SimpleNamespace(plan=plan), engine, "search")
    monkeypatch.setattr(campaign, "_network", lambda e, *a, **kw: e.rxn_batches)
    assert campaign.run_network(engine, None, None, plan) == dict(is_batch=3, fs_batch=4)
    assert plan == {"parallel_reactions": 2, "performance": {"is_batch": 3}}
    assert not hasattr(engine, "rxn_batches")
