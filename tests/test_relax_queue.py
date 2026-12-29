from types import SimpleNamespace

import pytest
from ase.symbols import string2symbols

from catpipe_engine.ordering import AtomOrder
from catpipe_engine.relax_queue import RelaxRequest, relax_batches
from catpipe_engine.parallel_ts import schedule
from catpipe_engine.campaign import normalize


def request(name, rows, fixed=None, fmax=.05):
    frames, symbols = zip(*rows)
    return RelaxRequest(name, frames, [AtomOrder.from_symbols(string2symbols(s)) for s in symbols],
                        dict(fixed_indices=[0] if fixed is None else fixed, fmax=fmax))


def test_grouping_original_order_and_remapped_masks():
    calls = []
    def optimize(frames, fixed_indices, fmax, **options):
        calls.append((frames, tuple(fixed_indices), fmax))
        return list(frames)
    jobs = [request('CO', [(0, 'FeCO'), (1, 'OFeC')]),
            request('H', [(2, 'FeH')], fixed=(0,)),
            request('H2', [(3, 'FeHH')], fmax=.03)]
    events = []
    result = relax_batches(SimpleNamespace(optimize=optimize), [(None, j) for j in jobs],
                           lambda event, **kw: events.append(kw) if event == "relax_batch" else None, 'is')
    assert calls == [([0, 2], (0,), .05), ([1], (2,), .05), ([3], (0,), .03)]
    assert [rows for rows, _ in result] == [[0, 1], [2], [3]]
    assert [e['frames'] for e in events] == [3, 1]
    assert sum(s for _, s in result) == pytest.approx(sum(e['seconds'] for e in events))


def test_failed_job_isolated_and_queue_refilled():
    def optimize(frames, **options):
        if 'bad' in frames:
            raise ValueError('failed geometry')
        return frames
    results = {}
    def cursor(name):
        results[name] = yield request(name, [(name, 'CO')])
    schedule(SimpleNamespace(optimize=optimize), map(cursor, ['good', 'bad', 'more']),
             2, lambda *a, **kw: None, stage='is')
    assert isinstance(results['bad'], ValueError)
    assert results['good'][0] == ['good'] and results['more'][0] == ['more']


@pytest.mark.parametrize('key', ['batch_is', 'batch_fs'])
def test_boolean_settings(key):
    with pytest.raises(ValueError, match=key):
        normalize({key: 1, 'adsorption': ['CO']})


def test_waiting_ts_survives_relaxation_and_refill(monkeypatch, tmp_path):
    from catpipe_engine import parallel_ts

    ts_calls = []
    completed = []

    def evaluate(engine, requests):
        names = [row[0] for row in requests]
        ts_calls.append(names)
        return names

    def job(name, mode):
        if mode != "ts":
            values, share = yield request(name, [(name, "FeC")])
            assert values == [name] and share >= 0
            if mode == "empty":
                return
        reply = yield name, None, {"site_root": tmp_path/name}
        completed.append(reply.value)

    monkeypatch.setattr(parallel_ts, "evaluate", evaluate)
    engine = SimpleNamespace(optimize=lambda frames, **kw: frames)
    tasks = [job("transfer", "ts"), job("no-pair", "empty"),
             job("dissociate", "fs"), job("diffuse", "ts")]
    schedule(engine, tasks, 3, lambda *args, **kw: None)
    assert ts_calls == [["transfer", "dissociate", "diffuse"]]
    assert completed == ts_calls[0]
