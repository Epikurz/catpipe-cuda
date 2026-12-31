"""Native CUDA integration tests with a harmonic pair and a real LASP export."""
import os

import numpy as np
import pytest
import torch

from catpipe_engine import Engine, Structure
from catpipe_engine import relax
from catpipe_engine.relax_cli import write_arc


def molecule(distance=1.4):
    return Structure(np.array([6, 8]), np.array([[0., 0., 0.], [distance, 0., 0.]]),
                     np.diag([12., 12., 12.]))


def test_arc(tmp_path):
    from ase.io import read
    a = molecule()
    r = relax.Relaxation(a.positions, -1.2, np.zeros((2, 3)), 0., 0, 1, True)
    output = tmp_path/"test.arc"
    write_arc(output, [a, a], [r, r])
    frames = read(output, index=":", format="dmol-arc")
    assert len(frames) == 2
    np.testing.assert_allclose(frames[1].positions, a.positions)
    with pytest.raises(FileExistsError):
        write_arc(output, [a], [r])


@pytest.fixture
def engine():
    if not torch.cuda.is_available() or not os.getenv("CATPIPE_MODEL"):
        pytest.skip("requires CUDA and CATPIPE_MODEL")
    return Engine(os.environ["CATPIPE_MODEL"], batch_size=2)


def harmonic(model, z, frame, edges, vectors, volumes, **kwargs):
    # One bond per frame. At stiffness 80 and alpha 12, short trials overshoot.
    x = vectors[::2, 0, 0] - 1
    f = torch.zeros_like(vectors[:, 0])
    f[::2, 0] = 80*x
    f[1::2, 0] = -80*x
    return (40*x.double().square(), f, None)


def test_queue_backtracking_and_circular_history(engine, monkeypatch):
    monkeypatch.setattr(relax, "evaluate", harmonic)
    inputs = [molecule(x) for x in (1., 1.04, 1.8, 1.2, .7)]
    results = engine.optimize(inputs, fixed_indices=[0], fmax=1e-4, memory=2)
    assert results[0].steps == 0
    assert results[1].evaluations > results[1].steps+1
    for r in results:
        assert r.converged
        np.testing.assert_allclose(r.positions, molecule(1).positions, atol=2e-6)
    assert inputs[2].positions[1, 0] == 1.8
    result = engine.optimize([inputs[2]], steps=1, fixed_indices=[0])[0]
    assert result.steps == 1 and not result.converged
    assert result.positions[1, 0] == pytest.approx(1.65)


def test_real_mixed_capacity_and_frozen(engine):
    tri = Structure(np.array([6, 8, 1]), np.array([[0.,0.,0.], [1.2,0.,0.], [0.,1.1,0.]]),
                    np.diag([9., 9., 9.]))
    frames = [molecule(), tri, molecule(1.2)]
    frames[2].cell[0, 0] = 8
    results = engine.optimize(frames, steps=0, neighbor_capacity=1)
    assert any(r["overflow"] for r in engine.last_optimization)
    for r, pred in zip(results, engine.calculate_batch(frames)):
        assert r.steps == 0 and r.evaluations == 1
        np.testing.assert_allclose(r.forces, pred.forces, atol=1e-4)
        np.testing.assert_allclose(r.stress, pred.stress, atol=1e-5)
        assert r.energy == pytest.approx(pred.energy, abs=1e-4)
    frozen = engine.optimize([tri], fixed_indices=[0,1,2])[0]
    assert frozen.steps == 0 and frozen.fmax == 0 and frozen.converged
    np.testing.assert_array_equal(frozen.positions, tri.positions)
    with pytest.raises(ValueError):
        engine.optimize(frames, fixed_indices=[-1])


def test_per_frame_constraints(engine):
    from ase import Atoms
    from ase.constraints import FixAtoms, FixCartesian

    a = Atoms("CO", positions=molecule().positions, cell=[12]*3, pbc=True)
    b = a.copy()
    a.set_constraint(FixAtoms(indices=[0]))
    b.set_constraint(FixAtoms(indices=[1]))
    results = engine.optimize([a, b], steps=1)
    for i, r in enumerate(results):
        np.testing.assert_array_equal(r.positions[i], a.positions[i])
        assert r.steps == 1
    a.set_constraint(FixCartesian(0))
    with pytest.raises(ValueError, match="FixAtoms"):
        engine.optimize([a])


def test_cached_inputs_and_eviction(engine):
    a, b = molecule(), molecule(1.21)
    b.numbers[:] = [8, 6]
    b.cell[0, 0] += .3
    b.positions = np.asfortranarray(b.positions)
    assert engine.prepare_batch([b]).positions.is_contiguous()
    engine.optimize([a], steps=0)
    assert not engine.last_optimization[0]["graph_hit"]
    r = engine.optimize([b], steps=0, fixed_indices=[0])[0]
    assert engine.last_optimization[0]["graph_hit"]
    pred = engine.calculate(b)
    assert r.energy == pytest.approx(pred.energy, abs=1e-4)
    np.testing.assert_allclose(r.forces, pred.forces, atol=1e-4)
    np.testing.assert_allclose(r.stress, pred.stress, atol=1e-5)
    for i in range(engine.solver_cache_size):
        engine.optimize([a], steps=0, fmax=.2+i)
        assert not engine.last_optimization[0]["graph_hit"]
    engine.optimize([a], steps=0)
    assert not engine.last_optimization[0]["graph_hit"]
    engine.clear_solver_cache()
    assert not engine._solver_cache


def test_chunk_retry_isolated_and_cached(engine):
    dense = molecule(1.22)
    dense.cell[0, 0] = 4.2  # periodic copies exceed a single neighbor
    frames = [molecule(1.1), dense, molecule(1.3), molecule(1.4), molecule(1.5), molecule(1.6)]
    kwargs = dict(steps=1, batch_size=1, fixed_indices=[0])
    reference = engine.optimize(frames, neighbor_capacity=8, **kwargs)
    engine.optimize(frames, chunk_size=3, neighbor_capacity=1, **kwargs)
    log = engine.last_optimization
    assert [(x["tasks"], x["retry_count"]) for x in log] == [(3, 1), (1, 0), (3, 0)]
    assert log[0]["overflow"] > 1 and log[1]["width"] == 8
    # Different periodic image counts may require different graphs across chunks.
    actual = engine.optimize(frames, chunk_size=3, neighbor_capacity=1, **kwargs)
    assert all(x["graph_hit"] for x in engine.last_optimization)
    assert [x["retry_count"] for x in engine.last_optimization] == [1, 0, 0]
    for r, ref in zip(actual, reference):
        assert (r.steps, r.evaluations) == (ref.steps, ref.evaluations)
        np.testing.assert_array_equal(r.positions[0], frames[0].positions[0])
        np.testing.assert_allclose(r.positions, ref.positions, atol=1e-5)
        np.testing.assert_allclose(r.forces, ref.forces, atol=1e-4)
        assert r.energy == pytest.approx(ref.energy, abs=1e-4)
    with pytest.raises(ValueError, match="chunk size"):
        engine.optimize(frames, chunk_size=0)


def test_oom_backoff_preserves_completed_and_neighbor_retries(monkeypatch, caplog):
    from types import SimpleNamespace
    calls, releases = [], []
    engine = SimpleNamespace(clear_solver_cache=lambda: releases.append("graphs"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: releases.append("cuda"))

    def solve(ids, slots, width):
        calls.append((tuple(ids), slots, width))
        if ids[0] >= 8 and slots > 2:
            raise torch.cuda.OutOfMemoryError("simulated")
        stats = np.zeros((len(ids), 2), dtype=int)
        if 9 in ids and width == 8:
            stats[ids.index(9), 0] = -9
        return None, None, None, stats, None

    done = []
    for ids, result in relax._adaptive_chunks(engine, list(range(19)), 8, 8, 8, solve):
        done.extend(i for i, row in zip(ids,result[3]) if row[0] >= 0)
    assert sorted(done) == list(range(19))
    assert [s for _,s,_ in calls[:4]] == [8,8,4,2]
    assert calls[4] == ((9,),1,16)
    assert all(min(ids) >= 8 and s <= 2 for ids,s,_ in calls[3:])
    assert releases == ["graphs", "cuda"]*2
    assert "slots 8 -> 4" in caplog.text


@pytest.mark.parametrize("reason", ["CUDA error: out of memory", "CUDA error: illegal memory access"])
def test_oom_stops_at_one_and_propagates_other_errors(monkeypatch, reason):
    from types import SimpleNamespace
    sizes = []
    engine = SimpleNamespace(clear_solver_cache=lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def solve(ids, slots, width):
        sizes.append(len(ids))
        raise RuntimeError(reason)

    with pytest.raises(RuntimeError, match=reason):
        list(relax._adaptive_chunks(engine, list(range(7)), 1, 8, 8, solve))
    assert sizes == ([7,3,1] if "out of memory" in reason else [7])


def test_cuda_oom_retry_matches_small_batch(engine, monkeypatch):
    frames = [molecule(x) for x in (1.1,1.2,1.3,1.4,1.5)]
    opts = dict(fixed_indices=[0], steps=2)
    ref = engine.optimize(frames, batch_size=2, chunk_size=2, **opts)
    orig = relax.evaluate
    failed = []

    def limited(*args, **kwargs):
        if not failed:
            failed.append(True)
            raise torch.cuda.OutOfMemoryError("simulated graph warmup")
        return orig(*args, **kwargs)

    monkeypatch.setattr(relax, "evaluate", limited)
    actual = engine.optimize(frames, batch_size=4, **opts)
    assert failed and all(row["slots"] <= 2 for row in engine.last_optimization)
    for a,b in zip(actual, ref, strict=True):
        np.testing.assert_allclose(a.positions,b.positions,atol=1e-5)
        np.testing.assert_array_equal(a.active_indices,b.active_indices)
        assert a.energy == pytest.approx(b.energy, abs=1e-5)
