"""CUDA state machine tests with analytic and HPNN forces."""
import os

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms

from catpipe_engine import Engine, relax


@pytest.fixture
def engine():
    if not torch.cuda.is_available() or not os.getenv("CATPIPE_MODEL"):
        pytest.skip("requires CUDA and CATPIPE_MODEL")
    return Engine(os.environ["CATPIPE_MODEL"], batch_size=2)


def atom_pair(x):
    a = Atoms("CO", positions=[[1., 1., 1.], [2.+x, 1., 1.]], cell=[16]*3, pbc=True)
    a.set_constraint(FixAtoms(indices=[0]))
    return a


def saddle(model, z, frame, edges, vectors, volumes, **kwargs):
    # H = diag(-2,3,5) on the mobile atom at relative position [1,0,0].
    d = vectors[::2, 0].clone()
    d[:, 0] -= 1.
    g = d.clone()
    g[:, 0] *= -2.
    g[:, 1] *= 3.
    g[:, 2] *= 5.
    return (d*g).sum(1).double()*.5, torch.stack((g, -g), 1).flatten(0, 1), None


def test_dynamic_refill(engine, monkeypatch):
    monkeypatch.setattr(relax, "evaluate", saddle)
    frames = [atom_pair(x) for x in (0., .55, 0., -.3, .24)]
    modes = [[[1, 1, 1], v] for v in ([1,0,0], [1,1,0], [0,1,0], [-1,1,0], [1,1,1])]
    results = engine.dimer_batch(frames, modes, fmax=1e-4, alpha=4., memory=2,
                                 check_interval=3, steps=40)
    assert results[0].steps == 0 and results[0].evaluations == 2
    assert results[1].history[0]["rotations"] == 1
    assert results[2].status == "stalled" and not results[2].converged
    assert len(engine.last_dimer) == 1 and engine.last_dimer[0]["slots"] == 2
    for i in (0, 1, 3, 4):
        r = results[i]
        assert r.converged and len(r.history) == r.steps+1
        assert r.curvature == pytest.approx(-2., abs=.005)
        assert abs(r.mode[1, 0]) > .999
        np.testing.assert_array_equal(r.mode[0], 0.)
        np.testing.assert_allclose(r.structure.positions, atom_pair(0.).positions, atol=6e-5)
    assert frames[1].positions[1, 0] == 2.55


def test_fixed_axis_and_step_limit(engine, monkeypatch):
    monkeypatch.setattr(relax, "evaluate", saddle)
    frame = atom_pair(.3)
    frame.positions[1, 1] += .2
    r = engine.dimer(frame, [[0]*3, [0,1,0]], backend="native", rot_max=0,
                     steps=1, memory=0, alpha=1., maxstep=.05)
    assert r.status == "step_limit" and r.evaluations == 4
    np.testing.assert_allclose(r.structure.positions[1], [2.3, 1.25, 1.])
    np.testing.assert_allclose(r.forces[1], [.6, -.75, 0.], atol=1.e-5)


def test_mixed_size_overflow_and_order(engine):
    a = atom_pair(.15)
    b = a.copy()
    b.extend(Atoms("H", positions=[[1., 2., 1.]]))
    frames = [a, b, atom_pair(.2)]
    modes = [np.ones_like(f.positions) for f in frames]
    results = engine.dimer_batch(frames, modes, steps=0, rot_max=0, neighbor_capacity=1,
                                 batch_size="auto")
    assert any(group["overflow"] for group in engine.last_dimer)
    for r, f, m in zip(results, frames, modes):
        ref = engine.dimer(f, m, steps=0, rot_max=0, backend="python")
        assert r.energy == pytest.approx(ref.energy, abs=1.e-4)
        np.testing.assert_allclose(r.forces, ref.forces, atol=2.e-4)
        np.testing.assert_array_equal(r.structure.positions, f.positions)
    with pytest.raises(ValueError, match="one Dimer mode"):
        engine.dimer_batch(frames, modes[:1])


@pytest.mark.parametrize("optimizer", ["fire", "quickmin", "sd", "damped"])
def test_alternative_motion(engine, monkeypatch, optimizer):
    monkeypatch.setattr(relax, "evaluate", saddle)
    r = engine.dimer(atom_pair(.2), [[0,0,0],[1,0,0]], optimizer=optimizer,
                     fmax=.002, steps=400, dt=.1, damping=.3)
    assert r.converged
    assert r.structure.positions[1,0] == pytest.approx(2., abs=.0011)


def test_graph_reloads_mode_and_center(engine, monkeypatch):
    monkeypatch.setattr(relax, "evaluate", saddle)
    opts = dict(backend="native", steps=1, rot_max=0, alpha=1., maxstep=.05)
    engine.dimer(atom_pair(.3), [[0]*3, [0, 1, 0]], **opts)
    mode = [[0]*3, [1, 0, 0]]
    cached = engine.dimer(atom_pair(-.2), mode, **opts)
    assert engine.last_dimer[0]["graph_hit"]
    engine.clear_solver_cache()
    fresh = engine.dimer(atom_pair(-.2), mode, **opts)
    np.testing.assert_allclose(cached.structure.positions, fresh.structure.positions)
    np.testing.assert_allclose(cached.mode, fresh.mode)
    assert cached.history == fresh.history


def test_fast_rotation_refresh_and_refill(engine, monkeypatch):
    monkeypatch.setattr(relax, "evaluate", saddle)
    frames = [atom_pair(x) for x in (.2, 0., -.3)]
    modes = [[[0,0,0],[1,.15,0]]] * len(frames)
    opts = dict(fmax=.001, alpha=4., steps=40)
    classic = engine.dimer_batch(frames, modes, **opts)
    fast = engine.dimer_batch(frames, modes, fast_rotation=True, **opts)
    assert not engine.last_dimer[0]["graph_hit"]
    assert fast[0].history[0]["interpolated"]
    assert fast[0].evaluations < classic[0].evaluations
    assert not fast[1].history[0]["interpolated"]
    for r in fast:
        assert r.converged and not r.history[-1]["interpolated"]
        assert r.curvature == pytest.approx(-2.,abs=.005)
        assert r.fmax <= .001
        np.testing.assert_array_equal(r.mode[0],0.)
        np.testing.assert_allclose(r.structure.positions,atom_pair(0.).positions,atol=.0005)
    again = engine.dimer_batch(frames, modes, fast_rotation=True, **opts)
    assert engine.last_dimer[0]["graph_hit"]
    assert again[0].history == fast[0].history
    last = engine.dimer_batch(frames[:1],modes[:1],steps=0,fast_rotation=True)[0]
    assert last.status == "step_limit" and not last.history[0]["interpolated"]


def test_fast_rotation_near_zero_curvature(engine,monkeypatch):
    def soft(*args,**kw):
        e,f,_ = saddle(*args,**kw)
        return e*.1, f*.1, None
    monkeypatch.setattr(relax,"evaluate",soft)
    result=engine.dimer_batch([atom_pair(.4)],[[[0,0,0],[1,.12,0]]],
                              steps=1,fmax=.001,fast_rotation=True)[0]
    assert not any(row["interpolated"] for row in result.history)
    assert result.history[0]["rotations"] > 0
