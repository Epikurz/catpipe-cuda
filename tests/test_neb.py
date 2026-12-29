"""Fixed-cell bands, including a double well with a known saddle."""
import os

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms

from catpipe_engine import Engine, Prediction, relax
from catpipe_engine.neb import _band


def pair(x, y=0.):
    a = Atoms("CO", positions=[[1.,1.,1.],[2.5+x,1.+y,1.]], cell=[12]*3, pbc=True)
    a.set_constraint(FixAtoms(indices=[0]))
    return a


def test_interpolation():
    a, b = pair(-.5), pair(.5)
    b.positions[1, 0] += 12.
    _, path, fixed = _band(a, b, 3, (), None, True)
    np.testing.assert_allclose(path[:, 1, 0], np.linspace(2, 3, 5))
    assert fixed.tolist() == [True, False]
    assert b.positions[1, 0] == 15.
    assert _band(a,b,3,(),None,False)[1][-1,1,0] == 15.
    with pytest.raises(ValueError):
        _band([a,a,b], None, None, (), None, True)
    b.positions[0,1] += .1
    with pytest.raises(ValueError, match="Fixed"):
        _band(a,b,3,(),None,True)
    b.set_constraint()
    with pytest.raises(ValueError, match="Inconsistent"):
        _band(a,b,3,(),None,True)
    b.numbers[0] = 1
    with pytest.raises(ValueError, match="matching"):
        _band(a,b,3,(),None,True)


def double_well(model, z, frame, edges, vectors, volumes, **kwargs):
    x = vectors[::2, 0, 0] - 1.5
    y = vectors[::2, 0, 1]
    e = (x.square()-.25).square()+y.square()
    f = torch.stack((-4*x*(x.square()-.25), -2*y, y*0.), 1)
    return e.double(), torch.stack((-f,f),1).flatten(0,1), None


@pytest.fixture
def engine(monkeypatch):
    if not torch.cuda.is_available() or not os.getenv("CATPIPE_MODEL"):
        pytest.skip("requires CUDA and CATPIPE_MODEL")
    e = Engine(os.environ["CATPIPE_MODEL"])
    monkeypatch.setattr(relax, "evaluate", double_well)

    def endpoints(frames, batch_size):
        return [Prediction((float(a.positions[1,0]-2.5)**2-.25)**2, None, None)
                for a in frames]
    monkeypatch.setattr(e, "calculate_batch", endpoints)
    return e


@pytest.mark.parametrize("method", ["fire", "damped", "quickmin", "sd"])
def test_climbing(engine, method):
    band = [pair(-.5),pair(-.25),pair(.06,.05),pair(.25),pair(.5)]
    r = engine.neb(band, optimizer=method, fmax=.001, steps=600,
                   batch_size=2, climb_after=2, dt=.12, dtmax=.15, maxstep=.03)
    assert r.converged and r.peak_index == r.climbing_index == 2
    assert r.history[0]["climbing_index"] is None
    assert r.barrier == pytest.approx(.0625, abs=1e-6)
    assert r.reverse_barrier == pytest.approx(r.barrier)
    assert r.images[2].positions[1,0] == pytest.approx(2.5, abs=.0011)
    assert abs(r.mode[1,0]) > .99
    np.testing.assert_array_equal(r.neb_forces[:,0], 0.)
    np.testing.assert_array_equal(r.images[0].positions, band[0].positions)
    np.testing.assert_array_equal(r.images[-1].positions, band[-1].positions)
    assert band[2].positions[1,0] == 2.56


def test_tangent_and_unconverged(engine):
    r = engine.neb([pair(-.5), pair(.1,.1), pair(.5)], steps=0, climb_after=0, fmax=.001)
    assert r.status == "step_limit" and r.steps == 0
    np.testing.assert_allclose(r.neb_forces[0,1], [-.096,-.2,0], atol=1e-6)
    r = engine.neb(pair(-.5),pair(.5),n_images=3,climb=False)
    assert r.converged and r.mode is None and r.steps == 0
    r = engine.neb(pair(0.),pair(.5),n_images=2,climb=True)
    assert r.status == 'no_interior_peak' and not r.converged and r.mode is None


def test_dynamic_resize(engine):
    start,end = pair(-.5),pair(.5)
    band = [start,pair(-.03,.14),end]
    r = engine.neb(band, dynamic=True,max_images=5,spacing=.21,refine_every=2,
                   batch_size=2,climb_after=6,steps=120, fmax=.002)
    assert r.insertions[0]["step"]==2
    assert r.insertions[0]["after"]==3
    assert len(r.images)==7 and r.steps<=120
    assert [row["step"] for row in r.history]==list(range(r.steps+1))
    assert sum(x["steps"] for x in engine.last_neb)==r.steps
    assert r.history[4]["climbing_index"] is None
    assert r.history[6]["climbing_index"] is not None
    np.testing.assert_array_equal(r.images[0].positions,start.positions)
    np.testing.assert_array_equal(r.images[-1].positions,end.positions)
    for a in r.images:
        np.testing.assert_array_equal(a.positions[0],start.positions[0])
    assert r.forces.shape==(5,2,3)
    with pytest.raises(ValueError,match="exceeds"):
        engine.neb(start,end,n_images=4,max_images=3,dynamic=True)


def test_two_climbing_bands(engine,monkeypatch):
    # Three minima at r = 1, 1.5 and 2. Two saddles at 1.25 and 1.75.
    def potential(model,z,frame,edges,vectors,volumes, **kwargs):
        x = vectors[::2,0,0]-1.
        energy = torch.sin(2*np.pi*x).square()
        f = torch.stack((-2*np.pi*torch.sin(4*np.pi*x),x*0,x*0),1)
        return energy.double(),torch.stack((-f,f),1).flatten(0,1),None

    monkeypatch.setattr(relax,"evaluate",potential)
    def endpoints(frames,batch_size):
        return [Prediction(0.,None,None) for a in frames]
    monkeypatch.setattr(engine,"calculate_batch",endpoints)
    r = engine.neb(pair(-.5),pair(.5),n_images=3,dynamic=True,spacing=.2,max_images=7,
                   split_peaks=True,prominence=.2,batch_size=2,steps=20,segment_steps=12)
    assert r.profile["peaks"]==[2,6]
    assert r.profile["bounds"]==[0,4,8]
    assert r.profile["split"]=="completed" and len(r.segments)==2
    assert r.total_steps<=44
    for part,pos in zip(r.segments,[2.25,2.75]):
        assert part.converged and part.climbing_index==2
        assert part.images[2].positions[1,0]==pytest.approx(pos)
        assert part.barrier==pytest.approx(1.)
        assert part.reverse_barrier==pytest.approx(1.)
        assert not part.segments
    np.testing.assert_array_equal(r.segments[0].images[-1].positions,r.segments[1].images[0].positions)


def test_prominence_and_capacity():
    from catpipe_engine.adaptive import profile,grow
    assert profile([0,.2,.18,.4,0],.05)["peaks"]==[3]
    assert profile([0,1,1,1,0,.6,.2],.1)["peaks"]==[2,5]
    assert profile([0,.1,.2,.3],.05)["peaks"]==[]
    assert profile([0,.4,.1,.5,.2,.6,0],.1)["valleys"]==[2,4]
    xyz = np.zeros((4,2,3))
    xyz[:,1,0] = [0,.6,1.6,2.4]
    out,record = grow(xyz,.5,3)
    assert record["left_indices"]==[1]
    np.testing.assert_allclose(out[:,1,0],[0,.6,1.1,1.6,2.4])


def test_graph_reloads_endpoints_and_chunks(engine):
    opts = dict(steps=0, batch_size=2, climb_after=0)
    engine.neb([pair(x) for x in (-.5, -.25, 0., .25, .5)], **opts)
    band = [pair(x) for x in (-.43, -.15, .08, .21, .49)]
    cached = engine.neb(band, **opts)
    assert engine.last_neb[0]["graph_hit"]
    engine.clear_solver_cache()
    fresh = engine.neb(band, **opts)
    np.testing.assert_allclose(cached.energies, fresh.energies)
    np.testing.assert_allclose(cached.neb_forces, fresh.neb_forces)


@pytest.mark.parametrize("batch_size", [2, 4, 6])
def test_parallel_paths_independent_and_cached(engine, batch_size):
    straight = (pair(-.5), pair(.5))
    tilted = (pair(-.4,.1), pair(.45,-.02))
    opts = dict(steps=24, fmax=.001, n_images=3, batch_size=batch_size, climb_after=2)
    refs = [engine.neb(*p, **opts) for p in (straight, tilted)]
    assert refs[0].steps == 0 < refs[1].steps
    for order in [(0,1),(1,0)]:
        results = engine.neb_batch([(straight, tilted)[k] for k in order], **opts)
        record = engine.last_neb[0]
        assert record["paths"] == 2 and record["batch_size"] == batch_size
        if order[0]:
            assert record["graph_hit"]
        for result, k in zip(results, order):
            ref = refs[k]
            assert (result.steps,result.status,result.climbing_index) == (ref.steps,ref.status,ref.climbing_index)
            assert len(result.history)==result.steps+1
            np.testing.assert_allclose(result.energies, ref.energies,atol=1e-7)
            np.testing.assert_allclose(result.neb_forces, ref.neb_forces,atol=1e-6)
            np.testing.assert_array_equal(result.neb_forces[:,0],0.)


def test_neb_batch_collision_isolation_and_masks(engine):
    free = (pair(-.4,.1), pair(.45,-.02))
    for frame in free:
        frame.set_constraint()
    fixed = (pair(-.5), pair(.5))
    collision = (pair(-1.4),pair(.3))
    opts = dict(n_images=3, steps=3, batch_size=4, climb_after=0)
    with pytest.raises(ValueError,match="Endpoint collision"):
        engine.neb_batch([collision,fixed],**opts)
    mixed = engine.neb_batch([free,collision,fixed],_isolate=True,**opts)
    assert isinstance(mixed[1],ValueError)
    assert mixed[0].active_indices.tolist()==[0,1]
    assert mixed[2].active_indices.tolist()==[1]
    for idx,ends in [(0,free),(2,fixed)]:
        ref = engine.neb(*ends,**opts)
        np.testing.assert_allclose(mixed[idx].energies,ref.energies,atol=1e-7)
        np.testing.assert_allclose(mixed[idx].neb_forces,ref.neb_forces,atol=1e-6)
