import os

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.geometry import find_mic

from catpipe_engine.hopping import (_STATE, _box, _library, _same, _topology, HoppingResult,
                                    Minimum, minima_hopping)
from catpipe_engine.hopping_cli import _checkpoint, _load
from catpipe_engine.relax import _ptrs


def test_shared_and_forbidden_pairs():
    a = Atoms('FeCHH', positions=[[0,0,0],[.1,1,2],[7.01,1,2],[.1,2.09,2]],
              cell=[[8,0,0],[4.3,7,0],[0,0,20]], pbc=True)
    pairs, bounds, bonds = _topology(a,[3,2,1],.78,1.15,1.05)
    assert bonds == [(1,2),(1,3)]
    assert pairs.tolist() == [[1,2],[1,3],[2,3]]
    assert bounds[0,1] == pytest.approx(1.2305)
    assert bounds[2,0]>1.05 and np.isinf(bounds[2,1])
    a.positions[2] = a.positions[1]
    with pytest.raises(ValueError,match='overlap'):
        _topology(a,[1,2,3],.78,1.15,1.05)


def test_hydrogen_and_identical_elements():
    a = Atoms('FeHH',positions=[[0,0,0],[0,0,2],[0,0,2.75]],cell=[8]*3,pbc=True)
    ids = np.array([1,2])
    assert _topology(a,ids,.78,1.15,1.05)[2]==[(1,2)]
    b = a.positions[[0,2,1]]
    b[2,0] += 8.
    fixed = np.array([True,False,False])
    assert _same(a,ids,fixed,a.positions,b,.1)
    b[1,0] += .3
    assert not _same(a,ids,fixed,a.positions,b,.1)
    for group in [[1],[1,1],[1,3]]:
        with pytest.raises(ValueError):
            minima_hopping(None,a,group=group)
    with pytest.raises(ValueError,match="mobile"):
        minima_hopping(None,a,group=ids,fixed_indices=[1])


def test_checkpoint_signature(tmp_path):
    path = tmp_path/'checkpoint.npz'
    a = Atoms('HH',positions=[[0,0,0],[.75,0,0]],cell=[6]*3,pbc=True)
    pairs,bounds,bonds = _topology(a,[0,1],.78,1.15,1.05)
    r = HoppingResult([Minimum(a.positions,1.,.01)],[],bonds,pairs,bounds,
                      np.array([[.74,.76]]),np.zeros(2,bool),.1)
    _checkpoint(path,r,{'seed':42})
    b = _load(path,{'seed':42})
    assert b.bonds==bonds and b.best.energy==1.
    with pytest.raises(ValueError,match="changed"):
        _load(path,{'seed':43})


@pytest.mark.skipif(not os.getenv('CC_C2_STRUCTURE'),reason='requires CUDA')
@pytest.mark.parametrize('bonded,quench',[(True,False),(False,False),(True,True),(False,True)])
def test_native_wall(bonded,quench):
    # Drive two atoms across a periodic boundary towards an illegal graph.
    d = 1.04 if bonded else 1.06
    a = Atoms('HH',positions=[[.1,1,1],[8.1-d,1,1]],cell=[[8,0,0],[4.4,7,0],[0,0,20]],pbc=True)
    pairs,bounds,_ = _topology(a,[0,1],.78,1.15,1.05)
    geom = _box(a)
    state = np.zeros(1,dtype=_STATE)
    state['phase'] = int(quench)
    state['step'] = .05
    buf = torch.as_tensor(state.view('u1'),device='cuda')
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.double,device='cuda').contiguous()
    speed = tensor(np.zeros((32,3)))
    sign = 1 if bonded else -1
    if not quench:
        speed[0,0] = sign*.2
    f = torch.zeros((2,3),device='cuda')
    if quench:
        f[0,0] = sign*16.
    x = tensor(a.positions)
    args = (torch.zeros(4,device='cuda',dtype=torch.int32),buf,tensor([1.,1.]),
            tensor(geom),tensor(np.column_stack((pairs,bounds**2))),x,speed,
            x.clone(),x.float(),tensor([0.]),f,tensor([[np.inf,0.]]))
    lib = _library(torch.cuda.get_device_capability())
    assert lib.hop_step(torch.cuda.current_stream().cuda_stream,1,2,1,len(geom)-6,
                        10,2,40,50,.25,.03,*_ptrs(*args))==0
    row = buf.cpu().numpy().view(_STATE)[0]
    assert row['backtracks' if quench else 'collisions']>0
    delta = np.diff(x.cpu().numpy(),axis=0)
    distance = find_mic(delta,a.cell,a.pbc)[1][0]
    assert bounds[0,0]<=distance<=bounds[0,1]
    assert args[0][2].item()==0


@pytest.mark.skipif(not os.getenv('CC_C2_STRUCTURE'),reason='needs model, CUDA and adsorbed ethylene')
def test_cuda_search(tmp_path):
    from catpipe_engine import Engine
    from catpipe_engine.surface import read_slab
    a = read_slab(os.environ['CC_C2_STRUCTURE'])
    e = Engine(os.environ['CC_GROWTH_MODEL'],d3=True)
    opts = dict(group=range(56,62),fixed_indices=[*range(11),*range(40,46)],temperature=2000.,
                walkers=2,md_min_steps=40,md_steps=100)
    r = e.minima_hopping(a,hops=1,**opts)
    _checkpoint(tmp_path/'hop.npz',r,{})
    r = e.minima_hopping(a,hops=2,restart=_load(tmp_path/'hop.npz',{}),**opts)
    assert len(r.history)==6 and len(r.bonds)==5 and len(r.pairs)==15
    assert (r.distances[:,0]>=r.bounds[:,0]).all()
    assert (r.distances[:,1]<=r.bounds[:,1]).all()
    for m in r.minima:
        np.testing.assert_array_equal(m.positions[r.fixed],a.positions[r.fixed])
        b = a.copy()
        b.positions[:]=m.positions
        pred = e.calculate(b)
        assert pred.energy==pytest.approx(m.energy,abs=1.e-4)
        assert np.linalg.norm(pred.forces[~r.fixed],axis=1).max()<.031


def test_multistart_requires_consistent_layer_and_graph():
    a = Atoms('FeCOCO', positions=[[0,0,0],[0,0,2],[0,0,3.16],
                                  [3,0,2],[3,0,3.16]], cell=[8]*3, pbc=True)
    starts = np.stack([a.positions, a.positions])
    opts = dict(group=[1,2,3,4], fixed_indices=[0], walkers=2)
    for bad in [starts[:1], starts * np.nan]:
        with pytest.raises(ValueError, match='finite initial_positions'):
            minima_hopping(None,a,initial_positions=bad,**opts)
    with pytest.raises(ValueError, match='restart'):
        minima_hopping(None,a,initial_positions=starts,restart=object(),**opts)
    for ids, dx, msg in [([0],.1,'fixed layer'),([2],2.,'topology'),
                         ([3,4],-2.,'topology'),([3,4],4.,'topology')]:
        pos = starts.copy()
        pos[1,ids,0] += dx
        with pytest.raises(ValueError, match=msg):
            minima_hopping(None,a,initial_positions=pos,**opts)


@pytest.mark.skipif(not os.getenv('CC_C2_STRUCTURE'), reason='needs model, CUDA and adsorbed ethylene')
def test_multistart_cuda():
    from catpipe_engine import Engine
    from catpipe_engine.surface import read_slab
    a = read_slab(os.environ['CC_C2_STRUCTURE'])
    engine = Engine(os.environ['CC_GROWTH_MODEL'], d3=True)
    pos = np.stack([a.positions, a.positions])
    # Translate the entire adsorbed molecule by a lattice vector in walker 1.
    pos[1,56:62] += a.cell[0]
    opts = dict(group=range(56,62), fixed_indices=[*range(11), *range(40,46)],
                walkers=2, md_min_steps=40, md_steps=100)
    r = engine.minima_hopping(a, initial_positions=pos, hops=1, **opts)
    assert len(r.history) == 4
    assert r.history[0]['minimum'] == r.history[1]['minimum']
    assert r.history[0]['energy'] == pytest.approx(r.history[1]['energy'], abs=.001)
