import numpy as np
import torch
from catpipe_engine.bias import anchor_distance, exchange
from catpipe_engine.free_energy import joint_wham


def test_periodic_distance():
    x=torch.tensor([[[.2,1.,1.],[7.5,1.1,1.],[3.,2.,1.]]],requires_grad=True,dtype=torch.double)
    cell=torch.eye(3,dtype=x.dtype)*8
    d,g=anchor_distance(x,torch.tensor([0,1]),cell,cell.inverse(),torch.ones(3))
    torch.testing.assert_close(g,torch.autograd.grad(d.sum(),x)[0])
    np.testing.assert_allclose(d.detach(),[np.hypot(.7,.1)])


def test_joint_swaps():
    q=torch.tensor([[1.,2.],[1.1,1.]])
    order=torch.arange(2)
    for weights,expected in [([1.,10.],[0,1]),([1.,.1],[1,0])]:
        updated,_,_=exchange(order,q,q,torch.tensor(weights),1.,0,torch.tensor([.5]),True)
        assert updated.tolist()==expected


def test_joint_wham():
    rng=np.random.default_rng(23)
    centers=np.array([[1.,1.1],[1.05,1.05],[1.1,1.]])
    x=centers[:,None,:]+rng.normal(size=(3,5000,2))*.05
    w=joint_wham(x,centers,[10.,10.],300,bins=32)
    assert w['solved'] and w['counts'].sum()==15000
    assert abs(w['window_free_energy'][-1])<.005
    x[-1,:,1]+=1.
    w=joint_wham(x,centers,[10.,10.],300,bins=32)
    assert not w['solved'] and np.isnan(w['pmf']).all()


def test_joint_cuda():
    import os
    import pytest
    if not os.getenv('CC_C2_STRUCTURE'):
        pytest.skip('needs CUDA and ethylene')
    from catpipe_engine import Engine
    from catpipe_engine.surface import read_slab
    a=read_slab(os.environ['CC_C2_STRUCTURE'])
    e=Engine(os.environ['CC_GROWTH_MODEL'],d3=True)
    r=e.enhanced_sample(a,method='umbrella',anchor=[56,57],group=list(range(56,62)),
        reference=list(range(32,40)),metals=list(range(40)),fixed_indices=list(range(11)),
        centers=[2.07,2.09],distance_centers=[1.43,1.47],initial=np.stack([a.positions]*2),
        track_bonds=[[56,57]],steps=40,equil=10,swap=2,stride=5)
    np.testing.assert_allclose(r['distances'],r['bond_lengths'][:,:,0])
    expected=4*(r['records'][:,:,0]-r['centers'])**2+6*(r['distances']-r['distance_centers'])**2
    np.testing.assert_allclose(r['records'][:,:,5],expected,atol=1.e-10)
